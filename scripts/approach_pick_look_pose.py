"""The approach-and-pick look pose and what the wrist camera sees while the base drives. No Isaac Sim, no cuRobo
(numpy kinematics of the URDF).

    python scripts/approach_pick_look_pose.py                          # approach_pick_scene's numbers
    python scripts/approach_pick_look_pose.py --tilt 50 --hover 0.55   # try another look pose

Prints ``ARM_LOOK`` (for ``envs/approach_pick_scene.py``): the arm joints of the look pose (TCP ``LOOK_REACH`` ahead of
base_link, ``LOOK_HOVER`` above the table top, tilted ``LOOK_TILT``), found by IK by continuation from the
pick-and-lift start pose (its TCP goal moved and turned there in small steps), so the arm stays in that pose's
configuration. Then, over ``--scenarios`` sampled scenarios, a straight drive from the start to the stop with the arm
following ``look_goal``: how often the cube's top is in the image (``--margin`` px in from its edges) along the way,
and how far the arm ends from the pick-and-lift start pose.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from kinematics import Chain  # noqa: E402

from steve_il.envs import approach_pick_scene as aps  # noqa: E402
from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--tilt", type=float, default=np.degrees(aps.LOOK_TILT), help="[deg]")
parser.add_argument("--hover", type=float, default=aps.LOOK_HOVER, help="[m]")
parser.add_argument("--reach", type=float, default=aps.LOOK_REACH, help="[m]")
parser.add_argument("--scenarios", type=int, default=300)
parser.add_argument("--points", type=int, default=30, help="points along each drive")
parser.add_argument("--margin", type=float, default=10.0, help="[px] of 640 x 480")
args = parser.parse_args()
aps.LOOK_TILT, aps.LOOK_HOVER, aps.LOOK_REACH = np.radians(args.tilt), args.hover, args.reach
aps._TILTS = np.radians(np.arange(0.0, args.tilt + 0.01, 0.25))
CAM = wcam.D435I_SENSOR
CHAIN = Chain((ROOT / "assets/steve/urdf/steve_minimal.urdf").read_text(), "base_link", "ur5e_tool0")


def rot(q) -> np.ndarray:
    return np.stack([geo.quat_rotate(q, e) for e in np.eye(3)], axis=1)


def tcp_pose(arm) -> np.ndarray:
    """TCP pose [7] in base_link (the TCP is tool0 moved by TCP_OFFSET in tool0, not turned)."""
    T = CHAIN.fk(dict(zip(n.ARM_JOINTS, arm)))
    return np.array([*(T[:3, 3] + T[:3, :3] @ np.array(n.TCP_OFFSET)), *geo.quat_from_matrix(T[:3, :3])])


def pose_error(goal, pose) -> float:
    dq = geo.quat_mul(goal[3:], geo.quat_conj(pose[3:]))
    return float(max(np.abs(goal[:3] - pose[:3]).max(), 2 * np.abs(dq[1:] if dq[0] >= 0 else -dq[1:]).max()))


def ik(goal, arm, iters: int = 50, max_step: float = 0.05) -> np.ndarray:
    """Damped least squares, at most ``max_step`` rad per joint per iteration."""
    arm = np.array(arm, dtype=float)
    for _ in range(iters):
        q = dict(zip(n.ARM_JOINTS, arm))
        T = CHAIN.fk(q)
        p = tcp_pose(arm)
        dq = geo.quat_mul(goal[3:], geo.quat_conj(p[3:]))
        dq = dq if dq[0] >= 0 else -dq
        e = np.array([*(goal[:3] - p[:3]), *(2 * dq[1:])])
        if np.abs(e).max() < 1e-7:
            break
        J = CHAIN.jacobian(q, list(n.ARM_JOINTS))
        J[:3] += np.cross(J[3:].T, T[:3, :3] @ np.array(n.TCP_OFFSET)).T  # tool0 -> TCP: v += w x r
        step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        arm += step * min(1.0, max_step / np.abs(step).max())
    return arm


def look_arm() -> tuple[np.ndarray, float]:
    """ARM_LOOK by continuation from ARM_START, and its IK error."""
    start = np.asarray(pls.ARM_START, dtype=float)
    p0 = tcp_pose(start)[:3]
    look = np.array([aps.LOOK_REACH, 0.0, pls.TABLE_TOP_Z + aps.LOOK_HOVER])
    arm = start.copy()
    for k in range(1, 41):
        f = k / 40
        arm = ik(np.array([*(p0 + f * (look - p0)), *aps.look_quat(f * aps.LOOK_TILT)]), arm)
    goal = np.array([*look, *aps.look_quat(aps.LOOK_TILT)])
    arm = ik(goal, arm, iters=200)
    return arm, pose_error(goal, tcp_pose(arm))


def pixel(arm, base_xy_yaw, p_world) -> tuple[float, float, float]:
    """(u, v, depth) of a world point in the wrist camera with the arm at ``arm`` and the base at ``base_xy_yaw``."""
    tcp = tcp_pose(arm)
    r_tool = rot(tcp[3:])
    tool0 = tcp[:3] - r_tool @ np.array(n.TCP_OFFSET)
    r_cam, p_cam = r_tool @ CAM.mount_rotation(), tool0 + r_tool @ np.asarray(CAM.mount_pos)
    p_base = geo.world_to_base(np.array([*p_world, 1, 0, 0, 0]), base_xy_yaw)[:3]
    pc = r_cam.T @ (p_base - p_cam)
    return CAM.cx + CAM.fx * pc[0] / pc[2], CAM.cy + CAM.fy * pc[1] / pc[2], pc[2]


def in_image(u, v, z) -> bool:
    m = args.margin
    return bool(z > 0 and m <= u <= CAM.width - 1 - m and m <= v <= CAM.height - 1 - m)


def main() -> int:
    arm_look, err = look_arm()
    print(f"look pose: TCP {aps.LOOK_REACH:.2f} ahead, {aps.LOOK_HOVER:.2f} above the table, tilted "
          f"{np.degrees(aps.LOOK_TILT):.0f} deg; IK error {err:.1e}")
    print(f"\nARM_LOOK = ({', '.join(f'{v:.3f}' for v in arm_look)})  # for TABLE_TOP_Z = {pls.TABLE_TOP_Z}")
    print(f"joints from ARM_START (pick-and-lift): {np.round(np.degrees(arm_look - np.asarray(pls.ARM_START)), 0)} deg\n")

    rng = np.random.default_rng(0)
    scenarios = [aps.sample_scenario(rng) for _ in range(args.scenarios)]
    seen = np.zeros(args.points)
    rows, end_dist, worst_ik = [], [], 0.0
    for sc in scenarios:
        top = np.array([*sc.cube_xy_yaw[:2], sc.table_top_z + pls.CUBE_SIZE])
        a, b = np.array(sc.base_start), np.array(sc.stop)
        arm = arm_look.copy()
        for k, f in enumerate(np.linspace(0, 1, args.points)):
            base = a + f * (b - a)
            goal = aps.look_goal(base, b, top, sc.table_top_z)
            arm = ik(goal, arm, iters=40)
            worst_ik = max(worst_ik, pose_error(goal, tcp_pose(arm)))
            px = pixel(arm, base, top)
            seen[k] += in_image(*px)
            if k == args.points - 1:
                rows.append(px[1])
        end_dist.append(np.abs(arm - np.asarray(pls.ARM_START)).max())
    print(f"cube top in the image along a straight drive ({args.scenarios} scenarios, start -> stop) [%]:\n  "
          + " ".join(f"{100 * s / len(scenarios):3.0f}" for s in seen))
    print(f"at the stop: cube top at rows {np.percentile(rows, 1):.0f}..{np.percentile(rows, 99):.0f} "
          f"(pick-and-lift start: {pls.CUBE_REGION_ROW} +- the region); arm off ARM_START by at most "
          f"{np.degrees(np.percentile(end_dist, 99)):.1f} deg (99 %); worst IK error on the way {worst_ik:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
