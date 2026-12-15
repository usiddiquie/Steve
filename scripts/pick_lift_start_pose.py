"""The pick-and-lift start pose: the arm joints that put the TCP at ``START_TCP_REACH`` ahead of the base and
``START_TCP_HOVER`` above the table top, tool down, fingers closing along ``START_CLOSING_YAW``, in the wrist
configuration of the real arm's home pose (IK from ``ARM_HOME_REAL``), and what the wrist camera sees from there. No
Isaac Sim (cuRobo's kinematics, in this python).

    python scripts/pick_lift_start_pose.py                     # pick_lift_scene's numbers, the D435i (calibrated mount)
    python scripts/pick_lift_start_pose.py --table-z 0.73      # another table height

Prints ``ARM_START`` (for ``envs/pick_lift_scene.py`` and for the real robot's start pose) and ``CUBE_REGION_XY`` (the
table point seen at row ``CUBE_REGION_ROW`` of the image's middle column, base frame: the middle of the region the cube
is put in), then checks that every corner of the cube region is in the image, and how far the camera is from the
table (the D435i has no depth closer than its ``min_depth``).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.planning import grasps  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--table-z", type=float, default=pls.TABLE_TOP_Z)
parser.add_argument("--reach", type=float, default=pls.START_TCP_REACH)
parser.add_argument("--hover", type=float, default=pls.START_TCP_HOVER)
args = parser.parse_args()


def rot(q) -> np.ndarray:
    return np.stack([geo.quat_rotate(q, e) for e in np.eye(3)], axis=1)


def main() -> int:
    from steve_il.planning.whole_body_mpc import WholeBodyMpc

    cam = wcam.D435I_SENSOR
    mpc = WholeBodyMpc()
    goal = np.array([args.reach, 0.0, args.table_z + args.hover, *grasps.topdown_quat(pls.START_CLOSING_YAW)])
    arm, err = mpc.arm_ik(goal[None], np.asarray(n.ARM_HOME_REAL)[None])
    arm, err = arm[0], float(err[0])
    arm[5] = (arm[5] + np.pi) % (2 * np.pi) - np.pi  # wrist 3 within +-pi
    assert np.abs(arm - n.ARM_HOME_REAL).max() < 1.0, "IK left the home pose's wrist configuration"
    tcp = mpc.tcp_pose(np.array([0.0, 0.0, 0.0, *arm]))
    r_tool = rot(tcp[3:])
    tool0 = tcp[:3] - r_tool @ np.array(n.TCP_OFFSET)  # the TCP frame is tool0 moved (not turned)
    r_cam = r_tool @ cam.mount_rotation()
    p_cam = tool0 + r_tool @ np.asarray(cam.mount_pos)

    def on_table(ray):  # where a ray from the camera meets the table top
        t = (args.table_z - p_cam[2]) / ray[2]
        return p_cam + t * ray, t

    ray = r_cam @ np.array([(cam.width / 2 - 0.5 - cam.cx) / cam.fx, (pls.CUBE_REGION_ROW - cam.cy) / cam.fy, 1.0])
    look, _ = on_table(ray / np.linalg.norm(ray))
    print(f"camera {cam.name}: {cam.hfov_deg:.0f} x {cam.vfov_deg:.0f} deg, mount {cam.mount_pos} on tool0")
    print(f"start TCP {np.round(tcp[:3], 3)} (base frame), IK error {err:.1e}")
    print(f"camera at {np.round(p_cam, 3)}, {p_cam[2] - args.table_z:.3f} m above the table top")
    print(f"\nARM_START = ({', '.join(f'{v:.3f}' for v in arm)})  # for TABLE_TOP_Z = {args.table_z}")
    print(f"CUBE_REGION_XY = ({look[0]:.3f}, {look[1]:.3f})")
    print(f"image down (base frame) {np.round(r_cam[:, 1], 2)}, joints moved from ARM_HOME_REAL by at most "
          f"{np.degrees(np.abs(arm - n.ARM_HOME_REAL).max()):.0f} deg")

    corners = []
    for u, v in ((0, 0), (cam.width - 1, 0), (0, cam.height - 1), (cam.width - 1, cam.height - 1)):
        ray = r_cam @ np.array([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, 1.0])
        corners.append(on_table(ray / np.linalg.norm(ray))[0][:2])
    print("\nimage corners on the table top (base frame):", "  ".join(f"({x:.2f}, {y:.2f})" for x, y in corners))
    print(f"cube region (base frame): x {look[0] - pls.CUBE_REGION[0]:.2f} .. {look[0] + pls.CUBE_REGION[0]:.2f}, "
          f"y {look[1] - pls.CUBE_REGION[1]:.2f} .. {look[1] + pls.CUBE_REGION[1]:.2f}")
    worst = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            p = np.array([look[0] + dx * pls.CUBE_REGION[0], look[1] + dy * pls.CUBE_REGION[1], args.table_z + pls.CUBE_SIZE])
            pc = r_cam.T @ (p - p_cam)
            u, v = cam.cx + cam.fx * pc[0] / pc[2], cam.cy + cam.fy * pc[1] / pc[2]
            worst.append(min(u, cam.width - 1 - u, v, cam.height - 1 - v))
            print(f"  corner ({dx:+d}, {dy:+d}): cube top at pixel ({u:5.1f}, {v:5.1f}), {pc[2]:.2f} m from the camera")
    print(f"all region corners in the image with {min(worst):.0f} px to spare" if min(worst) > 0 else
          "SOME REGION CORNERS ARE OUT OF THE IMAGE: make CUBE_REGION smaller or the hover higher")
    print(f"distance to the region's centre: {np.linalg.norm(look - p_cam):.2f} m "
          f"(the D435i's depth starts at ~{cam.min_depth:.2f} m)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
