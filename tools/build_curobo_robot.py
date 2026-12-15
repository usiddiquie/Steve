"""Build the cuRobo robot model of Steve: steve_whole_body.yml.

Pipeline: ``steve_whole_body_planning.urdf`` (virtual base joints + arm, world frame) -> cuRobo RobotBuilder
(collision spheres fitted to the collision meshes + self-collision ignore matrix) -> patched with the Steve-specific
parts:

* ``tcp``              extra link at ``ur5e_tool0`` + TCP_OFFSET_Z; the planner's only tool frame
* ``attached_object``  extra link on ``tcp`` with sphere slots for a grasped object
* grasp-contact links  finger links whose collision is disabled while approaching / lifting an object
* joint limits         conservative velocity / acceleration / jerk for the arm joints; the planner's limits for the
                       virtual base joints (``robots/base_limits.py``)
* default joint pos    ``ARM_READY``

The fitted file is committed, so this only needs re-running when the URDF or the settings below
change. ``RobotBuilder`` imports ``viser``, which needs a newer ``websockets`` than Isaac Sim pins
(12.0), so run it with a newer copy on ``PYTHONPATH`` instead of touching the Isaac Sim env:

    pip install --target /tmp/ws16 "websockets>=13.1,<17"
    python tools/make_whole_body_planning_urdf.py   # only if steve_holonomic.urdf or base_limits.py changed
    PYTHONPATH=/tmp/ws16 python tools/build_curobo_robot.py

Needs a CUDA GPU. Paths in the written file are relative to ``assets/steve``; ``steve_il.planning``
resolves them at load time.

The sphere fit is random: a new link changes every other link's spheres too. ``--keep-spheres`` (the default; the
current committed file) keeps the spheres of every link it already has and their self-collision ignore lists, so
adding a link (the wrist camera, 2026-12-15) fits only that link and leaves the planner's model of the rest as it
was. A link whose geometry changed must be dropped from that file first, or use ``--keep-spheres none``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il import CUROBO_WHOLE_BODY_PATH, WHOLE_BODY_PLANNING_URDF_PATH  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402

TCP_LINK = "tcp"
ATTACHED_LINK = "attached_object"
ATTACHED_SPHERES = 32  # sphere slots reserved for a grasped object

# large boxes and the (fixed) casters and wheels inside the chassis outline: coarse spheres are enough
BODY_LINKS = ("base_link", "cabinet_link", *n.CASTER_WHEEL_LINKS)
BODY_DENSITY = 0.3
GRIPPER_LINKS = (
    "robotiq_coupling",
    "robotiq_arg2f_base_link",
    "left_outer_knuckle",
    "left_outer_finger",
    "left_inner_finger",
    "left_inner_finger_pad",
    "left_inner_knuckle",
    "right_outer_knuckle",
    "right_outer_finger",
    "right_inner_finger",
    "right_inner_finger_pad",
    "right_inner_knuckle",
)
# fingers and knuckles may touch the object (the knuckles sit right on top of short objects): their
# collision is disabled for the final approach and the lift. The palm (robotiq_arg2f_base_link) is not.
GRASP_CONTACT_LINKS = (
    "left_outer_finger",
    "left_inner_finger",
    "left_inner_finger_pad",
    "left_inner_knuckle",
    "left_outer_knuckle",
    "right_outer_finger",
    "right_inner_finger",
    "right_inner_finger_pad",
    "right_inner_knuckle",
    "right_outer_knuckle",
)

ARM_VELOCITY_SCALE = 0.5  # fraction of the URDF joint velocity limit (pi rad/s)
ARM_MAX_ACCELERATION = 4.0  # rad/s^2
ARM_MAX_JERK = 60.0  # rad/s^3



def joint_limits(joints) -> tuple[list[float], list[float], list[float]]:
    """(velocity scale, max acceleration, max jerk) per joint. The virtual base joints already carry the planner's
    speed limit in the URDF, so their scale is 1; acceleration and jerk come from ``base_limits``."""
    scale, acc, jerk = [], [], []
    for j in joints:
        if j in n.BASE_PLANAR_JOINTS:
            i = n.BASE_PLANAR_JOINTS.index(j)
            scale.append(1.0)
            acc.append(lim.PLAN_ACC[i])
            jerk.append(lim.PLAN_JERK[i])
        else:
            scale.append(ARM_VELOCITY_SCALE)
            acc.append(ARM_MAX_ACCELERATION)
            jerk.append(ARM_MAX_JERK)
    return scale, acc, jerk


def keep_spheres(kin: dict, old: dict) -> list[str]:
    """Spheres, buffers and self-collision ignore lists of the links ``old`` already has replace the new fit; new
    links keep their fit and their ignore lists (mirrored into the kept links' lists). Returns the new links."""
    new_links = [l for l in kin["collision_spheres"] if l not in old["collision_spheres"]]
    for link, spheres in old["collision_spheres"].items():
        if link in kin["collision_spheres"]:
            kin["collision_spheres"][link] = spheres
            kin["self_collision_buffer"][link] = old["self_collision_buffer"].get(link, 0.0)
    ignore = {l: list(v) for l, v in old["self_collision_ignore"].items()}
    for link in new_links:
        ignore[link] = list(kin["self_collision_ignore"].get(link, []))
    for link, others in kin["self_collision_ignore"].items():  # a new link may be listed under an old one
        for other in others:
            if other in new_links and other not in ignore.setdefault(link, []):
                ignore[link].append(other)
    kin["self_collision_ignore"] = ignore
    return new_links


def build(urdf: Path, out: Path, joints, seed: int, num_collision_samples: int, keep: dict | None) -> None:
    from curobo.robot_builder import RobotBuilder

    np.random.seed(seed)
    torch.manual_seed(seed)

    builder = RobotBuilder(urdf_path=str(urdf), asset_path=str(urdf.parent), tool_frames=[n.EE_LINK])
    builder.fit_collision_spheres(sphere_density=1.0, use_collision_mesh=True, compute_metrics=True)
    for link in BODY_LINKS:
        builder.refit_link_spheres(link, sphere_density=BODY_DENSITY, use_collision_mesh=True)
    print(f"{builder.num_spheres} spheres on {len(builder.collision_link_names)} links")
    builder.compute_collision_matrix(num_samples=num_collision_samples, seed=seed)

    tmp = out.with_suffix(".raw.yml")
    builder.save(builder.build(), str(tmp))
    kin = yaml.safe_load(tmp.read_text())["kinematics"]
    tmp.unlink()
    if keep is not None:
        print(f"kept the earlier spheres; fitted only {keep_spheres(kin, keep)}")

    # --- repo-relative paths (resolved by steve_il.planning at load time)
    kin["asset_root_path"] = "urdf"
    kin["urdf_path"] = f"urdf/{urdf.name}"

    # --- tool frame and held-object link
    identity = [1, 0, 0, 0]
    kin["extra_links"] = {
        TCP_LINK: {
            "fixed_transform": [0.0, 0.0, n.TCP_OFFSET_Z, *identity],
            "joint_name": "tcp_joint",
            "joint_type": "FIXED",
            "link_name": TCP_LINK,
            "parent_link_name": n.EE_LINK,
        },
        ATTACHED_LINK: {
            "fixed_transform": [0.0, 0.0, 0.0, *identity],
            "joint_name": "attach_joint",
            "joint_type": "FIXED",
            "link_name": ATTACHED_LINK,
            "parent_link_name": TCP_LINK,
        },
    }
    kin["tool_frames"] = [TCP_LINK]
    kin["extra_collision_spheres"] = {ATTACHED_LINK: ATTACHED_SPHERES}
    kin["collision_link_names"] = [*kin["collision_link_names"], ATTACHED_LINK]
    kin["self_collision_buffer"][ATTACHED_LINK] = 0.0
    kin["grasp_contact_link_names"] = [*GRASP_CONTACT_LINKS, ATTACHED_LINK]

    # --- the held object touches the gripper and wrist by construction
    ignore = kin["self_collision_ignore"]
    attached_ignore = [*GRIPPER_LINKS, "ur5e_wrist_3_link", "ur5e_wrist_2_link"]
    ignore[ATTACHED_LINK] = attached_ignore
    for link in attached_ignore:
        ignore.setdefault(link, [])
        if ATTACHED_LINK not in ignore[link]:
            ignore[link].append(ATTACHED_LINK)

    # --- joint space
    cspace = kin["cspace"]
    cspace["default_joint_position"] = [0.0] * (len(joints) - len(n.ARM_READY)) + list(n.ARM_READY)
    cspace["velocity_scale"], cspace["max_acceleration"], cspace["max_jerk"] = joint_limits(joints)
    assert cspace["joint_names"] == list(joints), cspace["joint_names"]

    kin["lock_joints"] = None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"robot_cfg": {"kinematics": kin}}, sort_keys=False, default_flow_style=None))
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--urdf", type=Path, default=WHOLE_BODY_PLANNING_URDF_PATH)
    p.add_argument("--out", type=Path, default=CUROBO_WHOLE_BODY_PATH)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-collision-samples", type=int, default=1000)
    p.add_argument("--keep-spheres", default=str(CUROBO_WHOLE_BODY_PATH),
                   help="robot YAML whose links keep their spheres ('none': fit everything anew)")
    args = p.parse_args()
    keep = None  # read before the build overwrites the file
    if args.keep_spheres != "none":
        keep = yaml.safe_load(Path(args.keep_spheres).read_text())["robot_cfg"]["kinematics"]
    build(args.urdf.resolve(), args.out.resolve(), n.WHOLE_BODY_JOINTS, args.seed, args.num_collision_samples, keep)


if __name__ == "__main__":
    main()
