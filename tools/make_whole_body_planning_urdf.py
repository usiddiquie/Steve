"""Derive assets/steve/urdf/steve_whole_body_planning.urdf (the whole-body cuRobo model) from steve_holonomic.urdf.

The planner moves the base and the arm together, so the model keeps the three virtual base joints (x, y, yaw)
under the world-fixed anchor and the 6 arm joints: 9 degrees of freedom, planned in the world (= environment) frame.

* the 4 casters, 4 wheels and the 6 gripper joints become ``fixed`` at zero: in the simulator the wheels do not
  drive and the casters are held straight, and the gripper is opened / closed by the controller. They stay in the
  model so the base's collision geometry is complete.
* the virtual joints get the planner's limits (``robots/base_limits.py``): +-WORKSPACE_HALF_EXTENT for x / y and the
  speed the planner may use. Acceleration and jerk limits are set in the cuRobo robot YAML.
* the yaw joint becomes ``revolute`` with limits +-pi. cuRobo treats a ``continuous`` joint as a revolute one with
  +-2 pi, so the same heading exists twice, and it happily picked the copy 2 pi away: the base turned 300 degrees
  to change its heading by -50 (found by tools / the offline check). With +-pi every heading is unique; the
  executor must wrap the measured yaw into this range before planning.

Everything else is byte-identical to the source (``tests/test_planning.py`` enforces it).

    python tools/make_whole_body_planning_urdf.py
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402

FIXED_JOINTS = frozenset((*n.BASE_JOINTS, *n.GRIPPER_JOINTS))
STRIPPED_TAGS = ("axis", "limit", "mimic", "joint_properties", "dynamics")


def derive(src: Path) -> ET.ElementTree:
    tree = ET.parse(src)
    robot = tree.getroot()
    robot.set("name", "steve_whole_body_planning")
    for el in robot.findall("joint"):
        name = el.get("name")
        if name in FIXED_JOINTS:
            el.set("type", "fixed")
            for tag in STRIPPED_TAGS:
                for child in el.findall(tag):
                    el.remove(child)
        elif name in n.BASE_PLANAR_JOINTS:
            i = n.BASE_PLANAR_JOINTS.index(name)
            limit = el.find("limit")
            limit.set("velocity", f"{lim.PLAN_SPEED[i]:.4g}")
            if el.get("type") == "prismatic":
                limit.set("lower", str(-lim.WORKSPACE_HALF_EXTENT))
                limit.set("upper", str(lim.WORKSPACE_HALF_EXTENT))
            elif name == n.BASE_YAW_JOINT:
                el.set("type", "revolute")
                limit.set("lower", f"{-math.pi:.6f}")
                limit.set("upper", f"{math.pi:.6f}")
    return tree


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=ROOT / "assets/steve/urdf/steve_holonomic.urdf")
    p.add_argument("--out", type=Path, default=ROOT / "assets/steve/urdf/steve_whole_body_planning.urdf")
    args = p.parse_args()

    tree = derive(args.src)
    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="utf-8", xml_declaration=True)
    robot = tree.getroot()
    movable = [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"]
    print(f"wrote {args.out} (links={len(robot.findall('link'))} joints={len(robot.findall('joint'))}, movable: {movable})")


if __name__ == "__main__":
    main()
