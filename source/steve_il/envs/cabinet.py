"""The lab's Palmberg cabinet with two sliding doors, as a URDF built from boxes (plain python).

Measured by the user on 2026-12-27; the rest (marked "ZED") from the tower camera's depth of the same day, ~1 cm.

Cabinet frame: on the floor below the middle of the cabinet's front; x to the right and y into the cabinet as seen by
somebody in front of it, z up; y = 0 is the front face of the right door, which runs in the front track. The cabinet
stands on blocks (``BLOCKS``), z = 0 is the floor.

Joints (prismatic, along x, 0 = closed): ``right_door_joint`` 0 .. -TRAVEL (opens to the left), ``left_door_joint``
0 .. +TRAVEL (opens to the right, behind the right door; only while the right one is closed: the handles).

    python -m steve_il.envs.cabinet OUT.urdf      then scripts/convert_urdf.py --urdf OUT.urdf --usd OUT.usd --headless
"""

from __future__ import annotations

import sys
from pathlib import Path

WIDTH, DEPTH, TOP = 1.20, 0.44, 0.935  # [m] outside; TOP: of the top board above the floor
HEIGHT = 0.79  # [m] without the blocks
BLOCKS = TOP - HEIGHT
BOARD = 0.025  # [m] sides, top, bottom, shelf, back (ZED: sides 2.5 cm)
TOP_OVERHANG = 0.02  # [m] the top board ends this far in front of the right door (ZED)
SIDE_SET_BACK = 0.013  # [m] the side panels end this far behind the right door's face (ZED)

DOOR_WIDTH, DOOR_HEIGHT, DOOR_THICKNESS = 0.60, 0.70, 0.018
DOOR_GAP = 0.005  # [m] between the right door's back and the left door's face
DOOR_BOTTOM = TOP - BOARD - DOOR_HEIGHT
TRAVEL = 0.49  # [m] the opening with the right door fully open (its edge then meets the left handle)

SHELF_TOP, SHELF_DEPTH, INSIDE_DEPTH = 0.57, 0.36, 0.42
SHELF_FRONT = DEPTH - 0.02 - SHELF_DEPTH  # [m] y of the shelf's front edge (INSIDE_DEPTH - SHELF_DEPTH, set back)

HANDLE_BOTTOM, HANDLE_TOP = 0.69, 0.87
HANDLE_OUT = 0.03  # [m] the bow's outer face in the middle, from the door
HANDLE_BAR = 0.004  # [m] thickness of the bar (away from the door)
HANDLE_WIDTH = 0.012  # [m] of the bar along x (ZED)
HANDLE_INSET = 0.03  # [m] the bar's middle from the door's outer edge (ZED)

DOOR_MASS = 5.3  # [kg] chipboard, 0.6 x 0.7 x 0.018 m at 700 kg/m3
# Measured by the user on 2026-12-27 with a scale on the handle: about 450 g until the door starts to move, then 300-odd
DOOR_STATIC_FRICTION, DOOR_FRICTION = 4.4, 3.4  # [N] to start the door, to keep it sliding (for the joint's actuator)

INNER = WIDTH / 2 - BOARD  # x of the side panels' inner faces
RED, STEEL, WOOD = "0.7 0.05 0.04 1", "0.6 0.6 0.62 1", "0.80 0.72 0.58 1"


def handle_boxes(n: int = 8) -> list[tuple]:
    """The bow as ``n`` short bars: (centre y from the door's face (negative: outwards), centre z, length, tilt about x)."""
    import math

    h = HANDLE_TOP - HANDLE_BOTTOM
    zs = [HANDLE_BOTTOM + h * i / n for i in range(n + 1)]
    out = [(HANDLE_OUT - HANDLE_BAR / 2) * math.sin(math.pi * i / n) ** 0.6 for i in range(n + 1)]
    r = []
    for (z0, a), (z1, b) in zip(zip(zs, out), list(zip(zs, out))[1:]):
        r.append((-(a + b) / 2, (z0 + z1) / 2, math.hypot(z1 - z0, b - a) + 0.001, math.atan2(b - a, z1 - z0)))
    return r


def _box(size, xyz, rpy=(0.0, 0.0, 0.0), colour="wood") -> str:
    s, p, r = (" ".join(f"{v:.5f}" for v in a) for a in (size, xyz, rpy))
    g = f'<origin xyz="{p}" rpy="{r}"/><geometry><box size="{s}"/></geometry>'
    return f'    <visual>{g}<material name="{colour}"/></visual>\n    <collision>{g}</collision>\n'


def _link(name: str, boxes: list[str], mass: float, com) -> str:
    i = mass * 0.1
    return (f'  <link name="{name}">\n    <inertial><origin xyz="{com[0]:.4f} {com[1]:.4f} {com[2]:.4f}"/><mass value="{mass}"/>'
            f'<inertia ixx="{i:.4f}" iyy="{i:.4f}" izz="{i:.4f}" ixy="0" ixz="0" iyz="0"/></inertial>\n{"".join(boxes)}  </link>\n')


def body_boxes() -> dict[str, tuple]:
    """name -> (min corner, max corner) of the cabinet's fixed parts."""
    x, back, low = WIDTH / 2, DEPTH, BLOCKS
    inner_top = TOP - BOARD
    return {
        "top": ((-x, -TOP_OVERHANG, inner_top), (x, back, TOP)),
        "bottom": ((-x, 0.0, low), (x, back, DOOR_BOTTOM)),
        "left_side": ((-x, SIDE_SET_BACK, low), (-INNER, back, inner_top)),
        "right_side": ((INNER, SIDE_SET_BACK, low), (x, back, inner_top)),
        "back": ((-INNER, back - 0.02, DOOR_BOTTOM), (INNER, back, inner_top)),
        "shelf": ((-INNER, SHELF_FRONT, SHELF_TOP - BOARD), (INNER, back - 0.02, SHELF_TOP)),
        "block_left": ((-0.45, 0.03, 0.0), (-0.32, back, low)),
        "block_right": ((0.13, 0.03, 0.0), (0.26, back, low)),
    }


def door_box(right: bool) -> tuple:
    """(min corner, max corner) of a closed door's panel."""
    y = 0.0 if right else DOOR_THICKNESS + DOOR_GAP
    x = (INNER - DOOR_WIDTH, INNER) if right else (-INNER, -INNER + DOOR_WIDTH)
    return (x[0], y, DOOR_BOTTOM), (x[1], y + DOOR_THICKNESS, DOOR_BOTTOM + DOOR_HEIGHT)


def handle_x(right: bool) -> float:
    """x of the handle's middle, door closed."""
    return INNER - HANDLE_INSET if right else -INNER + HANDLE_INSET


def urdf() -> str:
    def corners(a, b, colour="wood"):
        return _box([q - p for p, q in zip(a, b)], [(p + q) / 2 for p, q in zip(a, b)], colour=colour)

    out = ['<?xml version="1.0"?>\n<!-- generated by steve_il/envs/cabinet.py -->\n<robot name="cabinet">\n']
    out += [f'  <material name="{n}"><color rgba="{c}"/></material>\n' for n, c in
            (("wood", WOOD), ("red", RED), ("steel", STEEL))]
    out.append(_link("cabinet", [corners(a, b) for a, b in body_boxes().values()], 40.0, (0, DEPTH / 2, 0.5)))
    for side in ("right", "left"):
        right = side == "right"
        a, b = door_box(right)
        parts = [corners(a, b)] + [
            _box((HANDLE_WIDTH, HANDLE_BAR, length), (handle_x(right), a[1] + y, z), (tilt, 0, 0), "red" if right else "steel")
            for y, z, length, tilt in handle_boxes()]
        out.append(_link(f"{side}_door", parts, DOOR_MASS, [(p + q) / 2 for p, q in zip(a, b)]))
        lo, hi = (-TRAVEL, 0.0) if right else (0.0, TRAVEL)
        out.append(f'  <joint name="{side}_door_joint" type="prismatic">\n    <parent link="cabinet"/><child link="{side}_door"/>\n'
                   f'    <origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>\n    <limit lower="{lo}" upper="{hi}" effort="200" velocity="2"/>\n'
                   f'  </joint>\n')  # no friction here: PhysX does not take the URDF's as newtons; the actuator gets it
    return "".join(out) + "</robot>\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(urdf())
