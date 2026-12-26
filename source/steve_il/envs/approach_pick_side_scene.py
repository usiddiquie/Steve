"""Approach-and-pick on the robot's right side (since 2026-12-26: the camera tower stands behind the arm and its ZED 2i
looks to the robot's right): as ``approach_pick_scene``, but the robot drives up sideways, its right side (-y of
base_link) towards the table, and picks there.

Plain python / numpy. World frame: as ``pick_lift_scene`` (the table's near edge at x = 0, the table at +x).
"Front frame": base_link turned by ``FRONT_YAW``, its x towards the table (the robot's right), its y along the robot's
own x; all distances "ahead" and "to the side" here are in it. The arm's base is ``ARM_SIDE`` to the side of base_link
in that frame and not ahead of it, so from the same stop the cube is farther from the arm than in ``approach_pick``
(0.61-0.75 m instead of 0.46-0.60 m); it reaches every cube and the 30 cm lift.
"""

from __future__ import annotations

import numpy as np

from steve_il.envs import approach_pick_scene as aps
from steve_il.envs import pick_lift_scene as pls
from steve_il.envs.approach_pick_scene import ApproachPickScenario
from steve_il.planning import geometry as geo

FRONT_YAW = -np.pi / 2  # [rad] the front frame's heading in base_link
_FRONT_IN_BASE = np.array([0.0, 0.0, 0.0, *geo.quat_from_yaw(FRONT_YAW)])
SIDE_REACH = 0.29  # [m] base_link to the footprint's right edge (the scanners; pick_lift_scene.BASE_HALF_WIDTH)
SIDE_HALF_WIDTH = 0.35  # [m] the footprint's half length, now across the approach (pick_lift_scene.BASE_FRONT_X)
ARM_SIDE = 0.205  # [m] the arm's base in the front frame's y (base_link's x)

# --- as in approach_pick_scene (the user, 2026-12-26: the same table, start and stop) ----------------------------------
STOP_GAP, STOP_GAP_NOISE, STOP_YAW_NOISE = aps.STOP_GAP, aps.STOP_GAP_NOISE, aps.STOP_YAW_NOISE
START_GAP, START_YAW, START_LATERAL = aps.START_GAP, aps.START_YAW, aps.START_LATERAL
CUBE_X = aps.CUBE_X
APPROACH_SPEED = aps.APPROACH_SPEED
STOP_CUBE_Y = (ARM_SIDE - 0.06, ARM_SIDE + 0.10)  # [m] the cube's y in the front frame at the stop: as there, from the arm

# --- the real desk, its outline measured in the ZED's pictures of 2026-12-26 (both eyes, 1 cm apart) ----------------------
# seen from the robot: 0.80 m deep, the front edge straight for 1.28 m from the left end, then curving towards the robot
DESK_DEPTH, DESK_LENGTH, DESK_THICKNESS = 0.80, 1.95, 0.025  # [m]; a thin top (nothing below it in the masks)
DESK_LEFT = 0.60  # [m] world y of its left end (+y is to the left, seen from the robot)
# (distance from the left end, how far the edge has come towards the robot)
DESK_CURVE = ((1.28, 0.0), (1.32, 0.015), (1.37, 0.042), (1.42, 0.080), (1.46, 0.108), (1.55, 0.254), (1.58, 0.373),
              (1.60, 0.45), (1.95, 0.45))
# the cube from the left end: farther right and the base (0.70 m along the edge) would stop at the curve
CUBE_FROM_LEFT = (0.10, 0.55)  # [m]
CUBE_Y = (DESK_LEFT - CUBE_FROM_LEFT[1], DESK_LEFT - CUBE_FROM_LEFT[0])

# --- the arm: as in approach_pick_scene, in the front frame -----------------------------------------------------------
START_TCP_REACH = 0.67  # [m] TCP ahead of base_link at the stop: over the middle of the cubes' region
LOOK_REACH = 0.50  # [m] ... and while it drives
# ARM_JOINTS order, for TABLE_TOP_Z = 0.717; from scripts/approach_pick_look_pose.py --side
ARM_START = (-3.351, -1.164, 1.300, -1.707, -1.565, -0.205)
ARM_LOOK = (-3.649, -2.018, 1.769, -2.313, -1.132, -0.263)
ARM_START_NOISE = aps.ARM_START_NOISE


def front_yaw(base_yaw: float) -> float:
    """Heading of the front frame in the world (0: facing the table)."""
    return geo.wrap_angle(base_yaw + FRONT_YAW)


def front_to_base(pose) -> np.ndarray:
    """A pose [7] in the front frame -> in base_link."""
    return geo.pose_mul(_FRONT_IN_BASE, np.asarray(pose, dtype=float))


def front_reach(yaw: float) -> float:
    """How far the footprint reaches ahead of base_link towards the table, the front frame turned ``yaw``."""
    return SIDE_REACH * float(np.cos(yaw)) + SIDE_HALF_WIDTH * abs(float(np.sin(yaw)))


def edge_gap(base_xy_yaw) -> float:
    """Gap between the table's near edge (x = 0) and the closest point of the footprint."""
    return -base_xy_yaw[0] - front_reach(front_yaw(base_xy_yaw[2]))


def desk_pose(top_z: float) -> np.ndarray:
    """Centre [7] of the desk's box (``DESK_DEPTH`` x ``DESK_LENGTH`` x ``DESK_THICKNESS``), its top at ``top_z``."""
    return np.array([DESK_DEPTH / 2, DESK_LEFT - DESK_LENGTH / 2, top_z - DESK_THICKNESS / 2, 1, 0, 0, 0])


def curve_gap(base_xy_yaw) -> float:
    """Gap between the footprint and the desk's curved part, the nearest pair of (corner or side point, curve point)."""
    s = np.linspace(DESK_CURVE[0][0], DESK_CURVE[-1][0], 60)
    ahead = np.interp(s, *np.array(DESK_CURVE).T)
    curve = np.stack([-ahead, DESK_LEFT - s], 1) - np.asarray(base_xy_yaw[:2])
    f = front_yaw(base_xy_yaw[2])
    x, y = curve @ [np.cos(f), np.sin(f)], curve @ [-np.sin(f), np.cos(f)]  # front frame
    return float(np.hypot(np.maximum(x - SIDE_REACH, 0), np.maximum(np.abs(y) - SIDE_HALF_WIDTH, 0)).min())


def start_goal_front(table_top_z: float) -> np.ndarray:
    """The TCP [7] (front frame) where the pick starts: over the cubes' region, tool down."""
    return np.array([START_TCP_REACH, ARM_SIDE, table_top_z + pls.START_TCP_HOVER, *aps.look_quat(0.0)])


def look_goal(base_xy_yaw, stop, cube_top_world, table_top_z: float) -> np.ndarray:
    """TCP goal [7] in base_link while the base drives (``approach_pick_scene.look_goal`` in the front frame)."""
    b = aps.look_blend(base_xy_yaw, stop)
    start = start_goal_front(table_top_z)[:3]
    look = np.array([LOOK_REACH, ARM_SIDE, table_top_z + aps.LOOK_HOVER])
    pos = start + b * (look - start)
    front = (base_xy_yaw[0], base_xy_yaw[1], base_xy_yaw[2] + FRONT_YAW)
    cube = geo.world_to_base(np.array([*cube_top_world, 1.0, 0.0, 0.0, 0.0]), front)[:3]
    return front_to_base([*pos, *aps.look_quat(aps.tilt_for_row(pos, cube))])


def sample_scenario(rng: np.random.Generator) -> ApproachPickScenario:
    top = pls.TABLE_TOP_Z + float(rng.uniform(-pls.TABLE_TOP_Z_NOISE, pls.TABLE_TOP_Z_NOISE))
    cube_xy = (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y)))
    stop_yaw = float(rng.uniform(-STOP_YAW_NOISE, STOP_YAW_NOISE))
    stop_x = -STOP_GAP - float(rng.uniform(-STOP_GAP_NOISE, STOP_GAP_NOISE)) - front_reach(stop_yaw)
    stop = (stop_x, cube_xy[1] - float(rng.uniform(*STOP_CUBE_Y)), stop_yaw - FRONT_YAW)
    yaw = float(rng.uniform(*START_YAW))
    start = (-float(rng.uniform(*START_GAP)) - front_reach(yaw), stop[1] + float(rng.uniform(*START_LATERAL)),
             yaw - FRONT_YAW)
    cube_yaw = float(rng.uniform(-np.pi / 4, np.pi / 4))
    arm = tuple(float(q) for q in np.asarray(ARM_LOOK) + rng.uniform(-ARM_START_NOISE, ARM_START_NOISE, 6))
    return ApproachPickScenario(top, start, arm, (*cube_xy, cube_yaw), stop)
