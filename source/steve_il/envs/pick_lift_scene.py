"""Pick-and-lift scene, the first real-robot experiment: Steve stands next to a table, the arm starts in a fixed pose
looking down at the table, the cube is somewhere in view; pick it up and lift it 30 cm (12 in). The base does not move.

Plain python / numpy (no Isaac imports): the sizes are shared by the Isaac Lab scene config, the scenario sampler and
the planner's collision world. Frame: the environment frame (the world), z up; the table's near edge (the side the
robot stands at) runs along the y axis at x = 0, the table extends to +x.

    y
    ^      +---------+
    |      |  table  |       the robot stands at x < 0, facing +x (+- BASE_YAW), anywhere along the edge
    | [R]> |    c    |       (BASE_LATERAL); the cube c is sampled in the robot's base frame, in the camera's view
    |      +---------+
    +----------------> x

Everything that depends on the real setup is in the first block (measured 2026-12-15, see each line); after a change of
the table height or the start pose, run ``scripts/pick_lift_start_pose.py`` (start arm joints and where the camera
looks).

Randomised per episode (``sample_scenario``):
* the table top height: the measured height +- ``TABLE_TOP_Z_NOISE`` (measuring error);
* where the robot stands: turned ``BASE_YAW`` from facing the table, its footprint (``BASE_FRONT_X``,
  ``BASE_HALF_WIDTH``) ``BASE_EDGE_GAP`` from the table edge at the closest point, ``BASE_LATERAL`` along it;
* the arm start: ``ARM_START`` + ``ARM_START_NOISE`` per joint;
* the cube: in the base frame, ``CUBE_REGION`` around ``CUBE_REGION_XY``, a point in the start pose's image (so it is
  in view however the robot stands), any heading; at least ``CUBE_EDGE_MARGIN`` in from the table's edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.planning import geometry as geo
from steve_il.planning.world import Prim

# --- the real setup -------------------------------------------------------------------------------------------
TABLE_TOP_Z = 0.717  # [m] table top above the floor: the wrist camera's plane fits of 2026-12-15 (0.7171-0.7179)
TABLE_DEPTH = 1.20  # [m] along x (away from the robot): "a large table", only its near edge is ever close
TABLE_WIDTH = 2.40  # [m] along y (along the edge the robot stands at)
# Colours and light matched to the real wrist camera (twin check views of 2026-12-15, scripts/twin_check.py --light
# --table-color --cube-top-color): the table reads ~140 grey in the real images (sim 142-146), the cube's top a
# dark bluish green (real (15, 53, 34) at the start pose, green 13-68 over the views). The default light (2500) overexposed everything.
LIGHT_INTENSITY = 150.0  # dome light
TABLE_COLOR = (0.55, 0.55, 0.53)  # light birch, as the D435i sees it: neutral grey
CUBE_SIZE = 0.05  # [m] edge length (its top measured 49.4 x 50.7 mm by the camera)
CUBE_TOP_COLOR = (0.018, 0.15, 0.07)  # green top (what the camera mostly sees) ...
CUBE_SIDE_COLOR = (0.80, 0.80, 0.78)  # ... white sides
CUBE_MASS = 0.010  # [kg] a hollow 3D print, "a few grams": MEASURE
DETECTOR_PROMPT = "a green cube."  # Grounding DINO found the real cube in all 15 real wrist images (median score 0.84)
# the base's footprint in base_link, what comes closest to a table: the cabinet's front (x 0.347 in the model; the
# real one at 0.31-0.32 in the wrist camera's depth) and the laser scanners at the corners (y 0.288)
BASE_FRONT_X = 0.35  # [m]
BASE_HALF_WIDTH = 0.29  # [m]

# --- chosen ------------------------------------------------------------------------------------------------------
TABLE_TOP_Z_NOISE = 0.01  # [m] uniform +-: other tables, and the calibration's error
LIFT_HEIGHT = 0.305  # [m] the expert lifts the TCP this far above the grasp (12 in)
LIFT_SUCCESS = 0.25  # [m] success: the cube's centre this far above where it rested, at the end
# where the robot stands, relative to the table's near edge (the user's setup: 5-15 cm from the edge, +-15 deg; in the
# calibration views of 2026-12-15 the edge was 0.4435 m ahead of base_link, a gap of ~0.10 m)
BASE_EDGE_GAP = (0.05, 0.15)  # [m] from the edge to the closest point of the footprint
BASE_LATERAL = (-0.30, 0.30)  # [m] base_link along the edge (y), from the table's middle
BASE_YAW = (-np.radians(15.0), np.radians(15.0))  # [rad] 0 = facing the table (+x)
# the arm's start pose: TCP START_TCP_REACH ahead of base_link, START_TCP_HOVER above the table top (nominal), tool
# pointing down, fingers closing along the base's y axis (START_CLOSING_YAW): the camera sits beyond the gripper and
# the image's bottom faces the robot, as in the real arm's home view; the arm in the same wrist configuration as
# that home pose (n.ARM_HOME_REAL), a small move from it. ARM_START: those joints, from scripts/pick_lift_start_pose.py
START_TCP_REACH = 0.75  # [m]
START_TCP_HOVER = 0.30  # [m]
START_CLOSING_YAW = -np.pi / 2  # [rad] tool x (the fingers' closing axis) in the base frame
ARM_START = (-1.828, -1.463, 1.682, -1.791, -1.565, -0.253)  # ARM_JOINTS order, for TABLE_TOP_Z = 0.717
ARM_START_NOISE = 0.02  # [rad] uniform +- per joint
# the cube: base frame, around CUBE_REGION_XY, the table point the start pose's camera sees at row CUBE_REGION_ROW of
# the image's middle column (higher than its centre, 240: the fingers fill the bottom), +- CUBE_REGION; any heading.
# In view and clear of the fingers in ~96% of the episodes, the rest partly behind a finger.
CUBE_REGION_ROW = 170  # [px] of 480 (wrist_camera.D435I_SENSOR)
CUBE_REGION_XY = (0.720, 0.042)  # [m] base frame, from scripts/pick_lift_start_pose.py
CUBE_REGION = (0.08, 0.10)  # [m] +- along the base's x, y
CUBE_EDGE_MARGIN = 0.06  # [m] the cube's centre at least this far in from every table edge

# --- derived -----------------------------------------------------------------------------------------------------
TABLE_NAME = "table"
CUBE_NAME = "cube"


def table_prim(top_z: float = TABLE_TOP_Z) -> Prim:
    """The table as one box from the floor to its top (near edge at x = 0, centred on y = 0)."""
    return Prim(TABLE_NAME, "box", (TABLE_DEPTH, TABLE_WIDTH, top_z),
                np.array([TABLE_DEPTH / 2, 0.0, top_z / 2, 1, 0, 0, 0]))


def cube_prim(x: float, y: float, yaw: float, top_z: float = TABLE_TOP_Z) -> Prim:
    """The cube resting on a table top at ``top_z``."""
    return Prim(CUBE_NAME, "box", (CUBE_SIZE,) * 3, np.array([x, y, top_z + CUBE_SIZE / 2, *geo.quat_from_yaw(yaw)]))


def cube_prim_at(pose) -> Prim:
    """The cube at a measured pose [7] (env frame)."""
    return Prim(CUBE_NAME, "box", (CUBE_SIZE,) * 3, np.asarray(pose, dtype=float))


@dataclass(frozen=True)
class PickLiftScenario:
    table_top_z: float
    base_start: tuple[float, float, float]  # x, y, yaw of base_link in the world
    arm_start: tuple[float, ...]  # 6 arm joints, ARM_JOINTS order
    cube_xy_yaw: tuple[float, float, float]  # world

    @property
    def cube_name(self) -> str:
        return CUBE_NAME

    def cube_prim(self) -> Prim:
        return cube_prim(*self.cube_xy_yaw, top_z=self.table_top_z)

    def table_prim(self) -> Prim:
        return table_prim(self.table_top_z)

    def prims(self) -> list[Prim]:
        """Everything the planner has to avoid at the start: the table and the cube."""
        return [self.table_prim(), self.cube_prim()]


def base_to_world_xy(base_xy_yaw, p_base) -> np.ndarray:
    x, y, yaw = base_xy_yaw
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([x + c * p_base[0] - s * p_base[1], y + s * p_base[0] + c * p_base[1]])


def on_table(xy, margin: float = CUBE_EDGE_MARGIN) -> bool:
    return bool(margin <= xy[0] <= TABLE_DEPTH - margin and abs(xy[1]) <= TABLE_WIDTH / 2 - margin)


def base_front_reach(yaw: float) -> float:
    """How far the footprint reaches ahead of base_link along +x (towards the table) with the base turned ``yaw``."""
    return BASE_FRONT_X * float(np.cos(yaw)) + BASE_HALF_WIDTH * abs(float(np.sin(yaw)))


def base_edge_gap(base_xy_yaw) -> float:
    """Gap between the table's near edge (x = 0) and the closest point of the base's footprint."""
    return -base_xy_yaw[0] - base_front_reach(base_xy_yaw[2])


def sample_scenario(rng: np.random.Generator) -> PickLiftScenario:
    top = TABLE_TOP_Z + float(rng.uniform(-TABLE_TOP_Z_NOISE, TABLE_TOP_Z_NOISE))
    for _ in range(1000):
        yaw = float(rng.uniform(*BASE_YAW))
        base = (-float(rng.uniform(*BASE_EDGE_GAP)) - base_front_reach(yaw), float(rng.uniform(*BASE_LATERAL)), yaw)
        local = (CUBE_REGION_XY[0] + rng.uniform(-CUBE_REGION[0], CUBE_REGION[0]),
                 CUBE_REGION_XY[1] + rng.uniform(-CUBE_REGION[1], CUBE_REGION[1]))
        xy = base_to_world_xy(base, local)
        if on_table(xy):
            break
    else:
        raise RuntimeError("no scenario with the cube on the table: check BASE_* / CUBE_REGION / the table size")
    yaw = geo.wrap_angle(base[2] + rng.uniform(0.0, np.pi / 2))  # a cube looks the same every 90 deg
    arm = tuple(float(q) for q in np.asarray(ARM_START) + rng.uniform(-ARM_START_NOISE, ARM_START_NOISE, 6))
    return PickLiftScenario(top, base, arm, (float(xy[0]), float(xy[1]), float(yaw)))
