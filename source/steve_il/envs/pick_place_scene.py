"""Pick-and-place scene: a 5 x 5 m room with two tables against opposite walls; a cube on the pick table goes to a fixed
pose on the place table.

Plain python / numpy (no Isaac imports), so the sizes are shared by the Isaac Lab scene config, the scenario sampler
and the planner's collision world. Frame: the environment frame (the world), origin in the middle of the room, z up.

    y
    ^       wall
    |  +-------------+
    |  |   PPPPPPP   |     pick table (y > 0) and place table (y < 0), long side along x, 5 cm off the wall
    |  |     [S]     |     S = where the base starts (central 2 x 2 m, facing the pick table +- 84 deg)
    |  |   QQQQQQQ   |
    |  +-------------+  ---> x

Why along y: the planner's base yaw joint is limited to [-pi, pi] (one copy of every heading), so no heading the
expert needs may sit at +-pi. Facing the pick table is yaw +pi/2, facing the place table -pi/2; the turn between them
goes through 0, and start headings stay 0.1 rad inside (0, pi).

Both tables are the whole-body pick scene's table (``whole_body_scene.TABLE``: 0.8 x 1.5 m, top at 0.45 m), and the
cube region on the pick table is the region the pick expert was tuned on there (0.15 - 0.40 m in from the near
edge, +-0.4 m sideways). The place pose is fixed: the middle of the place table, cube edges along the table edges,
marked by a thin square that is only drawn (no collision, not in the planner's world).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.envs.whole_body_scene import CUBE, TABLE, TABLE_TOP_Z, ObjectSpec
from steve_il.planning import geometry as geo
from steve_il.planning.world import Prim
from steve_il.robots import steve_names as n

ROOM_HALF = 2.5  # [m] inner faces of the walls at x, y = +-ROOM_HALF
WALL_THICKNESS = 0.10
WALL_HEIGHT = 2.0
WALL_COLOR = (0.80, 0.80, 0.78)
WALL_GAP = 0.05  # [m] between a table and the wall behind it

TABLE_DEPTH, TABLE_LENGTH, _ = TABLE.size  # 0.8 deep, 1.5 long (here: along y, along x)
TABLE_SIZE = (TABLE_LENGTH, TABLE_DEPTH, TABLE_TOP_Z)
TABLE_COLOR = (0.55, 0.40, 0.25)
_TABLE_Y = ROOM_HALF - WALL_GAP - TABLE_DEPTH / 2  # 2.05: table centres at y = +- this
PICK_TABLE = Prim("pick_table", "box", TABLE_SIZE, np.array([0.0, _TABLE_Y, TABLE_TOP_Z / 2, 1, 0, 0, 0]))
PLACE_TABLE = Prim("place_table", "box", TABLE_SIZE, np.array([0.0, -_TABLE_Y, TABLE_TOP_Z / 2, 1, 0, 0, 0]))
PICK_NEAR_EDGE_Y = _TABLE_Y - TABLE_DEPTH / 2  # +1.65: the pick table's edge facing the room
PLACE_NEAR_EDGE_Y = -_TABLE_Y + TABLE_DEPTH / 2  # -1.65
PICK_HEADING = np.pi / 2  # [rad] base yaw facing the pick table
PLACE_HEADING = -np.pi / 2

# cube on the pick table: (x, y) in the world, yaw in [0, 90 deg) (a cube looks the same every 90 deg)
CUBE_DEPTH = (0.15, 0.40)  # [m] in from the near edge (whole_body_scene: CUBE_X - its near edge at 0.5)
CUBE_X = (-0.40, 0.40)
CUBE_Y = (PICK_NEAR_EDGE_Y + CUBE_DEPTH[0], PICK_NEAR_EDGE_Y + CUBE_DEPTH[1])
CUBE_YAW = (0.0, np.pi / 2)

# where the cube goes: the middle of the place table, edges along the table's
PLACE_XY_YAW = (0.0, float(PLACE_TABLE.pose[1]), 0.0)
MARKER = ObjectSpec("place_marker", "box", (0.09, 0.09, 0.002), (0.15, 0.65, 0.25))  # drawn only
# where the expert drives the cube to before it puts it down: in front of the place table, facing it, 1.0 m from the
# place pose (the base then moves up to it with the arm reaching out, like the pick's approach)
PLACE_WAYPOINT = (PLACE_XY_YAW[0], PLACE_NEAR_EDGE_Y + 0.60, PLACE_HEADING)

# where the base (base_link origin) starts, and how it faces
START_X = (-1.0, 1.0)
START_Y = (-1.0, 1.0)
START_YAW_OFF = (-np.pi / 2 + 0.1, np.pi / 2 - 0.1)  # [rad] around PICK_HEADING; 0.1 rad off the +-pi seam
ARM_START_NOISE = 0.05  # [rad] uniform, per joint, around steve_names.ARM_READY

# [m] circle around base_link that holds the chassis and the swerve modules at any steering angle (cuRobo's collision
# spheres; tests/test_pick_place_scene.py checks it against the robot model). Used to keep start poses clear.
BASE_RADIUS = 0.48


def _walls() -> list[Prim]:
    c = ROOM_HALF + WALL_THICKNESS / 2
    long = 2 * ROOM_HALF + 2 * WALL_THICKNESS  # the walls at +-x cover the corners
    walls = []
    for name, (x, y), size in (
        ("wall_x_neg", (-c, 0.0), (WALL_THICKNESS, long, WALL_HEIGHT)),
        ("wall_x_pos", (c, 0.0), (WALL_THICKNESS, long, WALL_HEIGHT)),
        ("wall_y_neg", (0.0, -c), (2 * ROOM_HALF, WALL_THICKNESS, WALL_HEIGHT)),
        ("wall_y_pos", (0.0, c), (2 * ROOM_HALF, WALL_THICKNESS, WALL_HEIGHT)),
    ):
        walls.append(Prim(name, "box", size, np.array([x, y, WALL_HEIGHT / 2, 1, 0, 0, 0])))
    return walls


WALLS = _walls()
TABLES = [PICK_TABLE, PLACE_TABLE]
STATIC_PRIMS = [*WALLS, *TABLES]  # everything the planner avoids apart from the cube


@dataclass(frozen=True)
class PickPlaceScenario:
    cube_xy_yaw: tuple[float, float, float]  # on the pick table
    base_start: tuple[float, float, float]  # x, y, yaw of base_link in the world, yaw in (0, pi)
    arm_start: tuple[float, ...]  # 6 arm joint positions, ARM_JOINTS order

    @property
    def cube_name(self) -> str:
        return CUBE.name

    def cube_prim(self) -> Prim:
        return CUBE.prim(*self.cube_xy_yaw)

    @staticmethod
    def place_prim() -> Prim:
        """The cube where it has to end up."""
        return CUBE.prim(*PLACE_XY_YAW)

    def prims(self) -> list[Prim]:
        """Everything the planner has to avoid at the start: walls, tables and the cube."""
        return [*STATIC_PRIMS, self.cube_prim()]


def sample_scenario(rng: np.random.Generator) -> PickPlaceScenario:
    cube = (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y)), float(rng.uniform(*CUBE_YAW)))
    yaw = geo.wrap_angle(PICK_HEADING + rng.uniform(*START_YAW_OFF))
    start = (float(rng.uniform(*START_X)), float(rng.uniform(*START_Y)), float(yaw))
    arm = tuple(float(q) for q in np.asarray(n.ARM_READY) + rng.uniform(-ARM_START_NOISE, ARM_START_NOISE, 6))
    return PickPlaceScenario(cube, start, arm)
