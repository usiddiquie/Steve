"""Approach-and-stack scene: approach_pick's table, start and drive (``approach_pick_scene``), with two cubes on the
table: the green-top cube to pick and the red-top cube (the target) to put it on. Same size, both white on the sides.

Plain python / numpy (no Isaac imports). Frame: as ``pick_lift_scene`` (the table's near edge along the y axis at
x = 0, the table at +x, the robot at x < 0).

The episode (the expert, ``planning.approach_stack``):
* start and drive as in approach_pick; the arm's look pose keeps the point between the two cubes in view;
* the stop pose: facing the table, the footprint ``STOP_GAP`` from the edge, the cubes' midpoint ``STOP_PAIR_Y`` to
  the side of base_link;
* pick the green cube (a top-down grasp whose closing line is at least 45 deg off the line to the red cube, so no
  finger comes down next to it), lift it ``STACK_LIFT``, put it on the red cube, edges lined up (any of the four
  headings), open, retreat ``RETREAT_HEIGHT`` up.

Both cubes ``CUBE_X`` in from the table edge (approach_pick's), ``CUBE_GAP`` apart (centre to centre, any direction),
independent headings. Success (``outcome``): the green cube rests on the red one, centres within ``STACK_TOL``
sideways, headings within ``STACK_YAW_TOL`` (modulo 90 deg), the expert done (gripper open, retreated).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.envs import approach_pick_scene as aps
from steve_il.envs import pick_lift_scene as pls
from steve_il.planning import geometry as geo
from steve_il.planning.world import Prim

# --- chosen ------------------------------------------------------------------------------------------------------
TARGET_NAME = "target"
TARGET_TOP_COLOR = (0.30, 0.025, 0.02)  # red top, about as dark as the green one (CUBE_TOP_COLOR); real: not seen yet
DETECTOR_PROMPT_TARGET = "a red cube."
CUBE_GAP = (0.10, 0.20)  # [m] centre to centre (the user: at least 10 cm, so the gripper fits between them)
STOP_PAIR_Y = aps.STOP_CUBE_Y  # [m] the cubes' midpoint's y in the stop pose's base frame
STACK_LIFT = 0.10  # [m] the TCP goes this far up from the grasp before it moves over the red cube
PLACE_FUNNEL_HEIGHT = 0.10  # [m] the held cube comes down over the red one from this high (5 cm clear of its top)
RETREAT_HEIGHT = 0.10  # [m] straight up after letting go
STACK_TOL = 0.015  # [m] success: centres this close sideways ...
STACK_YAW_TOL = np.radians(10.0)  # ... headings this close (modulo 90 deg) ...
STACK_REST_TOL = 0.01  # [m] ... and the green cube's centre one cube above the red one's, this close


@dataclass(frozen=True)
class ApproachStackScenario:
    table_top_z: float
    base_start: tuple[float, float, float]  # x, y, yaw of base_link in the world
    arm_start: tuple[float, ...]  # 6 arm joints, ARM_JOINTS order
    cube_xy_yaw: tuple[float, float, float]  # the green cube, world
    target_xy_yaw: tuple[float, float, float]  # the red cube, world
    stop: tuple[float, float, float]  # where the expert stops the base (x, y, yaw), world

    @property
    def cube_name(self) -> str:
        return pls.CUBE_NAME

    def cube_prim(self) -> Prim:
        return pls.cube_prim(*self.cube_xy_yaw, top_z=self.table_top_z)

    def target_prim(self) -> Prim:
        return target_prim(*self.target_xy_yaw, top_z=self.table_top_z)

    def table_prim(self) -> Prim:
        return pls.table_prim(self.table_top_z)

    def prims(self) -> list[Prim]:
        return [self.table_prim(), self.cube_prim(), self.target_prim()]


def target_prim(x: float, y: float, yaw: float, top_z: float = pls.TABLE_TOP_Z) -> Prim:
    """The red cube resting on a table top at ``top_z``."""
    p = pls.cube_prim(x, y, yaw, top_z)
    return Prim(TARGET_NAME, p.kind, p.size, p.pose)


def target_prim_at(pose) -> Prim:
    """The red cube at a measured pose [7] (env frame)."""
    return Prim(TARGET_NAME, "box", (pls.CUBE_SIZE,) * 3, np.asarray(pose, dtype=float))


def look_point(cube_xy, target_xy) -> np.ndarray:
    """[2] where the arm's look pose aims (world): between the cubes."""
    return (np.asarray(cube_xy[:2], dtype=float) + np.asarray(target_xy[:2], dtype=float)) / 2


def sample_scenario(rng: np.random.Generator) -> ApproachStackScenario:
    top = pls.TABLE_TOP_Z + float(rng.uniform(-pls.TABLE_TOP_Z_NOISE, pls.TABLE_TOP_Z_NOISE))
    for _ in range(1000):
        cube = np.array([rng.uniform(*aps.CUBE_X), rng.uniform(*aps.CUBE_Y)])
        a, d = rng.uniform(-np.pi, np.pi), rng.uniform(*CUBE_GAP)
        target = cube + d * np.array([np.cos(a), np.sin(a)])
        if aps.CUBE_X[0] <= target[0] <= aps.CUBE_X[1] and abs(target[1]) <= aps.CUBE_Y[1]:
            break
    else:
        raise RuntimeError("no scenario with both cubes in the region: check CUBE_GAP / approach_pick_scene.CUBE_*")
    mid = look_point(cube, target)
    stop_yaw = float(rng.uniform(-aps.STOP_YAW_NOISE, aps.STOP_YAW_NOISE))
    stop_x = aps.stop_base_x(aps.STOP_GAP + float(rng.uniform(-aps.STOP_GAP_NOISE, aps.STOP_GAP_NOISE)), stop_yaw)
    stop = (stop_x, float(mid[1]) - float(rng.uniform(*STOP_PAIR_Y)), stop_yaw)
    yaw = float(rng.uniform(*aps.START_YAW))
    start = (-float(rng.uniform(*aps.START_GAP)) - pls.base_front_reach(yaw),
             stop[1] + float(rng.uniform(*aps.START_LATERAL)), yaw)
    cube_yaw, target_yaw = (float(v) for v in rng.uniform(-np.pi / 4, np.pi / 4, 2))
    arm = tuple(float(q) for q in np.asarray(aps.ARM_LOOK) + rng.uniform(-aps.ARM_START_NOISE, aps.ARM_START_NOISE, 6))
    return ApproachStackScenario(top, start, arm, (float(cube[0]), float(cube[1]), cube_yaw),
                                 (float(target[0]), float(target[1]), target_yaw), stop)


def stack_errors(cube_pose, target_pose) -> dict:
    """How far the green cube is from sitting squarely on the red one: sideways [m], heading modulo 90 deg [rad],
    height of its centre above one cube on top of the red one's [m]."""
    c, t = np.asarray(cube_pose, dtype=float), np.asarray(target_pose, dtype=float)
    return dict(stack_err=float(np.hypot(*(c[:2] - t[:2]))),
                stack_yaw_err=float(abs(geo.wrap_angle(4 * (geo.quat_to_yaw(c[3:]) - geo.quat_to_yaw(t[3:])))) / 4),
                stack_height_err=float(c[2] - t[2] - pls.CUBE_SIZE),
                tilt=float(geo.cube_tilt(c[3:])))


def stacked(errors: dict) -> bool:
    return (errors["stack_err"] <= STACK_TOL and errors["stack_yaw_err"] <= STACK_YAW_TOL
            and abs(errors["stack_height_err"]) <= STACK_REST_TOL)
