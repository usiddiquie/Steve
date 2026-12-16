"""Approach-and-pick scene: the pick-and-lift table and cube (``pick_lift_scene``), but Steve starts about a metre
away, drives up to the table and stops short of it (the real base's laser scanners stop it when it gets too close),
then picks the cube and lifts it.

Plain python / numpy (no Isaac imports). Frame: as ``pick_lift_scene`` (the table's near edge along the y axis at
x = 0, the table at +x, the robot at x < 0).

The episode (the expert, ``planning.approach_pick``):
* start: the base's footprint ``START_GAP`` from the table edge, turned ``START_YAW`` from facing it, base_link
  ``START_LATERAL`` to the side of where it will stop; the arm in the look pose (``ARM_LOOK``: the camera tilted
  forward, the table and the cube in view), ``ARM_START_NOISE`` per joint;
* drive: the base goes to the stop pose (``stop_pose``: facing the table, the footprint ``STOP_GAP`` from the edge,
  the cube ``STOP_CUBE_Y`` to the side of base_link) at most ``APPROACH_SPEED``, the arm keeps the look pose;
* pick and lift as in ``pick_lift_scene``, with the base held still.

The cube is ``CUBE_X`` in from the table edge, so from the stop pose it is where the pick-and-lift task had it
(``pick_lift_scene.CUBE_REGION_XY``: 0.64-0.80 m ahead of base_link), and ``CUBE_Y`` along the edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.envs import pick_lift_scene as pls
from steve_il.planning import geometry as geo
from steve_il.planning import grasps
from steve_il.robots import steve_names as n
from steve_il.robots import wrist_camera as wcam

# --- chosen ------------------------------------------------------------------------------------------------------
# where the base stops: the user's 6-12 in (0.15-0.30 m) from the table, one fixed distance in the middle, so that a
# view of the table means one thing; facing the table
STOP_GAP = 0.22  # [m] footprint (cabinet front, scanners) to the table edge
STOP_GAP_NOISE = 0.01  # [m] uniform +-: the expert does not stop exactly
STOP_YAW_NOISE = np.radians(2.0)  # [rad] uniform +-
STOP_CUBE_Y = (-0.06, 0.10)  # [m] the cube's y in the stop pose's base frame (pick_lift: 0.042 +- 0.10)
# where it starts: "about a metre away, facing the table with some variation in the angle"
START_GAP = (0.90, 1.10)  # [m] footprint to the table edge
START_YAW = (-np.radians(20.0), np.radians(20.0))  # [rad] 0 = facing the table (+x)
START_LATERAL = (-0.30, 0.30)  # [m] base_link's y relative to the stop pose
# the cube on the table: in from the near edge (base frame x at the stop pose = this + the stop's base_link offset)
CUBE_X = (0.10, 0.24)  # [m]
CUBE_Y = (-0.60, 0.60)  # [m] along the edge, from the table's middle
# the base's speed while it drives (the real base near a table): the planner's limits (body frame)
APPROACH_SPEED = (0.25, 0.25, 0.5)  # [m/s, m/s, rad/s]
# the arm while the base drives (``look_goal``): the TCP from LOOK_REACH ahead of base_link and LOOK_HOVER above the
# table top (far from the stop) over to the pick-and-lift start pose's TCP (at the stop), smoothly over the last
# BLEND_DIST of the drive; the tool turned from pointing down towards +x (fingers closing along the base's y as in the
# pick-and-lift start pose) just so far that the cube's top is at the image row the pick-and-lift start pose has it at
# (pick_lift_scene.CUBE_REGION_ROW), at most LOOK_TILT (the camera mount already tilts the view back towards the
# gripper: 60 deg is the camera looking ~40 deg ahead of straight down). The arm starts in the look pose (ARM_LOOK,
# LOOK_TILT): the cube is in view from the start in ~90 % of the scenarios (the rest are turned or off to the side
# enough to have it beside the image). ARM_LOOK: from scripts/approach_pick_look_pose.py
LOOK_REACH = 0.65  # [m]
LOOK_HOVER = 0.65  # [m]
LOOK_TILT = np.radians(60.0)  # [rad]
BLEND_DIST = 0.40  # [m] (+ BLEND_YAW_SCALE x the heading still to turn)
BLEND_YAW_SCALE = 0.5  # [m/rad]
ARM_LOOK = (-2.215, -2.174, 1.830, -2.177, -1.019, -0.351)  # ARM_JOINTS order, for TABLE_TOP_Z = 0.717
ARM_START_NOISE = pls.ARM_START_NOISE  # [rad] uniform +- per joint


def look_blend(base_xy_yaw, stop) -> float:
    """How far the arm is in the look pose (1) rather than the pick start pose (0), from how far the base still has
    to go: 1 farther than BLEND_DIST, then smoothly down to 0 at the stop."""
    d = float(np.hypot(stop[0] - base_xy_yaw[0], stop[1] - base_xy_yaw[1]))
    d += BLEND_YAW_SCALE * abs(float(np.angle(np.exp(1j * (stop[2] - base_xy_yaw[2])))))
    x = min(max(d / BLEND_DIST, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def look_quat(tilt: float) -> np.ndarray:
    """TCP orientation (base frame): tool down, closing along START_CLOSING_YAW, turned ``tilt`` about the base's y so
    tool z leans towards +x (ahead)."""
    pitch = np.array([np.cos(-tilt / 2), 0.0, np.sin(-tilt / 2), 0.0])
    return geo.quat_mul(pitch, grasps.topdown_quat(pls.START_CLOSING_YAW))


_TILTS = np.radians(np.arange(0.0, np.degrees(LOOK_TILT) + 0.01, 0.25))


def _cam_in_tcp(cam: wcam.CameraModel = wcam.D435I_SENSOR) -> tuple[np.ndarray, np.ndarray]:
    """Camera rotation [3, 3] and position [3] in the TCP frame (the TCP is tool0 moved by TCP_OFFSET, not turned)."""
    return cam.mount_rotation(), np.asarray(cam.mount_pos, dtype=float) - np.asarray(n.TCP_OFFSET, dtype=float)


def tilt_for_row(tcp_pos, cube_top, row: float = pls.CUBE_REGION_ROW, cam: wcam.CameraModel = wcam.D435I_SENSOR) -> float:
    """The tilt (0 .. LOOK_TILT) that puts ``cube_top`` (base frame) nearest image row ``row`` with the TCP at
    ``tcp_pos`` (base frame); a point behind the camera counts as above the image."""
    r_mount, p_mount = _cam_in_tcp(cam)
    best, best_err = 0.0, np.inf
    for t in _TILTS:
        r_tool = np.stack([geo.quat_rotate(look_quat(t), e) for e in np.eye(3)], axis=1)
        pc = (r_tool @ r_mount).T @ (np.asarray(cube_top) - (tcp_pos + r_tool @ p_mount))
        v = cam.cy + cam.fy * pc[1] / pc[2] if pc[2] > 1e-3 else -np.inf
        err = abs(v - row)
        if err < best_err:
            best, best_err = float(t), err
    return best


def look_goal(base_xy_yaw, stop, cube_top_world, table_top_z: float) -> np.ndarray:
    """TCP goal [7] in the base frame while the base drives (see LOOK_REACH .. BLEND_DIST)."""
    b = look_blend(base_xy_yaw, stop)
    start = np.array([pls.START_TCP_REACH, 0.0, table_top_z + pls.START_TCP_HOVER])
    look = np.array([LOOK_REACH, 0.0, table_top_z + LOOK_HOVER])
    pos = start + b * (look - start)
    cube = geo.world_to_base(np.array([*cube_top_world, 1.0, 0.0, 0.0, 0.0]), base_xy_yaw)[:3]
    return np.array([*pos, *look_quat(tilt_for_row(pos, cube))])


def stop_base_x(gap: float = STOP_GAP, yaw: float = 0.0) -> float:
    """base_link's x when the footprint is ``gap`` from the table edge, turned ``yaw``."""
    return -gap - pls.base_front_reach(yaw)


@dataclass(frozen=True)
class ApproachPickScenario:
    table_top_z: float
    base_start: tuple[float, float, float]  # x, y, yaw of base_link in the world
    arm_start: tuple[float, ...]  # 6 arm joints, ARM_JOINTS order
    cube_xy_yaw: tuple[float, float, float]  # world
    stop: tuple[float, float, float]  # where the expert stops the base (x, y, yaw), world

    @property
    def cube_name(self) -> str:
        return pls.CUBE_NAME

    def cube_prim(self):
        return pls.cube_prim(*self.cube_xy_yaw, top_z=self.table_top_z)

    def table_prim(self):
        return pls.table_prim(self.table_top_z)

    def prims(self) -> list:
        return [self.table_prim(), self.cube_prim()]


def sample_scenario(rng: np.random.Generator) -> ApproachPickScenario:
    top = pls.TABLE_TOP_Z + float(rng.uniform(-pls.TABLE_TOP_Z_NOISE, pls.TABLE_TOP_Z_NOISE))
    cube_xy = (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y)))
    stop_yaw = float(rng.uniform(-STOP_YAW_NOISE, STOP_YAW_NOISE))
    stop_x = stop_base_x(STOP_GAP + float(rng.uniform(-STOP_GAP_NOISE, STOP_GAP_NOISE)), stop_yaw)
    stop = (stop_x, cube_xy[1] - float(rng.uniform(*STOP_CUBE_Y)), stop_yaw)
    yaw = float(rng.uniform(*START_YAW))
    start = (-float(rng.uniform(*START_GAP)) - pls.base_front_reach(yaw), stop[1] + float(rng.uniform(*START_LATERAL)),
             yaw)
    cube_yaw = float(rng.uniform(-np.pi / 4, np.pi / 4))  # a cube looks the same every 90 deg
    arm = tuple(float(q) for q in np.asarray(ARM_LOOK) + rng.uniform(-ARM_START_NOISE, ARM_START_NOISE, 6))
    return ApproachPickScenario(top, start, arm, (*cube_xy, cube_yaw), stop)
