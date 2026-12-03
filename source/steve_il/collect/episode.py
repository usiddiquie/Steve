"""One expert pick-place episode, the parts that need no simulator (numpy only): timing, the gripper command, the
expert's reset arguments and the success check. Used by ``scripts/pick_place_demo.py`` (one env, diagnostics,
videos) and ``collect.parallel`` (many envs).

An episode: reset to the scenario of its seed (``envs.pick_place_scene.sample_scenario``), ``SETTLE_TIME`` with the
arm holding its start pose, the expert until it is done (or ``MAX_TIME``), ``FINAL_SETTLE_TIME`` holding the last
command, then ``outcome`` of where the cube came to rest.
"""

from __future__ import annotations

import numpy as np

from steve_il.envs import pick_place_scene as pps
from steve_il.planning import geometry as geo
from steve_il.planning import grasps
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.world import Prim
from steve_il.robots import gripper
from steve_il.robots.gripper import GRIP_CLOSE_RATE, GRIP_OPEN, GRIP_PRE_CLOSE, GRIP_TARGET

SETTLE_TIME = 0.5  # [s] after the reset, before the expert starts (the cube and the arm come to rest)
MAX_TIME = 60.0  # [s] of expert time per episode
FINAL_SETTLE_TIME = 1.0  # [s] after the expert, before the cube's pose is checked
FAST_CLOSE = 0.5  # [s] close quickly to just before contact ...
CLOSED_HOLD = 0.5  # [s] ... ramp slowly to GRIP_TARGET, then hold this long before lifting
PLACE_TOL = 0.03  # [m] success: the cube's centre this close to the target (sideways) ...
PLACE_YAW_TOL = np.radians(10.0)  # ... its heading this close (modulo 90 degrees) ...
REST_TOL = 0.01  # [m] ... and resting on the table (centre height)


def cube_prim(cube_pose) -> Prim:
    """The cube as the expert sees it, at its measured pose [7] (env frame)."""
    return Prim(pps.CUBE.name, "box", pps.CUBE.size, np.asarray(cube_pose, dtype=float))


def closing_command(pre: float, t: float) -> float:
    """Finger command [rad] ``t`` seconds into a close: fast to ``pre`` in ``FAST_CLOSE``, then ``GRIP_CLOSE_RATE``
    up to ``GRIP_TARGET``."""
    return min(pre * min(t / FAST_CLOSE, 1.0) + max(0.0, t - FAST_CLOSE) * GRIP_CLOSE_RATE, GRIP_TARGET)


class GripperSchedule:
    """Finger command [rad] by expert phase: open; while closing fast to ``GRIP_PRE_CLOSE`` before the angle at which
    the pads should touch the cube, then slowly to ``GRIP_TARGET``; held while lifting, carrying and placing; open
    from the opening on. ``close_time`` is how long the expert must hold still for it (``reset``'s ``close_time``)."""

    def __init__(self, cube: Prim):
        contact = gripper.finger_angle_for_width(grasps.grasp_width(cube, grasps.topdown_quat(0.0)))
        self.pre = contact - GRIP_PRE_CLOSE
        self.close_time = FAST_CLOSE + (GRIP_TARGET - self.pre) / GRIP_CLOSE_RATE + CLOSED_HOLD
        self._t_closing: float | None = None

    def command(self, phase: str, dt: float) -> float:
        if phase == wbc.CLOSING:
            self._t_closing = 0.0 if self._t_closing is None else self._t_closing + dt
            return closing_command(self.pre, self._t_closing)
        if phase in (wbc.LIFT, wbc.CARRY, wbc.PLACE):
            return GRIP_TARGET
        return GRIP_OPEN  # approach, and from the opening on


def expert_reset_args(cube: Prim, base_xy_yaw, arm_q, close_time: float) -> tuple:
    """Arguments of ``WholeBodyPickPlaceController.reset`` (and ``ExpertPool.reset``) for a new episode."""
    return ([*pps.STATIC_PRIMS, cube], cube, base_xy_yaw, arm_q, pps.TABLE_TOP_Z, pps.PLACE_XY_YAW,
            pps.PLACE_WAYPOINT, close_time)


def outcome(cube_pose, phase: str) -> dict:
    """Where the cube came to rest (env frame) against the place pose; ``success``: the expert finished and the cube
    is within ``PLACE_TOL`` / ``PLACE_YAW_TOL`` (modulo 90 degrees) of the target, resting on the table."""
    c = np.asarray(cube_pose, dtype=float)
    target = pps.PickPlaceScenario.place_prim().pose
    r = dict(
        place_err=float(np.hypot(*(c[:2] - target[:2]))),
        yaw_err=float(abs(geo.wrap_angle(4 * (geo.quat_to_yaw(c[3:]) - pps.PLACE_XY_YAW[2]))) / 4),
        height_err=float(c[2] - target[2]),
        tilt=float(geo.cube_tilt(c[3:])),
    )
    r["success"] = bool(phase == wbc.DONE and r["place_err"] <= PLACE_TOL and r["yaw_err"] <= PLACE_YAW_TOL
                        and abs(r["height_err"]) <= REST_TOL)
    return r
