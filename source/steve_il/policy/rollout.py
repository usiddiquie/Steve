"""Running the policy in an env, the parts with no Isaac in them (numpy): turning 10 Hz action chunks into 30 Hz
env actions, and judging an episode.

* ``ActionQueue``: the executed part of the last chunk (``N_ACTION_STEPS`` of ``HORIZON``), one action per 10 Hz
  step. Within a step the arm target moves linearly from the previous step's target to this step's over the
  ``RENDER_PERIOD`` control steps (the expert's target moves every control step; the action stores where it is at
  the step's end). The base twist is held for the step.
* ``GripperDriver``: the binary gripper action -> finger command. Closed: the expert's closing profile for the
  nominal cube (fast to just before contact, then slowly to ``GRIP_TARGET``), like a Robotiq gripper given a speed;
  open: open at once.
* ``Judge``: when an episode is over and whether it succeeded, from the cube's pose and the gripper action: the
  expert's success test (``collect.episode.outcome``) and the gripper open, i.e. the cube was let go.
"""

from __future__ import annotations

import numpy as np

from steve_il.collect import dataset as ds
from steve_il.collect import episode as epi
from steve_il.envs import pick_place_scene as pps
from steve_il.planning import whole_body_control as wbc
from steve_il.policy import data as pdata
from steve_il.robots.gripper import GRIP_OPEN

CONTROL_DT = pdata.POLICY_DT / ds.RENDER_PERIOD
RELEASE_TIME = 1.0  # [s] placed and the gripper open this long: the episode is over
LIFTED = 0.05  # [m] the cube this far above its start: picked
DROPPED_Z = pps.TABLE_TOP_Z - 0.1  # [m] cube centre below this: on the floor


class ActionQueue:
    def __init__(self, n_exec: int = pdata.N_ACTION_STEPS, period: int = ds.RENDER_PERIOD):
        self.n_exec, self.period = n_exec, period
        self.actions: list[np.ndarray] = []
        self.arm_prev: np.ndarray | None = None

    def reset(self, arm_q) -> None:
        self.actions = []
        self.arm_prev = np.asarray(arm_q, dtype=float).copy()

    @property
    def empty(self) -> bool:
        return not self.actions

    def push(self, chunk: np.ndarray) -> None:
        """A chunk [H, ACTION_DIM] with absolute arm targets."""
        self.actions = [np.asarray(a, dtype=float) for a in chunk[: self.n_exec]]

    def pop(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """The next 10 Hz step: base twist (normalised) [3], arm targets for its control steps [period, 6], gripper
        closed."""
        a = self.actions.pop(0)
        target = a[pdata.ARM]
        w = (np.arange(1, self.period + 1) / self.period)[:, None]
        arm = self.arm_prev + w * (target - self.arm_prev)
        self.arm_prev = target.copy()
        return a[pdata.BASE].copy(), arm, bool(a[pdata.GRIPPER] > 0.5)


class GripperDriver:
    def __init__(self, cube=None):
        """``cube``: the nominal cube (a ``Prim``; default pick_place's, fixed size)."""
        self.pre = epi.GripperSchedule(cube if cube is not None else pps.PickPlaceScenario.place_prim()).pre
        self.t_closed: float | None = None

    def reset(self) -> None:
        self.t_closed = None

    def command(self, closed: bool, dt: float = CONTROL_DT) -> float:
        if not closed:
            self.t_closed = None
            return GRIP_OPEN
        self.t_closed = 0.0 if self.t_closed is None else self.t_closed + dt
        return epi.closing_command(self.pre, self.t_closed)


class Judge:
    """Per episode: ``update`` after every 10 Hz step; ``over`` says why it should end (None: not yet);
    ``result`` after the final settle."""

    def __init__(self, cube_start_z: float, max_time: float = epi.MAX_TIME):
        self.cube_start_z, self.max_time = cube_start_z, max_time
        self.t = 0.0
        self.open_for = 0.0
        self.max_lift = 0.0
        self.t_picked: float | None = None
        self.t_placed: float | None = None
        self.over: str | None = None

    def update(self, cube_pose, gripper_closed: bool, dt: float = pdata.POLICY_DT) -> str | None:
        self.t += dt
        lift = float(cube_pose[2] - self.cube_start_z)
        self.max_lift = max(self.max_lift, lift)
        if self.t_picked is None and lift >= LIFTED:
            self.t_picked = self.t
        self.open_for = 0.0 if gripper_closed else self.open_for + dt
        placed = epi.outcome(cube_pose, wbc.DONE)["success"]
        if placed and self.t_placed is None and self.t_picked is not None:
            self.t_placed = self.t
        if placed and self.t_picked is not None and self.open_for >= RELEASE_TIME - 1e-9:
            self.over = "placed"
        elif cube_pose[2] < DROPPED_Z:
            self.over = "dropped"
        elif self.t >= self.max_time - 1e-9:
            self.over = "timeout"
        return self.over

    def result(self, cube_pose, gripper_closed: bool) -> dict:
        r = epi.outcome(cube_pose, wbc.DONE)
        r["success"] = bool(r["success"] and not gripper_closed and self.t_picked is not None)
        r.update(reason=self.over, time=self.t, picked=self.t_picked is not None, t_picked=self.t_picked,
                 t_placed=self.t_placed, max_lift=self.max_lift)
        return r


class LiftJudge:
    """Pick and lift: like ``Judge``. Over when the cube has been at least ``lift_success`` above where it rested for
    ``HOLD_TIME`` (``lifted``), when it is 10 cm below that (``dropped``), or at ``max_time``; success: lifted that
    far at the end (after the final settle, the gripper still closed)."""

    HOLD_TIME = 2.0

    def __init__(self, cube_start_z: float, lift_success: float, max_time: float = 30.0):
        self.cube_start_z, self.lift_success, self.max_time = cube_start_z, lift_success, max_time
        self.t, self.held, self.max_lift = 0.0, 0.0, 0.0
        self.t_picked: float | None = None
        self.over: str | None = None

    def update(self, cube_pose, gripper_closed: bool, dt: float = pdata.POLICY_DT) -> str | None:
        self.t += dt
        lift = float(cube_pose[2] - self.cube_start_z)
        self.max_lift = max(self.max_lift, lift)
        if self.t_picked is None and lift >= LIFTED:
            self.t_picked = self.t
        self.held = self.held + dt if lift >= self.lift_success else 0.0
        if self.held >= self.HOLD_TIME - 1e-9:
            self.over = "lifted"
        elif lift < -0.1:
            self.over = "dropped"
        elif self.t >= self.max_time - 1e-9:
            self.over = "timeout"
        return self.over

    def result(self, cube_pose, gripper_closed: bool) -> dict:
        lift = float(cube_pose[2] - self.cube_start_z)
        return dict(success=bool(lift >= self.lift_success), lifted=lift, reason=self.over, time=self.t,
                    picked=self.t_picked is not None, t_picked=self.t_picked, max_lift=self.max_lift,
                    place_err=float("nan"), yaw_err=float("nan"))


class StackJudge:
    """Approach and stack: over when the green cube rests squarely on the red one (``approach_stack_scene.stacked``)
    and the gripper has been open for ``RELEASE_TIME`` (``stacked``), when it has fallen ``cube_start_z`` - 10 cm or
    lower (off the table: ``dropped``), or at ``max_time``; success: stacked at the end (after the final settle) with
    the gripper open. ``update`` and ``result`` also take the red cube's pose."""

    def __init__(self, cube_start_z: float, max_time: float = 60.0):
        self.cube_start_z, self.max_time = cube_start_z, max_time
        self.t, self.open_for, self.max_lift = 0.0, 0.0, 0.0
        self.t_picked: float | None = None
        self.t_placed: float | None = None
        self.over: str | None = None

    def update(self, cube_pose, gripper_closed: bool, target_pose=None, dt: float = pdata.POLICY_DT) -> str | None:
        from steve_il.envs import approach_stack_scene as ass

        self.t += dt
        lift = float(cube_pose[2] - self.cube_start_z)
        self.max_lift = max(self.max_lift, lift)
        if self.t_picked is None and lift >= LIFTED:
            self.t_picked = self.t
        on = ass.stacked(ass.stack_errors(cube_pose, target_pose))
        self.open_for = self.open_for + dt if (on and not gripper_closed) else 0.0
        if on and self.t_placed is None and not gripper_closed:
            self.t_placed = self.t
        if on and self.open_for >= RELEASE_TIME - 1e-9:
            self.over = "stacked"
        elif lift < -0.1:
            self.over = "dropped"
        elif self.t >= self.max_time - 1e-9:
            self.over = "timeout"
        return self.over

    def result(self, cube_pose, gripper_closed: bool, target_pose=None) -> dict:
        from steve_il.envs import approach_stack_scene as ass

        r = ass.stack_errors(cube_pose, target_pose)
        r.update(success=bool(ass.stacked(r) and not gripper_closed), reason=self.over, time=self.t,
                 picked=self.t_picked is not None, t_picked=self.t_picked, t_placed=self.t_placed,
                 max_lift=self.max_lift, place_err=r["stack_err"], yaw_err=r["stack_yaw_err"])
        return r
