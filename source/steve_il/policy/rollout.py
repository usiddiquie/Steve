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
from steve_il.planning import arm_ik
from steve_il.planning import whole_body_control as wbc
from steve_il.policy import data as pdata
from steve_il.policy import smooth_chunk
from steve_il.robots.gripper import GRIP_OPEN

CONTROL_DT = pdata.POLICY_DT / ds.RENDER_PERIOD
RELEASE_TIME = 1.0  # [s] placed and the gripper open this long: the episode is over
LIFTED = 0.05  # [m] the cube this far above its start: picked
DROPPED_Z = pps.TABLE_TOP_Z - 0.1  # [m] cube centre below this: on the floor


def pick_sample(arm: np.ndarray, prev_tail: np.ndarray | None, n_exec: int = pdata.N_ACTION_STEPS) -> int:
    """Which of several sampled chunks to run: ``arm`` [S, H, 6] their absolute arm targets. With ``prev_tail`` (the
    run chunk's arm targets after its executed steps, [H - n_exec, 6]: where it meant to go next) the sample that
    starts closest to it (mean distance over the overlap), so that one chunk carries on the last; without, the
    medoid of the executed steps (the least unusual sample)."""
    if len(arm) == 1:
        return 0
    if prev_tail is not None and len(prev_tail):
        k = min(len(prev_tail), n_exec)
        return int(np.argmin(np.linalg.norm(arm[:, :k] - prev_tail[None, :k], axis=-1).mean(-1)))
    a = arm[:, :n_exec].reshape(len(arm), -1)
    return int(np.argmin(np.linalg.norm(a[:, None] - a[None], axis=-1).sum(1)))


class ActionQueue:
    """``smooth``: (v_max, a_max) to run each chunk's arm as ``smooth_chunk.SmoothChunk`` (as the real bridge's
    ``--smooth``; the chunk then takes as many 10 Hz steps as its duration, its twists and gripper flags stretched
    with it), None for the targets as they are."""

    def __init__(self, n_exec: int = pdata.N_ACTION_STEPS, period: int = ds.RENDER_PERIOD,
                 smooth: tuple[float, float] | None = None):
        self.n_exec, self.period, self.smooth = n_exec, period, smooth
        self.actions: list[tuple[np.ndarray, np.ndarray, bool]] = []
        self.arm_prev: np.ndarray | None = None
        self.tail: np.ndarray | None = None  # the last chunk's arm targets after its executed steps (pick_sample)

    def reset(self, arm_q) -> None:
        self.actions, self.tail = [], None
        self.arm_prev = np.asarray(arm_q, dtype=float).copy()

    @property
    def empty(self) -> bool:
        return not self.actions

    def push(self, chunk: np.ndarray) -> None:
        """A chunk [H, ACTION_DIM] with absolute arm targets."""
        chunk = np.asarray(chunk, dtype=float)
        exe, self.tail = chunk[: self.n_exec], chunk[self.n_exec:, pdata.ARM].copy()
        P, self.actions = self.period, []
        if self.smooth is None:
            # within a step the arm target moves linearly from the last step's target to this one's
            w = (np.arange(1, P + 1) / P)[:, None]
            prev = self.arm_prev
            for a in exe:
                target = a[pdata.ARM]
                self.actions.append((a[pdata.BASE].copy(), prev + w * (target - prev), bool(a[pdata.GRIPPER] > 0.5)))
                prev = target
            self.arm_prev = prev.copy()
            return
        sc = smooth_chunk.SmoothChunk(self.arm_prev, exe[:, pdata.ARM], dt=pdata.POLICY_DT,
                                      v_max=self.smooth[0], a_max=self.smooth[1])
        steps, f = round(sc.duration / pdata.POLICY_DT), sc.stretch
        for j in range(steps):
            a = exe[min(int(j / f + 1e-9), len(exe) - 1)]
            arm = sc.at((j * P + np.arange(1, P + 1)) * pdata.POLICY_DT / P)[0]
            self.actions.append((a[pdata.BASE] / f, arm, bool(a[pdata.GRIPPER] > 0.5)))
        self.arm_prev = sc.q1.copy()

    def pop(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """The next 10 Hz step: base twist (normalised) [3], arm targets for its control steps [period, 6], gripper
        closed."""
        return self.actions.pop(0)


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


class CabinetJudge:
    """open_door, shelf_pick, cabinet_full: over when the task's outcome (``tasks.Task.outcome``) has been a success for
    ``HOLD_TIME`` (``done``), when the box has fallen (``dropped``), or at ``max_time``; success: still so at the end."""

    HOLD_TIME = 2.0

    def __init__(self, task, scenario, max_time: float):
        self.task, self.scenario, self.max_time = task, scenario, max_time
        self.t, self.held, self.max_lift = 0.0, 0.0, 0.0
        self.t_picked: float | None = None  # when it first was a success
        self.over: str | None = None

    def _outcome(self, cube_pose, gripper_closed: bool, door) -> dict:
        r = self.task.outcome(self.scenario, cube_pose, wbc.DONE, door)
        return {**r, "success": r["success"] and not (self.task.lets_go and gripper_closed)}

    def update(self, cube_pose, gripper_closed: bool, door, dt: float = pdata.POLICY_DT) -> str | None:
        self.t += dt
        r = self._outcome(cube_pose, gripper_closed, door)
        lift = float(cube_pose[2] - self.scenario.box_pose()[2])
        self.max_lift = max(self.max_lift, lift)
        self.held = self.held + dt if r["success"] else 0.0
        if r["success"] and self.t_picked is None:
            self.t_picked = self.t
        if self.held >= self.HOLD_TIME - 1e-9:
            self.over = "done"
        elif lift < -0.1:
            self.over = "dropped"
        elif self.t >= self.max_time - 1e-9:
            self.over = "timeout"
        return self.over

    def result(self, cube_pose, gripper_closed: bool, door) -> dict:
        r = self._outcome(cube_pose, gripper_closed, door)
        lift = float(cube_pose[2] - self.scenario.box_pose()[2])
        return {**r, "door": float(np.asarray(door).reshape(-1)[0]), "lifted": lift, "reason": self.over, "time": self.t,
                "picked": self.t_picked is not None, "t_picked": self.t_picked, "max_lift": self.max_lift,
                "place_err": float("nan"), "yaw_err": float("nan")}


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


GRIPPER_TCP = 0.163 - 0.148324  # [m] the robot's gripper_tcp past arm_ik's TCP
AT_STOP = 0.004  # [m] this close to the boundary the hand is there


def stop_at_box(chunk: np.ndarray, q_now, point, heading: float, past: float, n_exec: int, is_open: bool) -> np.ndarray:
    """A whole predicted chunk [H, ACTION_DIM] (absolute) with the gripper's TCP never more than ``past`` [m] behind ``point``
    (the box's centre as measured before the run, x y; ``heading``: the cabinet front's). If the hand is there, still open, and
    the policy wants on for all it would execute, its own plan is taken from where it closes the gripper: the motion before that
    is what the boundary takes away.

    Why: in the demonstrations the palm meets the box and pushes it 2.5 cm before the gripper closes. The wrist camera's picture
    stays the same from there on; the real one differs a little, so the policy went on (robot, 2026-12-31)."""
    out = np.array(chunk, dtype=np.float64)
    n = np.array([-np.sin(heading), np.cos(heading)])

    def depth(q):
        T = arm_ik.fk(q)
        return float(n @ (T[:2, 3] + GRIPPER_TCP * T[:2, 2] - np.asarray(point, float)[:2]))

    closes = np.nonzero(out[:, pdata.GRIPPER] > 0.5)[0]
    if (is_open and len(closes) and closes[0] > 0 and depth(q_now) > past - AT_STOP
            and all(depth(q) > past - AT_STOP for q in out[:n_exec, pdata.ARM])):
        k = closes[0]
        out = np.concatenate([out[k:], np.repeat(out[-1:], k, axis=0)])
    out[:, pdata.ARM] = arm_ik.keep_off(out[:, pdata.ARM], np.asarray(point, float)[:2], heading, -past, GRIPPER_TCP)
    return out


class CabinetBounds:
    """cabinet_full: ``arm_ik.keep_off`` the door until it is open, then ``stop_at_box``. The door is open once the gripper, closed
    to push it (up to cabinet_full_v2), has opened again; or once the open hand has gone ``PUSHED`` along the door at the handle
    and is back off it, unless the handle is seen where it was. The door's face is the last one measured with the arm at rest
    (the base stands when the arm starts), the box the median of the first ``BOXES`` measurements after the door with the hand
    still well before it."""

    BOXES, BEFORE, AT_REST = 5, 0.12, 0.1  # -, [m], [rad]
    PUSHED, STILL_SHUT = 0.30, 0.15  # [m] the hand's way along the door; the handle's, if it is seen
    AT_DOOR, OFF_DOOR = 0.03, 0.06  # [m] the fingertips from the door's face

    def __init__(self, door_gap: float, box_stop: float, tip: float, open_tip: float, rest):
        self.door_gap, self.box_stop, self.tip, self.open_tip, self.rest = door_gap, box_stop, tip, open_tip, np.asarray(rest, float)
        self.closed_once = self.door_done = self.picked = False
        self.door, self.boxes, self.at_door = None, [], None

    @property
    def box(self):
        return np.median(self.boxes, axis=0) if self.boxes else None

    def seen(self, q, is_open: bool, door, heading: float, box) -> None:
        """A decision's measurements: ``door`` x, y on its face, ``heading``, ``box`` x, y (NaN: not seen), base_link."""
        if not is_open:
            self.closed_once, self.picked = True, self.door_done
        elif self.closed_once or self._pushed(q, door):
            self.door_done = True
        if np.abs(np.asarray(q) - self.rest).max() < self.AT_REST and not self.door_done and np.isfinite([*door, heading]).all():
            self.door = (float(door[0]), float(door[1])), float(heading)
        if (self.door_done and not self.picked and self.door is not None and len(self.boxes) < self.BOXES and np.isfinite(box[:2]).all()
                and box[1] - arm_ik.fk(q)[1, 3] > self.BEFORE):
            self.boxes.append(np.array(box[:2], float))

    def _pushed(self, q, handle) -> bool:
        """The open hand has pushed the door open and is back off it. ``handle``: x, y on the door behind it, as seen now."""
        if self.door is None:
            return False
        (face, heading), T = self.door, arm_ik.fk(q)
        along, into = np.array([np.cos(heading), np.sin(heading)]), np.array([-np.sin(heading), np.cos(heading)])
        d = T[:2, 3] + self.open_tip * T[:2, 2] - face
        if into @ d > -self.AT_DOOR:
            self.at_door = max(self.at_door if self.at_door is not None else -np.inf, float(along @ d))  # where it began
        if self.at_door is None or into @ d > -self.OFF_DOOR or self.at_door - along @ d < self.PUSHED:
            return False
        return not (np.isfinite(handle).all() and abs(along @ (np.asarray(handle, float) - face)) < self.STILL_SHUT)

    def apply(self, chunk: np.ndarray, q, is_open: bool, n_exec: int) -> np.ndarray:
        if self.door is None:
            return chunk
        if not self.door_done:
            out = np.array(chunk, dtype=np.float64)
            out[:, pdata.ARM] = arm_ik.keep_off(out[:, pdata.ARM], *self.door, self.door_gap, self.open_tip if is_open else self.tip)
            return out
        if not self.boxes:
            return chunk
        return stop_at_box(chunk, q, self.box, self.door[1], self.box_stop, n_exec, is_open)
