"""The scripted experts of the cabinet tasks (``envs.cabinet_scene``): straight TCP moves between waypoints, the arm by
inverse kinematics, the base standing still. No planner: ``CabinetPool`` has the interface of ``client.ExpertPool`` and
runs in this process.

* ``open_door``: the closed fingers go in front of the door, to the right of the handle; forward beside the bar; push it
  to the left, all the way; back out. From wherever the fingers are (``open_door_moves``): beside the bar of a half-open
  door they push on, slipped off in front of it they go around it again.
* ``shelf_pick``: the open gripper goes in front of the box, the fingers left and right of its thin side; forward; close;
  lift; back out of the cabinet.

``CabinetPool`` can disturb the arm on the way (``Disturbance``): the env gets the disturbed targets, the episode keeps
the clean ones as the action, so the demonstrations show the way back to the line at full speed.

The hand points into the cabinet with the wrist camera on top, the fingers opening to the sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.envs import cabinet as cab
from steve_il.envs import cabinet_scene as cs
from steve_il.planning import arm_ik
from steve_il.planning import geometry as geo
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.whole_body_pick import PickCommand

DT = 1 / 30
SPEED, TURN = 0.15, 0.6  # [m/s], [rad/s] of the TCP between waypoints
SLOW = 0.06  # [m/s] next to things
RAMP = 0.5  # [s] to and from a move's speed
JOINT_SPEED = 1.0  # [rad/s] no joint faster than this
IK_TOL = 2e-3

TIP = 0.033  # [m] the closed fingertips reach this far past ``TCP_OFFSET`` (the robot's meshes, 2026-12-27) ...
TIP_HALF = 0.016  # ... and are this wide to each side (along the closing axis)
FRONT = 0.10  # [m] the waypoints before the cabinet: the fingertips this far from the door / the box
DOOR_TIP_Y = -0.012  # [m] the fingertips while pushing: between the door's face (0) and the handle's bar (-0.026)
DOOR_SIDE = 0.025  # [m] air between the fingers and the bar before they push
DOOR_Z = (cab.HANDLE_BOTTOM + cab.HANDLE_TOP) / 2
DOOR_END = -cab.TRAVEL + 0.004  # [m] the door's joint where the push ends (just before the stop)

GRASP_DEPTH = 0.065  # [m] the box's front face to the TCP: near its middle, or it swings in the grip
GRASP_Z = 0.015  # [m] the TCP above the box's middle
LIFT = 0.05  # [m]
OUT_Y = -0.14  # [m] the TCP's world y at the end: the box is out of the cabinet


def hand_rotation(yaw: float = 0.0) -> np.ndarray:
    """The TCP's axes in the world: z into the cabinet (turned by ``yaw``), the wrist camera (tool -y) on top."""
    z = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.stack([np.cross(y, z), y, z], 1)


def pose(p, yaw: float = 0.0) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = hand_rotation(yaw), p
    return t


@dataclass(frozen=True)
class Move:
    goal: np.ndarray  # [4, 4] TCP, world
    phase: str
    speed: float = SPEED
    hold: float = 0.0  # [s] at the goal
    blend: float = 0.0  # [m] back on the line through the goal along the world's x after this much way (0: straight there)


def contact_x(door: float) -> float:
    """The TCP's world x with the closed fingers touching the handle's bar from the right."""
    return cab.handle_x(True) + door + cab.HANDLE_WIDTH / 2 + TIP_HALF


OUTSIDE = -cab.HANDLE_OUT - 0.002  # [m] world y: the fingertips in front of the bar, not beside it
NEAR = -0.095  # [m] world y: fingertips nearer to the door than this have slipped off (nominal: ``FRONT`` away)
AT_END = 0.006  # [m] the door this close to ``DOOR_END``: pushed far enough


def open_door_moves(door: float, tcp: np.ndarray | None = None) -> list[Move]:
    """``door``: the joint's position now; ``tcp``: where the hand is now [4, 4] (world; None: in free space)."""
    x, end = contact_x(door), contact_x(DOOR_END)
    tcp_y = DOOR_TIP_Y - TIP
    push = Move(pose((end, tcp_y, DOOR_Z)), wbc.CARRY, 0.10, 0.3, blend=0.08)
    back = [Move(pose((end + 0.02, tcp_y, DOOR_Z)), wbc.RETREAT, SLOW),
            Move(pose((end + 0.02, tcp_y - FRONT, DOOR_Z)), wbc.RETREAT)]
    beside = Move(pose((x + DOOR_SIDE, tcp_y, DOOR_Z)), wbc.APPROACH, SLOW)
    tip = None if tcp is None else tcp[:3, 3] + tcp[:3, 2] * TIP
    if tip is None or tip[1] < NEAR:
        return [Move(pose((x + DOOR_SIDE, tcp_y - FRONT, DOOR_Z)), wbc.APPROACH), beside, push, *back]
    if tip[1] < OUTSIDE:  # in front of the bar: around it
        around = Move(pose((x + DOOR_SIDE, tip[1] - TIP, DOOR_Z)), wbc.APPROACH, SLOW)
        return [around, beside, push, *back]
    return back if door <= DOOR_END + AT_END else [push, *back]


def shelf_pick_moves(box_pose, close_time: float, tcp: np.ndarray | None = None) -> list[Move]:
    """``tcp``: where the hand is now [4, 4] (world): already in front of the box it goes on from there."""
    b = np.asarray(box_pose, dtype=float)
    yaw = geo.quat_to_yaw(b[3:])
    into = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    grasp = b[:3] + into * (GRASP_DEPTH - cs.BOX_SIZE[1] / 2) + [0, 0, GRASP_Z]
    front = grasp - into * (GRASP_DEPTH + TIP + FRONT)
    up = grasp + [0, 0, LIFT]
    out = np.array([up[0], OUT_Y, up[2]])
    near = tcp is not None and tcp[:3, 3] @ into > front @ into + 0.005
    return [*([] if near else [Move(pose(front, yaw), wbc.APPROACH)]), Move(pose(grasp, yaw), wbc.APPROACH, SLOW),
            Move(pose(grasp, yaw), wbc.CLOSING, hold=close_time), Move(pose(up, yaw), wbc.LIFT, SLOW),
            Move(pose(out, yaw), wbc.LIFT, 0.10)]


def _between(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    t = np.eye(4)
    w = arm_ik.rotation_vector(b[:3, :3] @ a[:3, :3].T)
    k = float(np.linalg.norm(w))
    t[:3, :3] = (arm_ik._about(w / k, s * k) if k > 1e-9 else np.eye(3)) @ a[:3, :3]
    t[:3, 3] = a[:3, 3] + s * (b[:3, 3] - a[:3, 3])
    return t


def _blended(a: np.ndarray, b: np.ndarray, s: float, blend: float) -> np.ndarray:
    """As ``_between``, but the way off the line through ``b`` along x is gone after ``blend`` m."""
    way = abs(b[0, 3] - a[0, 3])
    k = min(1.0, s * way / min(blend, way)) if way > 1e-6 else 1.0
    k = k * k * (3 - 2 * k)
    t = _between(a, b, k)
    t[0, 3] = a[0, 3] + s * (b[0, 3] - a[0, 3])
    return t


def _profile(length: float, speed: float) -> np.ndarray:
    """Fractions 0..1 at every control step of a move of ``length`` at ``speed`` with smooth ends."""
    total = max(length / speed + RAMP, 2 * RAMP)
    t = np.arange(DT, total + DT, DT) / total
    r = min(RAMP / total, 0.5)
    v = np.where(t < r, 0.5 - 0.5 * np.cos(np.pi * t / r), np.where(t > 1 - r, 0.5 + 0.5 * np.cos(np.pi * (t - 1 + r) / r), 1.0))
    s = np.cumsum(np.clip(v, 0, None))
    return s / s[-1]


class IkError(RuntimeError):
    pass


def _follow(start: np.ndarray, move: Move, fractions, inv: np.ndarray, q) -> tuple[list, float]:
    """[(joints, TCP)] along a straight move, and the fastest joint's speed [rad/s]."""
    out, fastest = [], 0.0
    for f in fractions:
        want = _blended(start, move.goal, f, move.blend) if move.blend else _between(start, move.goal, f)
        new, err = arm_ik.ik(inv @ want, q)
        if err > IK_TOL:
            raise IkError(f"no joints for {want[:3, 3].round(3)} in {move.phase} (error {err:.4f})")
        fastest = max(fastest, float(np.abs(new - q).max()) / DT)
        q = new
        out.append((q, want))
    return out, fastest


def tcp_in_world(base_xy_yaw, arm_q) -> np.ndarray:
    c, s = np.cos(base_xy_yaw[2]), np.sin(base_xy_yaw[2])
    base = np.eye(4)
    base[:2, :2], base[:2, 3] = [[c, -s], [s, c]], base_xy_yaw[:2]
    return base @ arm_ik.fk(arm_q)


def plan(moves: list[Move], base_xy_yaw, arm_q) -> tuple[list[np.ndarray], list[str], list[np.ndarray]]:
    """Joint targets, phases and TCP goals (world) for every control step."""
    base = np.eye(4)
    c, s = np.cos(base_xy_yaw[2]), np.sin(base_xy_yaw[2])
    base[:2, :2], base[:3, 3] = [[c, -s], [s, c]], [base_xy_yaw[0], base_xy_yaw[1], 0.0]
    inv = np.linalg.inv(base)
    q = np.asarray(arm_q, dtype=float)
    now = base @ arm_ik.fk(q)
    qs, phases, goals = [], [], []
    for m in moves:
        turn = float(np.linalg.norm(arm_ik.rotation_vector(m.goal[:3, :3] @ now[:3, :3].T)))
        length = float(np.linalg.norm(m.goal[:3, 3] - now[:3, 3]))
        if length > 1e-6 or turn > 1e-6:
            seconds = max(length / m.speed, turn / TURN)
            for _ in range(6):  # slower until no joint is too fast
                path, fastest = _follow(now, m, _profile(seconds, 1.0), inv, q)
                if fastest <= JOINT_SPEED:
                    break
                seconds *= 1.05 * fastest / JOINT_SPEED
            else:
                raise IkError(f"joints too fast ({fastest:.1f} rad/s) in {m.phase}")
            for q, want in path:
                qs.append(q), phases.append(m.phase), goals.append(want)
        for _ in range(round(m.hold / DT)):
            qs.append(q), phases.append(m.phase), goals.append(m.goal)
        now = m.goal
    return qs, phases, goals


MID_OFFSET, MID_TURN = 0.04, 0.12  # [m], [rad] (each axis, +-) of a start on the way


def mid_start(moves: list[Move], base_xy_yaw, arm_q, rng: np.random.Generator) -> np.ndarray:
    """Arm joints somewhere on the first move (free space), off its line: demonstrations from there show the way back."""
    c, s = np.cos(base_xy_yaw[2]), np.sin(base_xy_yaw[2])
    base = np.eye(4)
    base[:2, :2], base[:2, 3] = [[c, -s], [s, c]], base_xy_yaw[:2]
    a = base @ arm_ik.fk(arm_q)
    want = _between(a, moves[0].goal, rng.uniform(0.2, 1.0))
    q = np.asarray(arm_q, dtype=float)
    for f in np.linspace(0.1, 1.0, 10):  # there in small steps, so that the arm keeps its posture
        q, _ = arm_ik.ik(np.linalg.inv(base) @ _between(a, want, f), q)
    want[:3, 3] += rng.uniform(-MID_OFFSET, MID_OFFSET, 3)
    turn = rng.uniform(-MID_TURN, MID_TURN, 3)
    k = np.linalg.norm(turn)
    want[:3, :3] = arm_ik._about(turn / k, k) @ want[:3, :3]
    q, err = arm_ik.ik(np.linalg.inv(base) @ want, q)
    return q if err < IK_TOL else np.asarray(arm_q, dtype=float)


def start_at(tcp: np.ndarray, base_xy_yaw, arm_q, via: np.ndarray) -> np.ndarray | None:
    """Arm joints with the TCP at ``tcp`` (world), in the posture the arm gets there with from ``arm_q`` over ``via``."""
    c, s = np.cos(base_xy_yaw[2]), np.sin(base_xy_yaw[2])
    base = np.eye(4)
    base[:2, :2], base[:2, 3] = [[c, -s], [s, c]], base_xy_yaw[:2]
    inv, q = np.linalg.inv(base), np.asarray(arm_q, dtype=float)
    now = base @ arm_ik.fk(q)
    err = 0.0
    for a, b in ((now, via), (via, tcp)):
        for f in np.linspace(0.1, 1.0, 10):
            q, err = arm_ik.ik(inv @ _between(a, b, f), q)
    return q if err < IK_TOL else None


def door_start(kind: str, door: float, base_xy_yaw, arm_q, rng: np.random.Generator) -> np.ndarray | None:
    """Arm joints at the half-open door (joint at ``door``): ``push``: the fingers beside the bar, a little off the line;
    ``slipped``: in front of the bar; ``end``: as ``push``, for a door that is open."""
    if kind == "slipped":
        x, y = rng.uniform(-0.07, 0.04), rng.uniform(NEAR + 0.005, OUTSIDE - 0.006)
    else:
        x, y = rng.uniform(0.002, 0.03), rng.uniform(-0.023, -0.005)
    turn = rng.uniform(-START_TURN, START_TURN, 3)
    k = np.linalg.norm(turn)
    t = np.eye(4)
    t[:3, :3] = arm_ik._about(turn / k, k) @ hand_rotation()
    t[:3, 3] = np.array([contact_x(door) + x, y, DOOR_Z + rng.uniform(-0.025, 0.025)]) - t[:3, 2] * TIP
    return start_at(t, base_xy_yaw, arm_q, open_door_moves(door)[0].goal)


def box_start(box_pose, base_xy_yaw, arm_q, rng: np.random.Generator) -> np.ndarray | None:
    """Arm joints with the open gripper between the waypoint in front of the box and the grasp, off the line: 3 cm at the
    first, 1 cm (what the opening leaves) once the fingers are beside the box."""
    moves = shelf_pick_moves(box_pose, 1.0)
    front, grasp = moves[0].goal, moves[1].goal
    f = rng.uniform(0.03, 0.9)
    side = 0.03 + (0.01 - 0.03) * min(1.0, f * (GRASP_DEPTH + TIP + FRONT) / FRONT)
    t = _between(front, grasp, f)
    t[:3, 3] += t[:3, :3] @ [rng.uniform(-side, side), rng.uniform(-0.03, 0.03), 0.0]  # hand x: sideways, y: down
    turn = rng.uniform(-START_TURN, START_TURN, 3)
    k = np.linalg.norm(turn)
    t[:3, :3] = arm_ik._about(turn / k, k) @ t[:3, :3]
    return start_at(t, base_xy_yaw, arm_q, front)


START_TURN = 0.05  # [rad] each axis, +-


class Disturbance:
    """A slow random wander of the TCP: sums of sines, ``SIZE`` (standard deviation per axis, [m] and [rad]); it fades in
    over the first second. ``seed`` 0: none."""

    SIZE = np.array([0.003, 0.004, 0.005, 0.012, 0.012, 0.012])  # world x, y, z, about x, y, z
    PERIOD = (1.0, 5.0)  # [s]
    WAVES = 3

    def __init__(self, seed: int, scale: float = 1.0):
        rng = np.random.default_rng(seed)
        self.size = self.SIZE * (scale * rng.uniform(0.3, 1.0) if seed else 0.0)
        self.w = 2 * np.pi / rng.uniform(*self.PERIOD, (self.WAVES, 6))
        self.p = rng.uniform(0, 2 * np.pi, (self.WAVES, 6))

    def __call__(self, q, base_yaw: float, t: float) -> np.ndarray:
        """Joint offsets [6] at time ``t`` with the arm at ``q``."""
        if not self.size.any():
            return np.zeros(6)
        d = self.size * np.sqrt(2 / self.WAVES) * np.sin(self.w * t + self.p).sum(0) * min(1.0, t)
        c, s = np.cos(base_yaw), np.sin(base_yaw)
        r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # world -> base_link
        d = np.r_[r @ d[:3], r @ d[3:]]
        j = arm_ik._fk_jacobian(np.asarray(q, dtype=float))[1]
        return j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), d)


def _pose7(t: np.ndarray) -> np.ndarray:
    return np.array([*t[:3, 3], *geo.quat_from_matrix(t[:3, :3])])


class CabinetPool:
    """``client.ExpertPool``'s interface: ``reset({env: (moves, base_xy_yaw, arm_q[, disturbance's seed])})``, ``act({env: (base, arm, cube)})``."""

    restarts = 0

    def __init__(self, *_args, **_kwargs):
        self._plans: dict[int, tuple] = {}
        self._step: dict[int, int] = {}
        self._disturb: dict[int, Disturbance] = {}
        self._calm: dict[int, int] = {}  # the step from which nothing is disturbed: the gripper closes on the box
        self.failed: list[int] = []

    def reset(self, requests: dict[int, tuple]) -> dict:
        self.failed = []
        for i, (moves, base, arm, *seed) in requests.items():
            self._disturb[i] = Disturbance(*seed or (0,))
            try:
                self._plans[i], self._step[i] = plan(moves, base, arm), 0
                phases = self._plans[i][1]
                self._calm[i] = phases.index(wbc.CLOSING) if wbc.CLOSING in phases else 10**9
            except IkError as e:
                print(f"[CabinetPool] env {i}: {e}", flush=True)
                self.failed.append(i)
        return {}

    def act(self, requests: dict[int, tuple]) -> dict[int, PickCommand]:
        self.failed = []
        out = {}
        fade = round(0.5 / DT)
        for i, (base, arm, *_) in requests.items():
            qs, phases, goals = self._plans[i]
            k = self._step[i]
            self._step[i] += 1
            tcp = arm_ik.fk(arm)
            tcp = geo.base_to_world(_pose7(tcp), base)
            j = min(k, len(qs) - 1)
            size = float(np.clip((self._calm[i] - k) / fade, 0, 1))
            out[i] = PickCommand(qs[j], np.zeros(3), phases[j] if k < len(qs) else wbc.DONE, _pose7(goals[j]), tcp,
                                 arm_offset=size * self._disturb[i](qs[j], base[2], k * DT))
        return out

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass
