"""The base's way to the cabinet in a cabinet_full run: how far it still is, which twist may be sent, when it must stand (numpy only:
runs on the robot next to cabinet_bridge.py; no ROS here, so the tests need none).

The tower camera measures the red handle and the cabinet's front (the server's ``where`` before the run, then with every
chunk); the odometry carries both on between the measurements. None of this is told to the policy.

The base goes only while the arm rests. ``Drive.tick`` gives the twist to send every ``PERIOD`` s: the running chunk's, slower
than ``base_cap`` allows for what is left to ``stop_gap``, zero when it is too small to mean anything or the base is locked. It is
locked for good when the arm starts to work, ``stop_gap`` from the cabinet, or when a scanner sees something close.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import base_cap  # noqa: E402  (on the robot: copied next to this file)
except ImportError:  # in the repository
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'source', 'steve_il', 'policy'))
    import base_cap  # noqa: E402

PERIOD = 0.05  # [s]
REACH, HALF_LENGTH = 0.29, 0.35  # [m] base_link to the footprint's left edge (Steve_il cabinet_scene.SIDE_REACH), half its length
SPEED = np.array([0.25, 0.25, 0.3])  # [m/s, m/s, rad/s] cabinet_scene.DRIVE_SPEED
REST = 0.015  # [m/s], [rad/s] a slower twist is none (eval_policy.BASE_REST)
HOLD = 0.3  # [s] a chunk's last twist goes on this long while the next chunk is made, then zero
NOT_FOLLOWING = 0.25  # [m] commanded while the base has not moved: it does not get its commands (2026-12-27)
JUMP = 0.08  # [m] the camera's handle this far from where the odometry has it: one of the two is wrong
STOP_GAP, HARD_GAP, SCAN_STOP = 0.45, 0.40, 0.25  # [m] the demonstrations stand 0.49 .. 0.53 m away
MAX_DRIVE = 1.0  # [m]


def turned(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def to_odom(p, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.array([pose[0] + c * p[0] - s * p[1], pose[1] + s * p[0] + c * p[1]])


def to_base(p, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = np.asarray(p) - np.asarray(pose[:2])
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def gap_to(point, heading):
    """[m] the footprint's nearest corner to the front through ``point`` (base_link, x y) with this ``heading`` [rad]."""
    n = np.array([-np.sin(heading), np.cos(heading)])
    return float(n @ np.asarray(point) - max(n @ [x, REACH] for x in (-HALF_LENGTH, HALF_LENGTH)))


class Drive:
    def __init__(self, stop_gap=STOP_GAP, hard_gap=HARD_GAP, scan_stop=SCAN_STOP, max_drive=MAX_DRIVE):
        self.stop_gap, self.hard_gap, self.scan_stop, self.max_drive = stop_gap, hard_gap, scan_stop, max_drive
        self.locked, self.chunk, self.start, self.sent = None, None, None, 0.0
        self.cap = base_cap.BaseCap(PERIOD)
        self.handle = self.face = self.heading = self.height = None  # odometry frame

    # -- where the cabinet is --------------------------------------------------------------------------------------
    def measured(self, handle, front, pose):
        """``handle`` [3] and ``front`` (y at the handle's x, heading) in base_link with the base at ``pose`` (odometry x, y,
        yaw), as the server measures them. Why the run must stop, or None. NaN: nothing seen, the odometry goes on alone."""
        handle, front = np.asarray(handle, float), np.asarray(front, float)
        if not (np.isfinite(handle).all() and np.isfinite(front).all()):
            return None
        at = to_odom(handle, pose)
        if self.handle is not None:
            off = float(np.linalg.norm(at - self.handle))
            if off > JUMP:
                return f'the camera has the handle {off:.2f} m from where the odometry has it'
        self.handle, self.height = at, float(handle[2])
        self.face = to_odom([handle[0], front[0]], pose)
        self.heading = turned(pose[2] + front[1])
        if self.start is None:
            self.start = np.array(pose[:2], float)
        return None

    def now(self, pose):
        """The handle [3] and the front (y, heading) in base_link now."""
        h, f = to_base(self.handle, pose), to_base(self.face, pose)
        return np.array([*h, self.height]), np.array([f[1], turned(self.heading - pose[2])])

    def gap(self, pose):
        return None if self.face is None else gap_to(to_base(self.face, pose), turned(self.heading - pose[2]))

    def driven(self, pose):
        return 0.0 if self.start is None else float(np.linalg.norm(np.asarray(pose[:2]) - self.start))

    # -- what is sent ----------------------------------------------------------------------------------------------
    def run(self, now, twists, step):
        """A chunk starts: its twists [n, 3], ``step`` s each."""
        self.chunk = (now, np.array(twists, float), step)

    def lock(self, why):
        if self.locked is None:
            self.locked = why

    def wanted(self, now):
        if self.locked is not None or self.chunk is None:
            return np.zeros(3)
        t0, twists, step = self.chunk
        k = int((now - t0) // step)
        if k < 0 or now - t0 >= len(twists) * step + HOLD:
            return np.zeros(3)
        t = twists[min(k, len(twists) - 1)]
        if np.hypot(t[0], t[1]) < REST and abs(t[2]) < REST:
            return np.zeros(3)
        return t / max(1.0, float((np.abs(t) / SPEED).max()))

    def tick(self, now, pose, scan=np.inf):
        """Every ``PERIOD`` s -> the twist to send and why the whole run must stop, or None. ``scan``: [m] the nearest scanner point
        in front of the footprint's left edge."""
        stop = np.zeros(3)
        if self.locked is not None:
            return stop, None
        if pose is None or self.face is None:
            return stop, 'no odometry or no measurement: the distance to the cabinet is unknown'
        gap, way = self.gap(pose), self.driven(pose)
        if gap <= self.hard_gap:
            return stop, f'{gap:.2f} m from the cabinet (at least {self.hard_gap:.2f})'
        if way > self.max_drive:
            return stop, f'drove {way:.2f} m (at most {self.max_drive:.2f})'
        if gap - self.stop_gap <= base_cap.LOCK:
            self.lock(f'{gap:.2f} m from the cabinet')
        elif scan <= self.scan_stop:
            self.lock(f'a scanner sees something {scan:.2f} m in front of the left side')
        t = self.cap(self.wanted(now), gap - self.stop_gap)
        self.sent += PERIOD * float(np.hypot(t[0], t[1]))
        if self.sent > NOT_FOLLOWING and way < 0.02:
            return stop, f'the base does not follow: {self.sent:.2f} m commanded, {way:.2f} m driven'
        return (stop if self.locked is not None else t), None
