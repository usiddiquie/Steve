"""The approach base's speed cap near the table (numpy only: also runs on the robot, next to approach_bridge.py).

Instead of locking the base at a predicted gap (one fixed look-ahead: too early when the base obeys at once, right
only when it coasts), its linear speed is capped by what is left to the stop gap: at most the speed from which it can
still stop in time, even if its commands take ``DELAY`` s to apply and it then brakes at ``DECEL``:

    v * DELAY + v**2 / (2 * DECEL) <= left

The policy's own speed is kept when lower; the direction is kept (vx and vy scaled together, the yaw rate untouched).
The base stops for good once ``left`` is at most ``LOCK``.

2026-12-19: with the lock and a 0.8 s look-ahead the real base stopped 0.31-0.33 m from the table when it obeyed at
once (runs 6, 7) and 0.16-0.22 m when it went on ~0.5 s after the zero twist (runs 4, 5).
"""
import numpy as np

DELAY = 0.5  # [s] the real base sometimes went on this long after a zero twist (2026-12-19, runs 4 and 5)
DECEL = 0.5  # [m/s^2] braking assumed (the real base: ~1 m/s^2 from 0.16 m/s, run 7)
LOCK = 0.01  # [m] this close to the stop gap the base stops for good


def max_speed(left, delay=DELAY, decel=DECEL):
    """[m/s] the fastest linear speed from which the base still stops within ``left`` [m]."""
    if left <= 0:
        return 0.0
    k = 1.0 / (2.0 * decel)  # k v^2 + delay v - left = 0
    return float((-delay + np.sqrt(delay * delay + 4.0 * k * left)) / (2.0 * k))


class BaseCap:
    """The cap for one base, called every ``dt`` s with the twist to send. If the base gets its commands ``delay`` s
    late, those sent in the last ``delay`` s are still to come: their distance is taken off what is left first."""

    def __init__(self, dt, delay=DELAY, decel=DECEL):
        self.dt, self.delay, self.decel = dt, delay, decel
        self.sent = []  # linear speeds [m/s] sent in the last delay s

    def __call__(self, twist, left):
        """``twist`` [vx, vy, wz] (m/s, rad/s) with its linear part scaled down so the base still stops within
        ``left`` [m]; the direction kept."""
        twist = np.asarray(twist, dtype=float).copy()
        v = float(np.hypot(twist[0], twist[1]))
        vmax = max_speed(left - sum(self.sent) * self.dt, self.delay, self.decel)
        if v > vmax:
            twist[:2] *= vmax / v
        self.sent.append(min(v, vmax))
        del self.sent[:max(0, len(self.sent) - round(self.delay / self.dt))]
        return twist
