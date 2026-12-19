"""One action chunk's arm targets -> one smooth rest-to-rest arm motion (numpy only: runs on the robot and in the
simulated evaluation, ``scripts/eval_policy.py --smooth``; on the robot it is copied next to
``real/approach_bridge.py``).

The policy's chunk is ``n`` arm targets 0.1 s apart. Played as they are, the real arm lurches: each chunk starts from
rest (the arm stops at the end of the last one) at the speed the policy learned in simulation, where the arm is still
moving at a chunk's start, and the controller follows every target's noise (2026-12-19: 0 -> 0.7 rad/s in 0.1 s
every 0.9 s). Here instead (as the UR3e pipeline's MoveIt goals did, but keeping the chunk's path):

* the path: per joint a cubic in ``s`` (0..1) from where the arm is (``q0``) to the chunk's last target, its two free
  coefficients a least-squares fit to the targets in between (target ``k`` at ``s = k / n``): the path's shape, not
  its noise;
* the timing: ``s`` follows the minimum-jerk profile 10 u^3 - 15 u^4 + 6 u^5 (``u = t / D``): no speed and no
  acceleration at either end;
* the duration ``D``: the chunk's own (``n`` dt) or longer, so that no joint goes faster than ``v_max`` or
  accelerates more than ``a_max``; rounded up to a whole number of ``dt``.

The chunk's base twists and gripper flags stretch with it (``stretch``): a twist step lasts ``D / n`` and is scaled
by ``n dt / D``, so the base covers the same ground.
"""
from __future__ import annotations

import numpy as np

V_MAX = 0.5  # [rad/s] per joint (the demos' arm: 0.3-0.7 rad/s at most per joint)
A_MAX = 1.5  # [rad/s^2] per joint
GRID = 200  # samples of the path for the speed and acceleration limits


def min_jerk(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """s, ds/du, d2s/du2 of the minimum-jerk profile."""
    u = np.clip(u, 0.0, 1.0)
    return (10 * u**3 - 15 * u**4 + 6 * u**5, 30 * u**2 - 60 * u**3 + 30 * u**4, 60 * u - 180 * u**2 + 120 * u**3)


class SmoothChunk:
    """The smooth motion through ``targets`` [n, J] from ``q0`` [J]; ``duration`` [s]."""

    def __init__(self, q0, targets, dt: float = 0.1, v_max: float = V_MAX, a_max: float = A_MAX):
        q0, T = np.asarray(q0, dtype=float), np.asarray(targets, dtype=float)
        n = len(T)
        self.q0, self.q1, self.n, self.dt = q0, T[-1].copy(), n, dt
        # q(s) = q0 + (q1 - q0) s + s (1 - s) (b0 + b1 s): through both ends; b by least squares on the targets between
        s = np.arange(1, n) / n
        if n >= 3:
            B = np.stack([s * (1 - s), s * s * (1 - s)], 1)  # [n-1, 2]
            resid = T[:-1] - (q0 + np.outer(s, self.q1 - q0))
            self.b = np.linalg.lstsq(B, resid, rcond=None)[0]  # [2, J]
        else:
            self.b = np.zeros((2, len(q0)))
        u = np.linspace(0, 1, GRID)
        _, dp, ddp = self.path(min_jerk(u)[0])
        s_, ds, dds = min_jerk(u)
        v = np.abs(dp * ds[:, None])  # dq/du
        a = np.abs(ddp * (ds**2)[:, None] + dp * dds[:, None])  # d2q/du2
        D = max(n * dt, float(v.max()) / v_max, float(np.sqrt(a.max() / a_max)))
        self.duration = float(np.ceil(D / dt - 1e-6) * dt)
        self.fit_err = float(np.abs(self.path(np.arange(1, n + 1) / n)[0] - T).max())  # [rad] path vs targets

    def path(self, s: np.ndarray):
        """q(s), dq/ds, d2q/ds2 for s [m] -> [m, J] each."""
        s = np.asarray(s, dtype=float)[:, None]
        b0, b1 = self.b
        d = self.q1 - self.q0
        q = self.q0 + d * s + s * (1 - s) * (b0 + b1 * s)
        dq = d + (1 - 2 * s) * b0 + (2 * s - 3 * s * s) * b1
        ddq = -2 * b0 + (2 - 6 * s) * b1 + 0 * s
        return q, dq, ddq

    def at(self, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, velocity, acceleration [m, J] at times t [s] from the start."""
        D = self.duration
        s, ds, dds = min_jerk(np.asarray(t, dtype=float) / D)  # clipped: at rest before 0 and after D
        q, dq, ddq = self.path(s)
        return q, dq * ds[:, None] / D, (ddq * (ds**2)[:, None] + dq * dds[:, None]) / D**2

    @property
    def stretch(self) -> float:
        """The duration over the chunk's own (>= 1)."""
        return self.duration / (self.n * self.dt)
