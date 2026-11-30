"""Task logic around the whole-body MPC: plain numpy, no cuRobo, no Isaac.

Everything here is a function of the *measured* state (plus a few latched choices), recomputed every control
step, so the same observation maps to the same kind of action:

* ``choose_grasp``: which of the top-down grasps to use, picked once at the start and latched
* ``Funnel``: the gripper goal is above the grasp while the gripper is off to the side and comes down as the
  gripper gets over the cube, so the approach is from above without a separate "descend" phase
* ``WeightSchedule``: cost weights as smooth functions of the distance to the grasp
* ``PickTask``: the few discrete events (close the gripper, then lift) and the contact-collision switch
* ``StallDetector``: notices when the optimiser has stopped making progress far from the goal
* ``body_twist``: the base part of the planned velocity as a body-frame twist (vx, vy, wz)

Poses are ``[x, y, z, qw, qx, qy, qz]`` in the world frame, base poses ``(x, y, yaw)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from steve_il.planning import geometry as geo
from steve_il.planning import grasps


def back_extrapolate(q: np.ndarray, v: np.ndarray, a: np.ndarray, dt: float):
    """State ``dt`` earlier, at constant acceleration: the state cuRobo's MPC has to be given.

    cuRobo's B-spline MPC treats the first knot interval of its plan as fixed by the start state (it continues
    the start position, velocity and acceleration with zero jerk) and the part it optimises starts one knot later.
    Giving it the measured state moved one knot back makes the plan pass through the measured state exactly one
    knot in, so that point is "now" and the knot after it is the next solve period.
    """
    return q - v * dt + 0.5 * a * dt * dt, v - a * dt, a


def body_twist(v_world: np.ndarray, yaw: float) -> np.ndarray:
    """Body-frame twist (vx, vy, wz) of a base heading ``yaw`` whose planned joint velocities are ``v_world``
    (the virtual x / y joints move along the *world* axes, the yaw joint is the yaw rate)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1], v_world[2]])


def heading_error(base_xy_yaw, target_xy) -> float:
    """Angle [rad] between where the base faces and the direction from the base to ``target_xy``."""
    bearing = np.arctan2(target_xy[1] - base_xy_yaw[1], target_xy[0] - base_xy_yaw[0])
    return abs(geo.wrap_angle(bearing - base_xy_yaw[2]))


def choose_grasp(candidates: np.ndarray, base_xy_yaw) -> int:
    """Index of the top-down grasp to latch: the one whose finger-closing line points most nearly from the base
    towards the cube. In the ready pose the closing axis (tool x) is the base's forward axis, so this is the grasp
    a base standing in front of the cube and facing it reaches with the least wrist rotation."""
    bearing = np.arctan2(candidates[0, 1] - base_xy_yaw[1], candidates[0, 0] - base_xy_yaw[0])
    err = [abs(geo.wrap_angle(grasps.closing_yaw_of(c[3:]) - bearing)) for c in candidates]
    return int(np.argmin(err))


def yaw_error(tcp_quat: np.ndarray, goal_quat: np.ndarray) -> float:
    """Heading difference [rad] of the finger-closing lines of two top-down TCP orientations."""
    return abs(geo.wrap_angle(grasps.closing_yaw_of(tcp_quat) - grasps.closing_yaw_of(goal_quat)))


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Funnel:
    """Shape of the approach from above: the goal height over the grasp as a function of how far off the gripper is.

    ``off = max(lateral, yaw_scale * yaw_error)``; the goal is ``height`` above the grasp for ``off >= outer`` and on
    the grasp for ``off <= inner``, smooth in between. The yaw term keeps the fingers up until they are turned
    to the cube.
    """

    height: float = 0.12  # [m]
    inner: float = 0.008  # [m]
    outer: float = 0.04  # [m]
    yaw_scale: float = 0.1  # [m/rad]: 10 degrees count like 1.7 cm

    def offset(self, tcp_pose: np.ndarray, grasp_pose: np.ndarray) -> float:
        lateral = float(np.hypot(*(tcp_pose[:2] - grasp_pose[:2])))
        return max(lateral, self.yaw_scale * yaw_error(tcp_pose[3:], grasp_pose[3:]))

    def goal(self, tcp_pose: np.ndarray, grasp_pose: np.ndarray) -> np.ndarray:
        up = smoothstep((self.offset(tcp_pose, grasp_pose) - self.inner) / (self.outer - self.inner))
        g = np.array(grasp_pose, dtype=float)
        g[2] += self.height * up
        return g


@dataclass(frozen=True)
class WeightSchedule:
    """Cost weights of the MPC as smooth functions of how far the gripper is off the grasp, ``d`` (no mode switches).
    ``d`` is the funnel offset (sideways distance, or heading error), so hovering right above the cube counts as near.

    Far from the grasp the comfort term shapes the approach (where the base stands, which way it faces); near it
    the comfort term fades out (it would hold the gripper off the goal wherever the table keeps the base from
    standing where the comfort pose wants it), the pose term gets stronger and counts along the whole plan, not just
    at its end (``non_terminal``: otherwise every re-solve postpones the last centimetres to the end of the horizon
    again), and moving the base gets expensive (``base_hold``: a joint-target term on the base joints towards the
    measured base pose), so the last centimetres are done with the arm.
    """

    d_near: float = 0.03  # [m] comfort / pose weights are at their "near" values below this distance
    d_far: float = 0.25  # [m] ... and at their "far" values above it
    hold_near: float = 0.03  # [m] the base hold ramps in over a shorter range, so the base keeps moving until the
    hold_far: float = 0.08  # [m] gripper is nearly there
    comfort_far: float = 0.3
    comfort_near: float = 0.0
    base_hold_far: float = 0.0
    base_hold_near: float = 1000.0
    position_far: float = 5000.0
    position_near: float = 50000.0
    orientation_far: float = 200.0
    orientation_near: float = 2000.0
    non_terminal_far: float = 0.02
    non_terminal_near: float = 0.3

    def __call__(self, d: float) -> dict[str, float]:
        f = smoothstep((d - self.d_near) / (self.d_far - self.d_near))  # 0 near, 1 far
        h = smoothstep((d - self.hold_near) / (self.hold_far - self.hold_near))

        def mix(near, far):
            return near + f * (far - near)

        return dict(
            comfort=mix(self.comfort_near, self.comfort_far),
            base_hold=self.base_hold_near + h * (self.base_hold_far - self.base_hold_near),
            position=mix(self.position_near, self.position_far),
            orientation=mix(self.orientation_near, self.orientation_far),
            non_terminal=mix(self.non_terminal_near, self.non_terminal_far),
        )


APPROACH, CLOSING, LIFT, DONE = "approach", "closing", "lift", "done"


@dataclass
class PickTask:
    """Discrete events of one pick: approach (funnel) -> close the gripper -> lift. Fed the measured TCP pose and
    speed every control step; returns the goal for the MPC.

    * the gripper closes when the TCP is within ``close_tol`` of the grasp and slower than ``still_speed``
    * contact collision (the cube as an obstacle, and the fingers' collision spheres) is switched off while the
      gripper is right above the cube (it has to go around the cube otherwise, and at the grasp the fingertips are
      within the table's margin) and back on, with hysteresis, if the gripper moves away again before closing
    """

    grasp: np.ndarray
    funnel: Funnel = field(default_factory=Funnel)
    close_tol: float = 0.006  # [m]
    close_yaw_tol: float = np.radians(5.0)
    still_speed: float = 0.02  # [m/s]
    close_time: float = 0.6  # [s] the gripper's closing time
    lift_height: float = 0.20  # [m]
    lift_tol: float = 0.02  # [m]
    contact_off: float = 0.02  # [m] funnel offset below which contact collision is off
    contact_on: float = 0.035  # [m] ... and above which it is on again
    phase: str = APPROACH
    contact_collision: bool = True
    _closing_left: float = 0.0

    @property
    def lift_pose(self) -> np.ndarray:
        g = np.array(self.grasp, dtype=float)
        g[2] += self.lift_height
        return g

    def step(self, tcp_pose: np.ndarray, tcp_speed: float, dt: float) -> np.ndarray:
        """Advance the events with the measured state; return the MPC goal pose for this step."""
        if self.phase == APPROACH:
            off = self.funnel.offset(tcp_pose, self.grasp)
            if self.contact_collision and off < self.contact_off:
                self.contact_collision = False
            elif not self.contact_collision and off > self.contact_on:
                self.contact_collision = True
            err = float(np.linalg.norm(tcp_pose[:3] - self.grasp[:3]))
            if err < self.close_tol and yaw_error(tcp_pose[3:], self.grasp[3:]) < self.close_yaw_tol and tcp_speed < self.still_speed:
                self.phase, self._closing_left = CLOSING, self.close_time
            else:
                return self.funnel.goal(tcp_pose, self.grasp)
        if self.phase == CLOSING:
            self._closing_left -= dt
            if self._closing_left > 0:
                return np.array(self.grasp, dtype=float)
            self.phase = LIFT
        if self.phase == LIFT and np.linalg.norm(tcp_pose[:3] - self.lift_pose[:3]) < self.lift_tol:
            self.phase = DONE
        return self.lift_pose

    @property
    def gripper_closed(self) -> bool:
        return self.phase in (CLOSING, LIFT, DONE)


@dataclass
class StallDetector:
    """Says when the MPC has stopped making progress while still away from the goal: the TCP is more than ``tol`` from
    the goal, the plan does not end closer than ``min_gain`` to it than the TCP is now, and the TCP hardly moves, for
    ``solves`` solves in a row. Seen in about 1 % of offline episodes: cuRobo's warm-started optimiser gets stuck
    (and slower) for the rest of the episode; resetting its warm start gets it going again."""

    tol: float = 0.02  # [m]
    min_gain: float = 0.005  # [m]
    still_speed: float = 0.03  # [m/s]
    solves: int = 10
    _count: int = 0

    def update(self, dist_now: float, dist_plan_end: float, tcp_speed: float) -> bool:
        """Feed one solve; True when the warm start should be reset (the count starts over)."""
        stuck = dist_now > self.tol and dist_now - dist_plan_end < self.min_gain and tcp_speed < self.still_speed
        self._count = self._count + 1 if stuck else 0
        if self._count >= self.solves:
            self._count = 0
            return True
        return False
