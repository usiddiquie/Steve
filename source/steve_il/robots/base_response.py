"""How the MPO-700 base responds to a body-twist command: a swerve-drive "response model" (torch, batched over envs).

The simulator moves the base with three virtual joints (x, y, yaw) that follow whatever twist they are given almost
perfectly. The real MPO-700 does not: it is a swerve drive (4 modules, each with a steering motor and a drive motor)
behind Neobotix's own kinematics, so a ``cmd_vel`` is followed late, with limited acceleration, and only once the
modules point the right way. This module sits between the command and the virtual joints and turns the command into
the twist the base actually makes. It needs no Isaac Sim (``HolonomicBaseVelocityAction`` uses it inside the env).

One physics step, per env (``SwerveBaseResponse.step``)::

    cmd twist (body frame, already clipped to the action scale)
      -> pure delay                      delay [s], quantised to physics steps
      -> acceleration ramp per body axis lin_acc / ang_acc
      -> desired velocity of each module v_i = (vx - wz * y_i, vy + wz * x_i), all four scaled down together if one
         would exceed wheel_max_speed (keeps the direction of motion)
      -> steering: each module turns towards the direction of v_i (or the opposite one, driving backwards, whichever is
         closer) at most steer_rate; a module whose desired speed is ~0 keeps its angle
      -> drive: each wheel runs at the component of v_i along the direction the module points *now* (so a module that
         is 60 deg off pushes at cos 60 = half speed, in its own direction); not at all while it is still more than
         steer_error_stop off, or if the wheel speed is under wheel_deadband
      -> the four module velocities -> the rigid-body twist that fits them best (least squares)  = "odometry" twist
      -> x (1 + gain error) per axis, + velocity noise (only while a wheel turns)                  = true twist
    true twist -> virtual joints (rotated into the world by the action term)

``odometry`` is what the real robot would report from its wheel encoders: it sees the steering and the ramps but not
the gain error (slip / calibration) or the noise, so integrating it drifts away from the true pose, as on the robot.

Every parameter is a range ``(low, high)``; each env draws its own value at every reset (domain randomisation).
``low == high`` fixes it. **None of the defaults is measured on the real robot.** They are guesses, chosen wide enough
to contain the real value; narrow them once the robot's step responses are recorded (motion capture). Sources:

=====================  ==================  ==========================================================================
parameter              default range       why
=====================  ==================  ==========================================================================
delay                  40 - 150 ms         policy on an external PC -> network -> ROS 2 -> CAN; a guess
lin_acc / ang_acc      1.0-2.0 / 1.5-3.0   upper ends = what the sim did so far (``base_limits.SIM_MAX_ACC``)
steer_rate             2.0 - 5.0 rad/s     the URDF's caster velocity limit is 3.5 rad/s
steer_error_stop       0.3 - pi/2 rad      unknown whether Neobotix waits for the modules to align (0.3) or drives
                                           while steering (pi/2 = never waits); randomised to cover both
wheel_max_speed        1.0 m/s             placeholder
wheel_deadband         0 - 0.01 m/s        small commands may not move a 280 kg base at all
gain_error             +-5 % per axis      wheel radius / slip
vel_noise              0.01 m/s, rad/s     white, per control step, true twist only
module_positions       (+-0.24, +-0.18) m  steering axes, from the URDF caster joints
=====================  ==================  ==========================================================================

Simplifications: the wheel sits 5 cm behind its steering axis in the URDF (a castor offset); here the contact point is
on the axis, so steering in place moves nothing. No steering acceleration limit, no wheel slip on its own, no dynamics
(the base's mass does not matter beyond what the ramps say).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import torch

from steve_il.robots import base_limits as lim

Range = tuple[float, float]


@dataclass
class BaseResponseCfg:
    delay: Range = (0.04, 0.15)  # [s]
    lin_acc: Range = (1.0, lim.SIM_MAX_ACC[0])  # [m/s^2], per body axis
    ang_acc: Range = (1.5, lim.SIM_MAX_ACC[2])  # [rad/s^2]
    steer_rate: Range = (2.0, 5.0)  # [rad/s]
    steer_error_stop: Range = (0.3, math.pi / 2)  # [rad]
    wheel_max_speed: Range = (1.0, 1.0)  # [m/s]
    wheel_deadband: Range = (0.0, 0.01)  # [m/s]
    gain_error: float = 0.05  # each axis' true twist is scaled by 1 + U(-gain_error, gain_error) for the episode
    vel_noise: tuple[float, float, float] = (0.01, 0.01, 0.01)  # [m/s, m/s, rad/s] std, white per control step
    random_initial_steer: bool = True  # modules start at random angles (else all pointing forward)
    allow_reverse: bool = True  # a module may drive backwards instead of turning more than 90 deg
    steer_min_speed: float = 1e-3  # [m/s] below this desired module speed the module keeps its angle
    # steering axes in base_link [m], order front_left, front_right, back_left, back_right (= steve_names.CASTER_JOINTS)
    module_positions: tuple[tuple[float, float], ...] = field(
        default_factory=lambda: ((0.24, 0.18), (0.24, -0.18), (-0.24, 0.18), (-0.24, -0.18))
    )

    @classmethod
    def nominal(cls, **overrides) -> "BaseResponseCfg":
        """One fixed, plausible base: every effect on, no randomisation, no gain error or noise."""
        fixed = dict(
            delay=(0.08, 0.08),
            lin_acc=(lim.SIM_MAX_ACC[0],) * 2,
            ang_acc=(lim.SIM_MAX_ACC[2],) * 2,
            steer_rate=(3.5, 3.5),
            steer_error_stop=(math.pi / 2, math.pi / 2),
            wheel_deadband=(0.005, 0.005),
            gain_error=0.0,
            vel_noise=(0.0, 0.0, 0.0),
            random_initial_steer=False,
        )
        return cls(**{**fixed, **overrides})

    @classmethod
    def ideal(cls, **overrides) -> "BaseResponseCfg":
        """The old behaviour (ramps only): no delay, instant steering, no deadband / speed limit / gain error / noise."""
        return cls.nominal(
            delay=(0.0, 0.0), steer_rate=(1e9, 1e9), wheel_deadband=(0.0, 0.0), wheel_max_speed=(1e9, 1e9)
        ).replace(**overrides)

    def replace(self, **changes) -> "BaseResponseCfg":
        return replace(self, **changes)


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class SwerveBaseResponse:
    """Batched state of ``num_envs`` bases. Call ``reset`` (all or some envs), then once per physics step
    ``step(cmd, dt)``; ``sample_noise`` once per control step. All twists are body frame ``(vx, vy, wz)``."""

    PARAMS = ("delay", "lin_acc", "ang_acc", "steer_rate", "steer_error_stop", "wheel_max_speed", "wheel_deadband")

    def __init__(self, cfg: BaseResponseCfg, num_envs: int, physics_dt: float, device="cpu", seed: int | None = None):
        self.cfg, self.num_envs, self.physics_dt, self.device = cfg, num_envs, physics_dt, torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed if seed is not None else torch.seed() % 2**63)
        N, dev = num_envs, self.device

        r = torch.tensor(cfg.module_positions, dtype=torch.float32, device=dev)  # [M, 2]
        self.module_xy = r
        self.num_modules = M = r.shape[0]
        # rigid body: module i moves with (vx - wz * y_i, vy + wz * x_i) -> A [2M, 3]; odometry = pinv(A) @ module vels
        A = torch.zeros(2 * M, 3, device=dev)
        A[0::2, 0], A[0::2, 2] = 1.0, -r[:, 1]
        A[1::2, 1], A[1::2, 2] = 1.0, r[:, 0]
        self._A, self._A_pinv = A, torch.linalg.pinv(A)

        self.max_delay_steps = round(max(cfg.delay) / physics_dt)
        self._buf = torch.zeros(N, self.max_delay_steps + 1, 3, device=dev)  # ring buffer of commands
        self._head = 0
        self.params = {k: torch.zeros(N, device=dev) for k in self.PARAMS}
        self.delay_steps = torch.zeros(N, dtype=torch.long, device=dev)
        self.gain = torch.ones(N, 3, device=dev)
        self.vel_noise_std = torch.tensor(cfg.vel_noise, dtype=torch.float32, device=dev)
        self.noise = torch.zeros(N, 3, device=dev)

        self.ramped = torch.zeros(N, 3, device=dev)  # delayed command after the acceleration ramp
        self.steer = torch.zeros(N, M, device=dev)  # module angles in base_link [rad]
        self.wheel_speed = torch.zeros(N, M, device=dev)  # signed contact speed of each wheel [m/s]
        self.odom_twist = torch.zeros(N, 3, device=dev)
        self.true_twist = torch.zeros(N, 3, device=dev)
        self.odom_pose = torch.zeros(N, 3, device=dev)  # integrated odometry (x, y, yaw), frame set by set_odom_pose
        self.reset()

    # -- episode ---------------------------------------------------------------------------------
    def _ids(self, env_ids) -> torch.Tensor:
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(env_ids, dtype=torch.long, device=self.device)

    def _uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """New episode for ``env_ids`` (all if None): draw new parameters, zero the motion, odometry at (0, 0, 0)."""
        ids = self._ids(env_ids)
        n = len(ids)
        if n == 0:
            return
        for k in self.PARAMS:
            lo, hi = getattr(self.cfg, k)
            self.params[k][ids] = self._uniform(n, lo, hi)
        self.delay_steps[ids] = torch.round(self.params["delay"][ids] / self.physics_dt).long().clamp(0, self.max_delay_steps)
        g = self.cfg.gain_error
        self.gain[ids] = 1.0 + (2 * torch.rand(n, 3, generator=self.gen, device=self.device) - 1) * g
        self._buf[ids] = 0.0
        self.noise[ids] = 0.0
        self.ramped[ids] = 0.0
        self.wheel_speed[ids] = 0.0
        self.odom_twist[ids] = 0.0
        self.true_twist[ids] = 0.0
        self.odom_pose[ids] = 0.0
        if self.cfg.random_initial_steer:
            self.steer[ids] = (2 * torch.rand(n, self.num_modules, generator=self.gen, device=self.device) - 1) * math.pi
        else:
            self.steer[ids] = 0.0

    def reseed(self, seed: int) -> None:
        """Restart the random stream at ``seed`` and draw new parameters for every env, so that a scenario's base can be
        reproduced on its own (e.g. one episode of a long scripted run). Odometry and motion are zeroed as by ``reset``."""
        self.gen.manual_seed(seed)
        self.reset()

    def describe(self, env_id: int = 0) -> str:
        """The parameters env ``env_id`` drew, one line."""
        p = {k: float(v[env_id]) for k, v in self.params.items()}
        g = self.gain[env_id].tolist()
        return (f"delay {p['delay'] * 1000:.0f} ms, acc {p['lin_acc']:.1f} m/s^2 {p['ang_acc']:.1f} rad/s^2, "
                f"steer {p['steer_rate']:.1f} rad/s waits >{math.degrees(p['steer_error_stop']):.0f} deg, "
                f"deadband {p['wheel_deadband'] * 1000:.1f} mm/s, gain {g[0]:.3f} {g[1]:.3f} {g[2]:.3f}")

    def set_odom_pose(self, env_ids, pose: torch.Tensor) -> None:
        """Start the odometry of ``env_ids`` at ``pose`` [n, 3] (e.g. the true pose at the start of an episode)."""
        self.odom_pose[self._ids(env_ids)] = pose

    def sample_noise(self) -> None:
        """New velocity noise for every env; called once per control step."""
        self.noise = torch.randn(self.num_envs, 3, generator=self.gen, device=self.device) * self.vel_noise_std

    # -- one physics step --------------------------------------------------------------------------
    def step(self, cmd: torch.Tensor, dt: float | None = None) -> torch.Tensor:
        """Advance by ``dt`` (default: the physics step) with the body twist command ``cmd`` [N, 3]; returns the true
        body twist [N, 3] the base makes during this step. Also updates ``odom_twist`` / ``odom_pose`` / module state."""
        dt = self.physics_dt if dt is None else dt
        p = self.params
        N, L = self.num_envs, self.max_delay_steps + 1

        # delay
        self._buf[:, self._head] = cmd
        read = (self._head - self.delay_steps) % L
        delayed = self._buf[torch.arange(N, device=self.device), read]
        self._head = (self._head + 1) % L

        # acceleration ramp, per body axis
        max_dv = torch.stack([p["lin_acc"], p["lin_acc"], p["ang_acc"]], dim=-1) * dt
        self.ramped += torch.clamp(delayed - self.ramped, -max_dv, max_dv)

        # desired module velocities [N, M, 2], scaled together to the wheel speed limit
        vx, vy, wz = self.ramped[:, 0:1], self.ramped[:, 1:2], self.ramped[:, 2:3]
        x, y = self.module_xy[:, 0], self.module_xy[:, 1]
        v = torch.stack([vx - wz * y, vy + wz * x], dim=-1)
        speed = v.norm(dim=-1)
        k = torch.clamp(p["wheel_max_speed"] / speed.max(dim=-1).values.clamp(min=1e-9), max=1.0)
        v = v * k[:, None, None]
        speed = speed * k[:, None]

        # steering: towards the direction of v (or its opposite), rate-limited; slow modules hold their angle
        err = wrap_angle(torch.atan2(v[..., 1], v[..., 0]) - self.steer)
        if self.cfg.allow_reverse:
            flipped = wrap_angle(err + math.pi)
            err = torch.where(flipped.abs() < err.abs(), flipped, err)
        err = torch.where(speed > self.cfg.steer_min_speed, err, torch.zeros_like(err))
        max_step = (p["steer_rate"] * dt)[:, None]
        turn = torch.clamp(err, -max_step, max_step)
        self.steer = wrap_angle(self.steer + turn)
        remaining = (err - turn).abs()

        # drive: component of v along the module's current direction; nothing while misaligned or under the deadband
        u = torch.stack([torch.cos(self.steer), torch.sin(self.steer)], dim=-1)  # [N, M, 2]
        w = (v * u).sum(dim=-1)
        w = torch.where(remaining <= p["steer_error_stop"][:, None], w, torch.zeros_like(w))
        w = torch.where(w.abs() >= p["wheel_deadband"][:, None], w, torch.zeros_like(w))
        self.wheel_speed = w

        # module velocities -> best-fitting rigid twist (= what wheel odometry reports)
        module_vel = (w[..., None] * u).reshape(N, -1)  # [N, 2M] as (x0, y0, x1, y1, ...)
        self.odom_twist = module_vel @ self._A_pinv.T
        moving = (w != 0).any(dim=-1, keepdim=True)
        self.true_twist = self.odom_twist * self.gain + torch.where(moving, self.noise, torch.zeros_like(self.noise))

        # integrate the odometry (midpoint heading)
        yaw = self.odom_pose[:, 2] + 0.5 * self.odom_twist[:, 2] * dt
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy, ow = self.odom_twist.unbind(-1)
        self.odom_pose[:, 0] += dt * (c * ox - s * oy)
        self.odom_pose[:, 1] += dt * (s * ox + c * oy)
        self.odom_pose[:, 2] = wrap_angle(self.odom_pose[:, 2] + dt * ow)
        return self.true_twist
