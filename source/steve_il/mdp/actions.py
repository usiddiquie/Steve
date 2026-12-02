"""Action terms for the holonomic Steve robot.

Action vector layout used by the environments (all terms in this order, dim 10; ``envs/steve_env_cfg.py``):

    [ base: vx vy wz | arm: 6 joint positions | gripper: finger angle ]

* base     body-frame velocity, normalised to [-1, 1] and scaled to physical units by ``scale``;
           the applied velocity ramps towards the command with a limited acceleration, or goes through
           the swerve response model (``robots/base_response.py``) when ``response`` is set.
* arm      absolute joint position targets [rad] in ``ARM_JOINTS`` order (Isaac Lab's ``JointPositionAction``).
* gripper  commanded finger angle [rad], 0 (open) ... 0.8 (closed), see ``MimicGripperPositionAction``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from steve_il.robots.base_response import BaseResponseCfg, SwerveBaseResponse

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


# ----------------------------------------------------------------------------------------------
# Holonomic base
# ----------------------------------------------------------------------------------------------
class HolonomicBaseVelocityAction(ActionTerm):
    """Body-frame planar velocity command -> velocity targets of the virtual x / y / yaw joints.

    The prismatic joints move along the anchor (environment) axes, so the twist the base should make is rotated by
    the current yaw every physics step. ``yaw`` is read from the yaw joint, which is exactly the base heading.

    What twist the base makes for a command depends on ``cfg.response``:

    * ``None`` (default, the original behaviour): the command, ramped towards with ``max_lin_acc`` / ``max_ang_acc``
      per body axis. Without a ramp the virtual drive reaches full speed within one control step (~25 m/s^2).
    * a ``BaseResponseCfg``: the swerve response model of ``robots/base_response.py`` (delay, ramps, module steering,
      wheel deadband / speed limit, gain error, noise), with parameters drawn per env at every reset. The term then
      also keeps the wheel odometry (``odom_twist``, ``odom_pose``) the real robot would report, and the module state
      (``steer_angles``, ``wheel_speeds``). The odometry starts at the true base pose of the first physics step after a
      reset, so a script may still move the robot after ``env.reset()``. ``max_lin_acc`` / ``max_ang_acc`` are unused.
    """

    cfg: HolonomicBaseVelocityActionCfg
    _asset: Articulation

    def __init__(self, cfg: HolonomicBaseVelocityActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        if len(ids) != 3:
            raise ValueError(f"expected 3 joints (x, y, yaw), got {names}")
        self._joint_ids = ids
        self._yaw_id = ids[2]
        self._raw_actions = torch.zeros(self.num_envs, 3, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._scale = torch.tensor(cfg.scale, device=self.device).repeat(self.num_envs, 1)
        self._vel_target = torch.zeros_like(self._raw_actions)
        self._applied = torch.zeros_like(self._raw_actions)  # body-frame twist currently commanded to the drive
        self._max_step = torch.tensor(
            [cfg.max_lin_acc, cfg.max_lin_acc, cfg.max_ang_acc], device=self.device
        ) * env.physics_dt
        self._response: SwerveBaseResponse | None = None
        if cfg.response is not None:
            self._response = SwerveBaseResponse(
                cfg.response, self.num_envs, env.physics_dt, device=self.device, seed=env.cfg.seed
            )
            self._odom_unset = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Commanded body-frame twist [vx (m/s), vy (m/s), wz (rad/s)] after clipping and scaling."""
        return self._processed_actions

    @property
    def response(self) -> SwerveBaseResponse | None:
        """The response model (None without ``cfg.response``)."""
        return self._response

    @property
    def applied_twist(self) -> torch.Tensor:
        """Body-frame twist the base is making now (what the virtual joints are driven with)."""
        return self._applied if self._response is None else self._response.true_twist

    @property
    def odom_twist(self) -> torch.Tensor:
        """Body-frame twist as wheel odometry reports it (without the response model: the applied twist)."""
        return self._applied if self._response is None else self._response.odom_twist

    @property
    def odom_pose(self) -> torch.Tensor | None:
        """Integrated wheel odometry (x, y, yaw) in the env frame, starting at the true pose; None without the model."""
        if self._response is None:
            return None
        # right after a reset (before the first physics step) the odometry has not started yet: report the true pose
        true_pose = self._asset.data.joint_pos[:, self._joint_ids]
        return torch.where(self._odom_unset[:, None], true_pose, self._response.odom_pose)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions[:] = torch.clamp(actions, -1.0, 1.0) * self._scale
        if self._response is not None:
            self._response.sample_noise()

    def apply_actions(self):
        yaw = self._asset.data.joint_pos[:, self._yaw_id]
        if self._response is None:
            # ramp the applied body-frame twist towards the command (acceleration limit)
            delta = self._processed_actions - self._applied
            self._applied += torch.clamp(delta, -self._max_step, self._max_step)
            twist = self._applied
        else:
            if self._odom_unset.any():
                ids = self._odom_unset.nonzero(as_tuple=False).squeeze(-1)
                self._response.set_odom_pose(ids, self._asset.data.joint_pos[ids][:, self._joint_ids])
                self._odom_unset[ids] = False
            twist = self._response.step(self._processed_actions)

        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy, wz = twist.unbind(-1)
        self._vel_target[:, 0] = c * vx - s * vy
        self._vel_target[:, 1] = s * vx + c * vy
        self._vel_target[:, 2] = wz
        self._asset.set_joint_velocity_target(self._vel_target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._applied[env_ids] = 0.0
        if self._response is not None:
            self._response.reset(env_ids)
            self._odom_unset[env_ids] = True


@configclass
class HolonomicBaseVelocityActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = HolonomicBaseVelocityAction

    joint_names: list[str] = MISSING
    """The three virtual joints in the order [x, y, yaw]."""
    scale: tuple[float, float, float] = (0.8, 0.8, 1.0)
    """Physical value of a normalised action of 1.0: [m/s, m/s, rad/s]."""
    max_lin_acc: float = 2.0
    """Linear acceleration limit per body axis [m/s^2] (only without ``response``)."""
    max_ang_acc: float = 3.0
    """Angular acceleration limit [rad/s^2] (only without ``response``)."""
    response: BaseResponseCfg | None = None
    """Swerve response model (``robots/base_response.py``); None = the command, ramped, nothing else."""


# ----------------------------------------------------------------------------------------------
# Gripper: both fingers driven, kept symmetric; the rest of each linkage follows its own finger
# ----------------------------------------------------------------------------------------------
class MimicGripperPositionAction(ActionTerm):
    """Finger angle command -> position targets for all six Robotiq joints.

    The URDF's four-bar linkage is six revolute joints, five of them ``<mimic>`` of ``finger_joint``. They are
    imported as ordinary driven joints (``scripts/convert_urdf.py``), not as PhysX mimic constraints: those are
    springs whose stiffness scales with the (tiny) link inertia, and the importer gives the mimic joints no drive
    force, so under load the linkage gives way: the far finger stops short, the pads fold back to their joint
    limits and a grasped object tilts and slides out. Making every follower chase the *left* finger fails
    differently: when the object blocks one side, the stiff followers on that side fight their own mismatch.

    The two outer knuckles (``driven_joints``) are handled in two modes, like the real gripper, whose one motor
    drives both fingers:

    * squeeze (both fingers together): ``squeeze_gain`` x (command - mean finger angle), so a fixed, large command
      presses the object with a roughly constant force, whatever angle the fingers stop at
    * centring (one finger against the other): stiff, the actuator stiffness K of the outer knuckles. Without it
      the held object has no restoring force sideways and wanders between the fingers (one finger opens as the
      other closes) whenever the arm accelerates. It must be stiff and damped: swinging both fingers to one side
      moves one pad up and the other down, so any play shears the object and can roll it out of the pads.

    Both outer knuckles get the same target, the measured mean angle m plus ``squeeze_gain / K * (command - m)``:
    the drive torque on each is then K * (target - own angle) = squeeze_gain * (command - m) -+ K * (half the
    difference between the fingers). The target is updated every physics step. Every other joint is a follower:
    it is position-driven to ``multiplier * measured angle`` of the outer knuckle of *its own side*
    (``followers``: joint -> (leader, multiplier)). With a high gain on the inner-finger joints each pad stays
    parallel to the palm under contact loads.

    The action is the commanded finger angle [rad], 0 (open) ... 0.8 (closed).
    """

    cfg: MimicGripperPositionActionCfg
    _asset: Articulation

    def __init__(self, cfg: MimicGripperPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        names = [*cfg.driven_joints, *cfg.followers]
        ids, found = self._asset.find_joints(names, preserve_order=True)
        if list(found) != names:
            raise ValueError(f"expected joints {names}, found {found}")
        self._joint_ids = ids
        weak = [j for j, f in zip(names, self._asset.data.joint_effort_limits[0, ids].tolist()) if f <= 0.0]
        if weak:  # a USD converted with PhysX mimic joints: their drives get no force, the targets do nothing
            raise ValueError(f"gripper joints {weak} have no drive force; reconvert the robot (scripts/convert_urdf.py)")
        n_driven = len(cfg.driven_joints)
        self._n_driven = n_driven
        stiffness = self._asset.data.joint_stiffness[:, ids[:n_driven]]
        if not torch.all(stiffness > cfg.squeeze_gain):
            raise ValueError(f"outer knuckle stiffness {stiffness[0].tolist()} must exceed squeeze_gain {cfg.squeeze_gain}")
        self._squeeze_ratio = cfg.squeeze_gain / stiffness  # [num_envs, n_driven]
        leader_index = [cfg.driven_joints.index(leader) for leader, _ in cfg.followers.values()]
        self._leader_ids = [ids[i] for i in leader_index]
        self._multipliers = torch.tensor([m for _, m in cfg.followers.values()], device=self.device)
        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 1, device=self.device)  # commanded angle
        self._targets = torch.zeros(self.num_envs, len(ids), device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions[:] = torch.clamp(actions, self.cfg.min_angle, self.cfg.max_angle)

    def apply_actions(self):
        driven = self._asset.data.joint_pos[:, self._joint_ids[: self._n_driven]]
        mean = driven.mean(dim=1, keepdim=True)
        self._targets[:, : self._n_driven] = mean + self._squeeze_ratio * (self._processed_actions - mean)
        leader_angle = self._asset.data.joint_pos[:, self._leader_ids]
        self._targets[:, self._n_driven :] = leader_angle * self._multipliers
        self._asset.set_joint_position_target(self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0


@configclass
class MimicGripperPositionActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = MimicGripperPositionAction

    driven_joints: list[str] = MISSING
    """The two outer knuckles: squeezed together towards the commanded angle, kept symmetric."""
    squeeze_gain: float = 4.0
    """[Nm/rad] torque on each outer knuckle per radian of (command - mean finger angle); must be below the
    knuckles' actuator stiffness, which sets how stiffly the fingers are kept symmetric."""
    followers: dict[str, tuple[str, float]] = MISSING
    """Follower joint -> (driven joint it follows, multiplier)."""
    min_angle: float = 0.0
    max_angle: float = 0.8
