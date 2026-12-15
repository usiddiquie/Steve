"""Observation functions for the holonomic Steve robot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from steve_il.robots import steve_names as n

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def tcp_pose_in_base(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    tool_body: str = n.EE_LINK,
    tcp_offset: tuple[float, float, float] = n.TCP_OFFSET,
    base_body: str = n.BASE_LINK,
) -> torch.Tensor:
    """Tool-centre-point pose in the base_link frame: [x, y, z, qw, qx, qy, qz]."""
    robot = env.scene[asset_cfg.name]
    tool_id = robot.find_bodies(tool_body)[0][0]
    base_id = robot.find_bodies(base_body)[0][0]
    pos_b, quat_b = math_utils.subtract_frame_transforms(
        robot.data.body_pos_w[:, base_id],
        robot.data.body_quat_w[:, base_id],
        robot.data.body_pos_w[:, tool_id],
        robot.data.body_quat_w[:, tool_id],
    )
    offset = torch.tensor(tcp_offset, dtype=pos_b.dtype, device=pos_b.device).expand_as(pos_b)
    identity = torch.zeros_like(quat_b)
    identity[:, 0] = 1.0
    pos_b, quat_b = math_utils.combine_frame_transforms(pos_b, quat_b, offset, identity)
    return torch.cat([pos_b, quat_b], dim=-1)


def base_pose_xy_yaw(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Base pose in the environment frame [x, y, yaw] (read from the virtual joints)."""
    robot = env.scene[asset_cfg.name]
    ids = robot.find_joints(n.BASE_PLANAR_JOINTS, preserve_order=True)[0]
    return robot.data.joint_pos[:, ids]


def base_velocity_body(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Base twist in the body frame [vx, vy, wz]."""
    robot = env.scene[asset_cfg.name]
    ids = robot.find_joints(n.BASE_PLANAR_JOINTS, preserve_order=True)[0]
    yaw = robot.data.joint_pos[:, ids[2]]
    vx_w, vy_w, wz = robot.data.joint_vel[:, ids].unbind(-1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz], dim=-1)


def base_odom_velocity(env: ManagerBasedEnv, action_name: str = "base") -> torch.Tensor:
    """Base twist as the wheel odometry reports it, body frame [vx, vy, wz]. With the response model this is what the
    real robot's encoders would give (no slip, no noise); without it, the exact applied twist."""
    return env.action_manager.get_term(action_name).odom_twist


def base_odom_pose(env: ManagerBasedEnv, action_name: str = "base") -> torch.Tensor:
    """Integrated wheel odometry [x, y, yaw] in the env frame, starting at the true pose of the episode. Drifts from
    ``base_pose_xy_yaw`` with the response model's gain error and noise; equals it without the model."""
    pose = env.action_manager.get_term(action_name).odom_pose
    return base_pose_xy_yaw(env) if pose is None else pose


def object_pose_env(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("cube")) -> torch.Tensor:
    """Pose of a rigid object in the environment frame [x, y, z, qw, qx, qy, qz] (privileged)."""
    obj = env.scene[asset_cfg.name]
    return torch.cat([obj.data.root_pos_w - env.scene.env_origins, obj.data.root_quat_w], dim=-1)
