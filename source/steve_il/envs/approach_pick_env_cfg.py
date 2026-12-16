"""Approach-and-pick environment: the pick-and-lift scene (table, cube, light: ``pick_lift_env_cfg``), but the base
starts about a metre away and drives (``approach_pick_scene``).

Differences from ``PickLiftEnvCfg``:
* the base moves, through the swerve response model (``robots/base_response.py``, randomised per episode), as in the
  whole-body pick;
* ``policy`` observations also get the base twist as the wheel odometry reports it (the real robot's ``/odom``);
  ``privileged`` the true one;
* the video camera stands farther back, to see the drive.
"""

import torch
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

import steve_il.mdp as mdp
from steve_il.envs import pick_lift_env_cfg as plc
from steve_il.robots.base_response import BaseResponseCfg

VIDEO_SIZE = plc.VIDEO_SIZE
# camera name -> (eye, look-at) in the env frame: from the side and behind the start, the table on the right
VIDEO_VIEWS = {"video_side": ((-2.4, -2.6, 2.3), (-0.4, 0.0, 0.7))}


@configclass
class ApproachPickObservationsCfg(plc.PickLiftObservationsCfg):
    @configclass
    class PolicyCfg(plc.PickLiftObservationsCfg.PolicyCfg):
        base_odom_vel = ObsTerm(func=mdp.base_odom_velocity)  # body frame, as the wheel odometry reports it

    @configclass
    class PrivilegedCfg(plc.PickLiftObservationsCfg.PrivilegedCfg):
        base_vel = ObsTerm(func=mdp.base_velocity_body)  # body frame, true

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class ApproachPickEnvCfg(plc.PickLiftEnvCfg):
    observations: ApproachPickObservationsCfg = ApproachPickObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.viewer.eye, self.viewer.lookat = VIDEO_VIEWS["video_side"]
        self.actions.base.response = BaseResponseCfg()


def with_video_cameras(cfg: ApproachPickEnvCfg) -> ApproachPickEnvCfg:
    return plc.with_video_cameras(cfg)


def place_video_cameras(env) -> None:
    for name, (eye, target) in VIDEO_VIEWS.items():
        origins = env.scene.env_origins
        e = torch.tensor([eye], dtype=torch.float32, device=env.device) + origins
        t = torch.tensor([target], dtype=torch.float32, device=env.device) + origins
        env.scene[name].set_world_poses_from_view(e, t)
