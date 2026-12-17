"""Approach-and-stack environment: the approach-and-pick environment (``approach_pick_env_cfg``: table, green-top cube,
swerve base model, odometry observation) plus the red-top cube to stack on, ``target`` (same size and mass, white
sides, a dynamic body: it can be pushed). ``privileged`` observations also get its pose (``target_pose``, env frame).
"""

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import steve_il.mdp as mdp
from steve_il.envs import approach_pick_env_cfg as apc
from steve_il.envs import approach_stack_scene as ass
from steve_il.envs import pick_lift_env_cfg as plc
from steve_il.envs import pick_lift_scene as pls
from steve_il.envs.two_tone_cube import two_tone
from steve_il.envs.whole_body_pick_env_cfg import _spawn_cfg
from steve_il.envs.whole_body_scene import ObjectSpec

TARGET = ObjectSpec(ass.TARGET_NAME, "box", (pls.CUBE_SIZE,) * 3, pls.CUBE_SIDE_COLOR, mass=pls.CUBE_MASS)
VIDEO_SIZE = apc.VIDEO_SIZE


@configclass
class ApproachStackSceneCfg(plc.PickLiftSceneCfg):
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target",
        spawn=two_tone(_spawn_cfg(TARGET, kinematic=False), ass.TARGET_TOP_COLOR),  # red top, white sides
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(ass.target_prim(0.4, 0.3, 0.0).pose[:3])),
    )


@configclass
class ApproachStackObservationsCfg(apc.ApproachPickObservationsCfg):
    @configclass
    class PrivilegedCfg(apc.ApproachPickObservationsCfg.PrivilegedCfg):
        target_pose = ObsTerm(func=mdp.object_pose_env, params={"asset_cfg": SceneEntityCfg("target")})  # env frame

    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class ApproachStackEnvCfg(apc.ApproachPickEnvCfg):
    scene: ApproachStackSceneCfg = ApproachStackSceneCfg(num_envs=1, env_spacing=5.0)
    observations: ApproachStackObservationsCfg = ApproachStackObservationsCfg()


def place_target(env, env_ids, poses) -> None:
    """Put the red cubes of ``env_ids`` at ``poses`` [n, 7] (env frame), at rest."""
    import torch

    pose = torch.as_tensor(poses, dtype=torch.float32, device=env.device).clone()
    pose[:, :3] += env.scene.env_origins[env_ids]
    env.scene["target"].write_root_pose_to_sim(pose, env_ids=env_ids)
    env.scene["target"].write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids)


with_video_cameras = apc.with_video_cameras
place_video_cameras = apc.place_video_cameras
