"""Pick-and-lift environment: one table and the cube (``pick_lift_scene``), Steve standing next to the table.

Same robot, timing (physics 120 Hz, control 30 Hz) and action layout as ``SteveEnvCfg`` (base twist 3 | arm joints 6 |
finger 1); the base twist is always zero in this task (the base stands still), so a policy outputs the arm and the
gripper only.

The table is a kinematic box: its height is randomised per episode by moving it up or down
(``place_table``, called by the episode runner after a reset); the box is as tall as the nominal table, so it floats
up to ``TABLE_TOP_Z_NOISE`` above the floor or sinks as far into it, which nothing sees. No walls: the real room only
roughly matches, and the policy sees the wrist camera's RGB and its depth only to ``max_depth``, not the room.

Observation groups (dicts, one tensor per term):
* ``policy``: what the policy gets besides the wrist camera, both read on the real robot: arm joints, gripper.
* ``privileged``: for the expert and for logging only: base pose (the expert plans in the world), arm joint
  velocities, TCP pose, cube pose, table pose, last action.

Cameras need ``--enable_cameras``: ``with_wrist_camera(cfg, camera=wcam.D435I)`` (``pick_place_env_cfg``) adds the
wrist camera, ``with_video_cameras`` a view from the side for videos.
"""

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

import steve_il.mdp as mdp
from steve_il.envs import pick_lift_scene as pls
from steve_il.envs.steve_env_cfg import SteveEnvCfg, SteveSceneCfg
from steve_il.envs.two_tone_cube import two_tone
from steve_il.envs.whole_body_pick_env_cfg import _spawn_cfg
from steve_il.envs.whole_body_scene import ObjectSpec
from steve_il.robots import steve_names as n

VIDEO_SIZE = (640, 480)
# camera name -> (eye, look-at) in the env frame: from the side and behind the robot, the table on the right
VIDEO_VIEWS = {"video_side": ((-1.6, -1.9, 1.9), (0.3, 0.0, 0.8))}

TABLE = ObjectSpec(pls.TABLE_NAME, "box", (pls.TABLE_DEPTH, pls.TABLE_WIDTH, pls.TABLE_TOP_Z), pls.TABLE_COLOR)
CUBE = ObjectSpec(pls.CUBE_NAME, "box", (pls.CUBE_SIZE,) * 3, pls.CUBE_SIDE_COLOR, mass=pls.CUBE_MASS)


@configclass
class PickLiftSceneCfg(SteveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=pls.LIGHT_INTENSITY))
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=_spawn_cfg(TABLE, kinematic=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(pls.table_prim().pose[:3])),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=two_tone(_spawn_cfg(CUBE, kinematic=False), pls.CUBE_TOP_COLOR),  # green top, white sides
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(pls.cube_prim(*pls.CUBE_REGION_XY, 0.0).pose[:3])),
    )


def _joints(names) -> dict:
    return {"asset_cfg": SceneEntityCfg("robot", joint_names=list(names), preserve_order=True)}


@configclass
class PickLiftObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(func=mdp.joint_pos, params=_joints(n.ARM_JOINTS))
        gripper_pos = ObsTerm(func=mdp.joint_pos, params=_joints([n.GRIPPER_DRIVEN_JOINT]))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class PrivilegedCfg(ObsGroup):
        base_pose = ObsTerm(func=mdp.base_pose_xy_yaw)  # true, env frame
        arm_joint_vel = ObsTerm(func=mdp.joint_vel, params=_joints(n.ARM_JOINTS))
        tcp_pose = ObsTerm(func=mdp.tcp_pose_in_base)  # base_link frame [xyz, wxyz]
        cube_pose = ObsTerm(func=mdp.object_pose_env, params={"asset_cfg": SceneEntityCfg("cube")})  # env frame
        table_pose = ObsTerm(func=mdp.object_pose_env, params={"asset_cfg": SceneEntityCfg("table")})  # env frame
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class PickLiftEnvCfg(SteveEnvCfg):
    scene: PickLiftSceneCfg = PickLiftSceneCfg(num_envs=1, env_spacing=5.0)
    observations: PickLiftObservationsCfg = PickLiftObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 600.0  # the scripted expert must not be cut by the time-out
        self.viewer.eye, self.viewer.lookat = VIDEO_VIEWS["video_side"]
        self.actions.base.response = None  # ideal base: a zero twist holds it still


def place_table(env, env_ids: torch.Tensor, top_z: list[float]) -> None:
    """Move the tables of ``env_ids`` so that their tops are at ``top_z`` (env frame)."""
    pose = torch.tensor([pls.table_prim().pose] * len(top_z), dtype=torch.float32, device=env.device)
    pose[:, 2] += torch.tensor(top_z, dtype=torch.float32, device=env.device) - pls.TABLE_TOP_Z
    pose[:, :3] += env.scene.env_origins[env_ids]
    env.scene["table"].write_root_pose_to_sim(pose, env_ids=env_ids)


def with_video_cameras(cfg: PickLiftEnvCfg) -> PickLiftEnvCfg:
    """Add the recording cameras (rendered every control step; ``place_video_cameras`` after the env is built)."""
    w, h = VIDEO_SIZE
    for name in VIDEO_VIEWS:
        setattr(cfg.scene, name, CameraCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", update_period=0.0, width=w, height=h,
                                           data_types=["rgb"],
                                           spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 50.0))))
    return cfg


def place_video_cameras(env) -> None:
    for name, (eye, target) in VIDEO_VIEWS.items():
        origins = env.scene.env_origins
        e = torch.tensor([eye], dtype=torch.float32, device=env.device) + origins
        t = torch.tensor([target], dtype=torch.float32, device=env.device) + origins
        env.scene[name].set_world_poses_from_view(e, t)
