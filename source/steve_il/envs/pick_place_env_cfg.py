"""Pick-and-place environment: the room of ``pick_place_scene`` (walls, pick and place tables, the cube, the place
marker) with Steve somewhere in the middle.

Same robot, timing (physics 120 Hz, control 30 Hz) and action layout as ``SteveEnvCfg`` (base twist 3 | arm joints 6 |
finger 1). The base is the ideal one (command + ramps) for now; ``cfg.actions.base.response = BaseResponseCfg()``
switches the randomised swerve model on.

Observation groups (dicts, one tensor per term):
* ``policy``: what the policy gets besides the wrist camera, all available on the real robot: arm joints, gripper,
  base pose in the room (from localisation on the robot; here the true pose), base twist from wheel odometry.
* ``privileged``: for the expert and for logging only: true base pose / twist, arm joint velocities, TCP pose, cube
  pose, last action.

Cameras need ``--enable_cameras`` and are added on request:
* ``with_wrist_camera(cfg)``: the RGB-D camera on the gripper (``robots/wrist_camera.py``), ``env.scene["wrist_cam"]``.
* ``with_video_cameras(cfg)``: RGB views for videos (``VIDEO_VIEWS``), placed after the env is built
  (``place_video_cameras``).
"""

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.utils import configclass

import steve_il.mdp as mdp
from steve_il.envs import pick_place_scene as pps
from steve_il.envs.steve_env_cfg import SteveEnvCfg, SteveSceneCfg
from steve_il.envs.whole_body_pick_env_cfg import _spawn_cfg
from steve_il.planning.world import Prim
from steve_il.robots import steve_names as n
from steve_il.robots import wrist_camera as wcam

WRIST_CAM = "wrist_cam"
VIDEO_SIZE = (640, 480)  # per camera (width, height)
# camera name -> (eye, look-at) in the env frame. Overview from high above the -x wall: the pick table (+y) on the left.
VIDEO_VIEWS = {
    "video_overview": ((-3.0, 0.0, 6.0), (0.3, 0.0, 0.0)),
}


def _static_box(prim: Prim, color, collision: bool = True) -> AssetBaseCfg:
    """A box that never moves: a collider without a rigid body, or only drawn (``collision=False``)."""
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim.name}",
        spawn=sim_utils.CuboidCfg(
            size=tuple(prim.size),
            collision_props=sim_utils.CollisionPropertiesCfg() if collision else None,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0) if collision else None,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(prim.pose[:3]), rot=tuple(prim.pose[3:])),
    )


_walls = {w.name: w for w in pps.WALLS}
_marker = pps.MARKER.prim(*pps.PLACE_XY_YAW)
_marker.pose[2] = pps.TABLE_TOP_Z + pps.MARKER.size[2] / 2  # lies on the table top; the cube rests on the table


@configclass
class PickPlaceSceneCfg(SteveSceneCfg):
    wall_x_neg = _static_box(_walls["wall_x_neg"], pps.WALL_COLOR)
    wall_x_pos = _static_box(_walls["wall_x_pos"], pps.WALL_COLOR)
    wall_y_neg = _static_box(_walls["wall_y_neg"], pps.WALL_COLOR)
    wall_y_pos = _static_box(_walls["wall_y_pos"], pps.WALL_COLOR)
    pick_table = _static_box(pps.PICK_TABLE, pps.TABLE_COLOR)
    place_table = _static_box(pps.PLACE_TABLE, pps.TABLE_COLOR)
    place_marker = _static_box(_marker, pps.MARKER.color, collision=False)
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=_spawn_cfg(pps.CUBE, kinematic=False),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(pps.CUBE.prim(0.0, sum(pps.CUBE_Y) / 2).pose[:3])),
    )


def _joints(names) -> dict:
    return {"asset_cfg": SceneEntityCfg("robot", joint_names=list(names), preserve_order=True)}


@configclass
class PickPlaceObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(func=mdp.joint_pos, params=_joints(n.ARM_JOINTS))
        gripper_pos = ObsTerm(func=mdp.joint_pos, params=_joints([n.GRIPPER_DRIVEN_JOINT]))
        base_pose = ObsTerm(func=mdp.base_pose_xy_yaw)  # env frame [x, y, yaw]: stands in for localisation
        base_odom_vel = ObsTerm(func=mdp.base_odom_velocity)  # body frame [vx, vy, wz], wheel odometry

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class PrivilegedCfg(ObsGroup):
        base_pose = ObsTerm(func=mdp.base_pose_xy_yaw)  # true, env frame
        base_vel = ObsTerm(func=mdp.base_velocity_body)  # true, body frame
        arm_joint_vel = ObsTerm(func=mdp.joint_vel, params=_joints(n.ARM_JOINTS))
        tcp_pose = ObsTerm(func=mdp.tcp_pose_in_base)  # base_link frame [xyz, wxyz]
        cube_pose = ObsTerm(func=mdp.object_pose_env, params={"asset_cfg": SceneEntityCfg("cube")})  # env frame
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class PickPlaceEnvCfg(SteveEnvCfg):
    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=1, env_spacing=8.0)
    observations: PickPlaceObservationsCfg = PickPlaceObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 600.0  # the scripted expert must not be cut by the time-out
        self.viewer.eye, self.viewer.lookat = VIDEO_VIEWS["video_overview"]
        self.actions.base.response = None  # ideal base (v1)


def with_wrist_camera(cfg, update_period: float = 0.0, tiled: bool = True,
                      data_types: tuple[str, ...] = wcam.DATA_TYPES, camera: wcam.CameraModel | None = None):
    """Add the wrist RGB-D camera (``update_period`` 0: rendered every control step) to any env config with a
    Steve. ``tiled``: one render of all sub-envs' cameras (``TiledCamera``), ~12x faster with 32 sub-envs; same depth,
    RGB within the renderer's own frame-to-frame noise. Datasets are rendered tiled, so a policy should see the tiled
    camera too. ``data_types``: e.g. with ``"instance_id_segmentation_fast"`` (raw ids; ``camera.data.info`` maps them
    to prim paths). ``camera``: a ``wrist_camera.CameraModel`` (intrinsics + mount); None: the pick-place datasets'
    D405-like camera, built as it always was."""
    if camera is None:
        focal, aperture = wcam.focal_and_aperture()
        spawn = sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=aperture, clipping_range=wcam.CLIP)
        size, pos, quat = (wcam.WIDTH, wcam.HEIGHT), wcam.MOUNT_POS, wcam.mount_quat()
    else:
        # camera_info's principal point counts pixel centres from 0; Isaac's offset is from the image's middle (w / 2)
        k = camera.intrinsic_matrix()
        k[2], k[5] = camera.cx + 0.5, camera.cy + 0.5
        spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(k, camera.width, camera.height,
                                                                 clipping_range=camera.clip, focal_length=2.0)
        size, pos, quat = (camera.width, camera.height), camera.mount_pos, camera.mount_quat()
    cfg.scene.wrist_cam = (TiledCameraCfg if tiled else CameraCfg)(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{wcam.MOUNT_LINK}/{WRIST_CAM}",
        update_period=update_period,
        width=size[0],
        height=size[1],
        data_types=list(data_types),
        colorize_instance_id_segmentation=False,
        spawn=spawn,
        offset=CameraCfg.OffsetCfg(pos=tuple(pos), rot=tuple(float(v) for v in quat), convention="ros"),
    )
    return cfg


def with_video_cameras(cfg: PickPlaceEnvCfg) -> PickPlaceEnvCfg:
    """Add the recording cameras (rendered every control step)."""
    w, h = VIDEO_SIZE
    for name in VIDEO_VIEWS:
        setattr(
            cfg.scene,
            name,
            CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                update_period=0.0,
                width=w,
                height=h,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 50.0)),
            ),
        )
    return cfg


def place_video_cameras(env) -> None:
    for name, (eye, target) in VIDEO_VIEWS.items():
        origins = env.scene.env_origins
        e = torch.tensor([eye], dtype=torch.float32, device=env.device) + origins
        t = torch.tensor([target], dtype=torch.float32, device=env.device) + origins
        env.scene[name].set_world_poses_from_view(e, t)
