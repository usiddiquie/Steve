"""The cabinet with its sliding doors and the Corny box, Steve's left side towards it (``cabinet_scene``). Same robot,
timing and action layout as ``SteveEnvCfg``; the base stands still. The box is the scene entity ``cube`` (the pipeline's
name for the thing to pick), the cabinet an articulation with the doors' joints.

The cabinet's USD is generated: ``python -m steve_il.envs.cabinet`` + ``scripts/convert_urdf.py`` (``scripts/make_cabinet.sh``).
"""

import isaaclab.sim as sim_utils
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import steve_il.mdp as mdp
from steve_il import PROJECT_ROOT
from steve_il.envs import cabinet as cab
from steve_il.envs import cabinet_scene as cs
from steve_il.envs.steve_env_cfg import SteveEnvCfg, SteveSceneCfg
from steve_il.envs.whole_body_pick_env_cfg import _spawn_cfg
from steve_il.envs.whole_body_scene import ObjectSpec
from steve_il.robots import steve_names as n
from steve_il.robots.base_response import BaseResponseCfg
from steve_il.robots import tower_camera as tcam

CABINET_USD = PROJECT_ROOT / "assets" / "cabinet" / "usd" / "cabinet.usd"
DOOR_JOINT = "right_door_joint"
# with fewer solver steps the light gripper links give way under a few newtons and the fingers bend around the handle
# (at 16, the robot's default, the 4 N door stays shut; 2026-12-27)
SOLVER_STEPS = 128
BOX = ObjectSpec("corny_box", "box", cs.BOX_SIZE, cs.BOX_COLOR, mass=0.2)

CABINET_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/cabinet",
    spawn=sim_utils.UsdFileCfg(usd_path=str(CABINET_USD), activate_contact_sensors=False,
                               articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                                   solver_position_iteration_count=SOLVER_STEPS)),
    init_state=ArticulationCfg.InitialStateCfg(),
    actuators={"doors": ImplicitActuatorCfg(joint_names_expr=[".*_door_joint"], stiffness=0.0, damping=1.0,
                                            friction=cab.DOOR_STATIC_FRICTION, dynamic_friction=cab.DOOR_FRICTION)},
)


@configclass
class CabinetSceneCfg(SteveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1000.0))
    cabinet: ArticulationCfg = CABINET_CFG
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=_spawn_cfg(BOX, kinematic=False, friction=0.6),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.2, cab.SHELF_TOP + cs.BOX_SIZE[2] / 2 + 0.001)),
    )


def _joints(asset: str, names) -> dict:
    return {"asset_cfg": SceneEntityCfg(asset, joint_names=list(names), preserve_order=True)}


@configclass
class CabinetObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        arm_joint_pos = ObsTerm(func=mdp.joint_pos, params=_joints("robot", n.ARM_JOINTS))
        gripper_pos = ObsTerm(func=mdp.joint_pos, params=_joints("robot", [n.GRIPPER_DRIVEN_JOINT]))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class PrivilegedCfg(ObsGroup):
        base_pose = ObsTerm(func=mdp.base_pose_xy_yaw)  # true, env frame
        arm_joint_vel = ObsTerm(func=mdp.joint_vel, params=_joints("robot", n.ARM_JOINTS))
        tcp_pose = ObsTerm(func=mdp.tcp_pose_in_base)  # base_link frame [xyz, wxyz]
        cube_pose = ObsTerm(func=mdp.object_pose_env, params={"asset_cfg": SceneEntityCfg("cube")})  # the box, env frame
        door_pos = ObsTerm(func=mdp.joint_pos, params=_joints("cabinet", [DOOR_JOINT]))
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class CabinetEnvCfg(SteveEnvCfg):
    scene: CabinetSceneCfg = CabinetSceneCfg(num_envs=1, env_spacing=5.0)
    observations: CabinetObservationsCfg = CabinetObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 600.0  # the scripted expert must not be cut by the time-out
        self.viewer.eye, self.viewer.lookat = (1.6, -2.2, 1.9), (0.1, 0.0, 0.7)
        self.scene.robot = self.scene.robot.copy()
        self.scene.robot.spawn = self.scene.robot.spawn.copy()
        self.scene.robot.spawn.articulation_props = self.scene.robot.spawn.articulation_props.replace(
            solver_position_iteration_count=SOLVER_STEPS)
        self.actions.base.response = None  # ideal base: a zero twist holds it still


@configclass
class CabinetFullObservationsCfg(CabinetObservationsCfg):
    @configclass
    class PrivilegedCfg(CabinetObservationsCfg.PrivilegedCfg):
        base_vel = ObsTerm(func=mdp.base_velocity_body)  # body frame, true

    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class CabinetFullEnvCfg(CabinetEnvCfg):
    """cabinet_full: the base drives, through the swerve response model (``robots/base_response.py``)."""

    observations: CabinetFullObservationsCfg = CabinetFullObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.base.response = BaseResponseCfg()


def with_tower_camera(cfg, camera=tcam.ZED_CABINET, **kwargs):
    """The tower camera, rendered with a centred principal point (``tower_camera.centred``); read it with
    ``tower_image``, which cuts ``camera``'s own image out."""
    from steve_il.envs.approach_pick_side_env_cfg import with_tower_camera as add

    return add(cfg, camera=tcam.centred(camera)[0], **kwargs)


def tower_image(env, key: str, camera=tcam.ZED_CABINET) -> torch.Tensor:
    """[N, H, W, C] of the tower camera's output ``key``, as ``camera`` sees it."""
    x, y = tcam.centred(camera)[1]
    return env.scene["tower_cam"].data.output[key][:, y:y + camera.height, x:x + camera.width]


def own_labels(cam, seg_name: str, env_ids=None, cabinet: bool = False) -> torch.Tensor:
    """[N, H, W] uint8 per env: ``dataset.MASK_CUBE`` where the renderer's segmentation has that env's own box,
    ``dataset.MASK_TARGET`` where it has the right door's red handle; ``cabinet``: ``dataset.MASK_TABLE`` on the rest of its
    own cabinet (body, inside, doors, blocks)."""
    import re

    from steve_il.collect import dataset as ds

    seg = cam.data.output[seg_name][..., 0]
    ids = list(range(len(seg))) if env_ids is None else list(env_ids)
    seg = seg[ids]
    out = torch.zeros(seg.shape, dtype=torch.uint8, device=seg.device)
    row = {e: k for k, e in enumerate(ids)}
    for i, path in cam.data.info[seg_name]["idToLabels"].items():
        m = re.search(r"/env_(\d+)/(cube|cabinet/right_door/visuals/mesh_[1-9]|cabinet/)", str(path))  # mesh_0: the door itself
        if m and int(m[1]) in row and (cabinet or m[2] != "cabinet/"):
            k = row[int(m[1])]
            out[k][seg[k] == int(i)] = {"cube": ds.MASK_CUBE, "cabinet/": ds.MASK_TABLE}.get(m[2], ds.MASK_TARGET)
    return out


def place_doors(env, env_ids: torch.Tensor, right: list[float]) -> None:
    """The right doors of ``env_ids`` at these joint positions, the left ones closed, all at rest."""
    c = env.scene["cabinet"]
    q = torch.zeros(len(env_ids), c.num_joints, device=env.device)
    q[:, c.joint_names.index(DOOR_JOINT)] = torch.tensor(right, dtype=torch.float32, device=env.device)
    c.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
