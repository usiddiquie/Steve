"""Whole-body pick environment: a table with one cube, Steve starting some distance away (``whole_body_scene``).

Same robot, timing, observations and action layout as ``SteveEnvCfg`` (base twist 3 | arm joints 6 | finger 1). The base goes through the swerve response model (``robots/base_response.py``, randomised per episode);
set ``cfg.actions.base.response = None`` for the old ideal base (command + ramps only). ``with_video_cameras(cfg)`` adds two RGB cameras for recording (overview and close-up of the table);
they need ``--enable_cameras`` and are placed after the env is built (``VIDEO_VIEWS``).
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from steve_il.envs import whole_body_scene as ws
from steve_il.envs.steve_env_cfg import SteveEnvCfg, SteveSceneCfg
from steve_il.robots.base_response import BaseResponseCfg

VIDEO_SIZE = (640, 480)  # per camera (width, height)
# camera name -> (eye, look-at) in the env frame
VIDEO_VIEWS = {
    "video_overview": ((-0.3, -3.1, 2.1), (-0.2, 0.0, 0.45)),
    "video_closeup": ((1.75, -1.15, 1.25), (0.6, 0.0, 0.5)),
}


def _spawn_cfg(spec: ws.ObjectSpec, kinematic: bool, collision: bool = True, friction: float = 1.5):
    """Spawner for one box / cylinder. High friction (``max`` combine mode) so the pads can hold it."""
    common = dict(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=kinematic, max_depenetration_velocity=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=collision),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color),
    )
    if not kinematic:
        common["mass_props"] = sim_utils.MassPropertiesCfg(mass=spec.mass)
        common["physics_material"] = sim_utils.RigidBodyMaterialCfg(
            static_friction=friction, dynamic_friction=friction, restitution=0.0, friction_combine_mode="max"
        )
    if spec.kind == "box":
        return sim_utils.CuboidCfg(size=spec.size, **common)
    return sim_utils.CylinderCfg(radius=spec.size[0], height=spec.size[1], axis="Z", **common)


@configclass
class SteveWholeBodySceneCfg(SteveSceneCfg):
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=sim_utils.CuboidCfg(
            size=ws.TABLE.size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.40, 0.25)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(ws.TABLE.pose[:3])),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        spawn=_spawn_cfg(ws.CUBE, kinematic=False),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(ws.CUBE.prim(0.75, 0.0).pose[:3])),
    )


@configclass
class SteveWholeBodyPickEnvCfg(SteveEnvCfg):
    scene: SteveWholeBodySceneCfg = SteveWholeBodySceneCfg(num_envs=1, env_spacing=8.0)

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 600.0  # the scripted expert must not be cut by the time-out
        self.viewer.eye, self.viewer.lookat = VIDEO_VIEWS["video_overview"]
        self.actions.base.response = BaseResponseCfg()


def with_video_cameras(cfg: SteveWholeBodyPickEnvCfg) -> SteveWholeBodyPickEnvCfg:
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
