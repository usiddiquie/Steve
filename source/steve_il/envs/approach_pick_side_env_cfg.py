"""Approach-and-pick on the robot's right side (``approach_pick_side_scene``): the approach_pick environment with the real
desk's shape (a thin top, the front edge curving towards the robot on the right); the tower's ZED 2i is added with
``with_tower_camera``."""

from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.sim.spawners.shapes import shapes
from isaaclab.sim.utils import bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass

from steve_il.envs import approach_pick_side_scene as ss
from steve_il.envs import pick_lift_scene as pls
from steve_il.envs.approach_pick_env_cfg import ApproachPickEnvCfg
from steve_il.envs.pick_lift_env_cfg import PickLiftSceneCfg
from steve_il.envs.whole_body_pick_env_cfg import _spawn_cfg
from steve_il.envs.whole_body_scene import ObjectSpec
from steve_il.robots import tower_camera as tcam
from steve_il.robots import wrist_camera as wcam

TOWER_CAM = "tower_cam"


@clone
def spawn_desk(prim_path: str, cfg, translation=None, orientation=None, **kwargs):
    """The desk's box, and the curved part (seen only, no collision) as a prism under the same prim."""
    prim = shapes.spawn_cuboid.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    cx, cy = ss.DESK_DEPTH / 2, ss.DESK_LEFT - ss.DESK_LENGTH / 2
    h = ss.DESK_THICKNESS / 2
    points, counts, indices = [], [], []
    # strips between neighbouring curve points, from the straight edge's line to the curve: convex quads, closed prisms
    for (s0, a0), (s1, a1) in zip(ss.DESK_CURVE[:-1], ss.DESK_CURVE[1:]):
        quad = [(0.0, s0), (0.0, s1), (-a1, s1), (-a0, s0)]
        k = len(points)
        points += [(x - cx, ss.DESK_LEFT - s - cy, z) for z in (-h, h) for x, s in quad]
        faces = [(k + 3, k + 2, k + 1, k), (k + 4, k + 5, k + 6, k + 7), (k + 2, k + 3, k + 7, k + 6)]
        counts += [4] * len(faces)
        indices += [i for f in faces for i in f]
    create_prim(f"{prim_path}/curve/mesh", "Mesh", stage=get_current_stage(), attributes={
        "points": points, "faceVertexCounts": counts, "faceVertexIndices": indices, "subdivisionScheme": "none",
        "doubleSided": True})
    cfg.visual_material.func(f"{prim_path}/curve/material", cfg.visual_material)
    bind_visual_material(f"{prim_path}/curve/mesh", f"{prim_path}/curve/material")
    return prim


@configclass
class DeskCfg(sim_utils.CuboidCfg):
    func: Callable = spawn_desk


def _desk() -> DeskCfg:
    box = _spawn_cfg(ObjectSpec(pls.TABLE_NAME, "box", (ss.DESK_DEPTH, ss.DESK_LENGTH, ss.DESK_THICKNESS), pls.TABLE_COLOR),
                     kinematic=True)
    return DeskCfg(**{k: getattr(box, k) for k in box.__dataclass_fields__ if k != "func"})


@configclass
class ApproachPickSideSceneCfg(PickLiftSceneCfg):
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=_desk(),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(float(v) for v in ss.desk_pose(pls.TABLE_TOP_Z)[:3])),
    )


@configclass
class ApproachPickSideEnvCfg(ApproachPickEnvCfg):
    scene: ApproachPickSideSceneCfg = ApproachPickSideSceneCfg(num_envs=1, env_spacing=6.0)


def place_desk(env, env_ids: torch.Tensor, top_z: list[float]) -> None:
    """The desks of ``env_ids`` with their tops at ``top_z`` (env frame)."""
    import numpy as np

    pose = torch.as_tensor(np.array([ss.desk_pose(z) for z in top_z]), dtype=torch.float32, device=env.device)
    pose[:, :3] += env.scene.env_origins[env_ids]
    env.scene["table"].write_root_pose_to_sim(pose, env_ids=env_ids)


def with_tower_camera(cfg, update_period: float = 0.0, tiled: bool = True, data_types=wcam.DATA_TYPES,
                      camera: wcam.CameraModel = tcam.ZED):
    """Add the tower camera (as ``pick_place_env_cfg.with_wrist_camera``), ``env.scene["tower_cam"]``.

    WRONG for ``tcam.ZED``: Isaac ignores the principal point's offset, so its images are 44 px (of 256) to the side of
    the real camera's. Left as it is because ``side_v1`` was trained and is evaluated on them; a new policy must use
    ``tower_camera.centred`` as ``cabinet_env_cfg.with_tower_camera`` does."""
    k = camera.intrinsic_matrix()
    k[2], k[5] = camera.cx + 0.5, camera.cy + 0.5  # Isaac counts from the image's middle (w / 2)
    spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(k, camera.width, camera.height,
                                                             clipping_range=camera.clip, focal_length=2.0)
    cfg.scene.tower_cam = (TiledCameraCfg if tiled else CameraCfg)(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{tcam.MOUNT_LINK}/{TOWER_CAM}", update_period=update_period,
        width=camera.width, height=camera.height, data_types=list(data_types),
        colorize_instance_id_segmentation=False, spawn=spawn,
        offset=CameraCfg.OffsetCfg(pos=tuple(camera.mount_pos), rot=tuple(float(v) for v in camera.mount_quat()),
                                   convention="ros"))
    return cfg


def own_labels(cam, seg_name: str, env_ids=None) -> torch.Tensor:
    """[N, H, W] uint8 per env: ``dataset.MASK_TABLE`` / ``MASK_CUBE`` / ``MASK_TARGET`` where the renderer's segmentation
    has that env's own table / cube / target (the neighbours' stand in the background)."""
    import re

    from steve_il.collect import dataset as ds

    seg = cam.data.output[seg_name][..., 0]
    ids = list(range(len(seg))) if env_ids is None else list(env_ids)
    seg = seg[ids]
    out = torch.zeros(seg.shape, dtype=torch.uint8, device=seg.device)
    row = {e: k for k, e in enumerate(ids)}
    for i, path in cam.data.info[seg_name]["idToLabels"].items():
        m = re.search(r"/env_(\d+)/(table|cube|target)", str(path))
        if m and int(m[1]) in row:
            k = row[int(m[1])]
            out[k][seg[k] == int(i)] = {"table": ds.MASK_TABLE, "cube": ds.MASK_CUBE, "target": ds.MASK_TARGET}[m[2]]
    return out
