"""A cuboid whose top face has its own colour: the pick-lift cube (green top, white sides, like the real 3D print).

``TwoToneCuboidCfg`` is a ``CuboidCfg`` (same rigid body, collision, mass and physics material) with ``top_color``:
the spawner adds a visual-only plate, ``CAP_THICKNESS`` thick, lying on the top face under the cube's prim, so it
moves with the cube and shows in the cube's instance segmentation (its path is under the cube's).
"""

from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.shapes import shapes
from isaaclab.sim.utils import bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass

CAP_THICKNESS = 0.0005  # [m]


@clone
def spawn_two_tone_cuboid(prim_path: str, cfg: TwoToneCuboidCfg, translation=None, orientation=None, **kwargs):
    prim = shapes.spawn_cuboid.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    sx, sy, sz = cfg.size
    cap = f"{prim_path}/top"
    create_prim(f"{cap}/mesh", "Cube", translation=(0.0, 0.0, sz / 2 + CAP_THICKNESS / 2),
                scale=(sx, sy, CAP_THICKNESS), attributes={"size": 1.0}, stage=get_current_stage())
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=cfg.top_color)
    material.func(f"{cap}/material", material)
    bind_visual_material(f"{cap}/mesh", f"{cap}/material")
    return prim


@configclass
class TwoToneCuboidCfg(sim_utils.CuboidCfg):
    func: Callable = spawn_two_tone_cuboid
    top_color: tuple[float, float, float] = (0.0, 0.5, 0.0)


def two_tone(cfg: sim_utils.CuboidCfg, top_color: tuple[float, float, float]) -> TwoToneCuboidCfg:
    """``cfg`` (a ``CuboidCfg``, its colour for the sides) with a top of ``top_color``."""
    fields = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "func"}
    return TwoToneCuboidCfg(**fields, top_color=top_color)
