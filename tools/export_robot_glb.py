"""Export Steve with cuRobo's collision spheres as a glTF binary (.glb), e.g. to look at in Blender.

The robot is the whole-body planning URDF (the model the spheres were fitted to) posed at one configuration; each
link's spheres from ``assets/steve/curobo/steve_whole_body.yml`` are placed with the same forward kinematics. In the
file the robot meshes are under ``robot`` and the spheres under ``spheres/<link>``, one colour per link, half
transparent, so either can be hidden in Blender's outliner.

    python tools/export_robot_glb.py                       # ARM_READY -> outputs/steve_spheres_ready.glb
    python tools/export_robot_glb.py --arm home
    python tools/export_robot_glb.py --arm 0 -1.57 0 -1.57 0 0 --out outputs/stretched.glb
    python tools/export_robot_glb.py --collision           # also the convex collision meshes, under ``collision``

Blender: File > Import > glTF 2.0. Transparency shows in Material Preview / Rendered viewport shading.
Needs numpy, pyyaml, trimesh, yourdfpy, pycollada (all in the steve_curobo venv; on another machine
``pip install numpy pyyaml trimesh yourdfpy pycollada lxml``). No Isaac Sim or GPU.
"""

from __future__ import annotations

import argparse
import colorsys
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml
import yourdfpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il import CUROBO_WHOLE_BODY_PATH, WHOLE_BODY_PLANNING_URDF_PATH  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402

ARM_POSES = {"ready": n.ARM_READY, "home": n.ARM_HOME, "zero": (0.0,) * 6}


def material(rgba) -> trimesh.visual.TextureVisuals:
    alpha_mode = "BLEND" if rgba[3] < 1.0 else "OPAQUE"
    mat = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[float(c) for c in rgba], metallicFactor=0.0, roughnessFactor=0.8, alphaMode=alpha_mode
    )
    return trimesh.visual.TextureVisuals(material=mat)


def add_group(scene: trimesh.Scene, name: str, parent: str | None = None) -> str:
    """An empty node (a collection in Blender) under ``parent`` (default: the scene root)."""
    scene.graph.update(frame_from=parent or scene.graph.base_frame, frame_to=name, matrix=np.eye(4))
    return name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", nargs="+", default=["ready"],
                   help=f"one of {sorted(ARM_POSES)} or 6 joint angles [rad] in ARM_JOINTS order")
    p.add_argument("--base", nargs=3, type=float, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW"))
    p.add_argument("--collision", action="store_true", help="also export the collision meshes")
    p.add_argument("--alpha", type=float, default=0.45, help="sphere opacity")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if len(args.arm) == 1 and args.arm[0] in ARM_POSES:
        pose_name, arm = args.arm[0], ARM_POSES[args.arm[0]]
    elif len(args.arm) == 6:
        pose_name, arm = "custom", tuple(float(a) for a in args.arm)
    else:
        p.error("--arm takes a pose name or 6 angles")
    out = args.out or ROOT / "outputs" / f"steve_spheres_{pose_name}.glb"

    urdf = yourdfpy.URDF.load(
        str(WHOLE_BODY_PLANNING_URDF_PATH), load_meshes=True, build_collision_scene_graph=args.collision,
        load_collision_meshes=args.collision,
    )
    q = dict(zip(n.WHOLE_BODY_JOINTS, (*args.base, *arm)))
    urdf.update_cfg(q)

    scene = trimesh.Scene()
    add_group(scene, "robot")
    for node in urdf.scene.graph.nodes_geometry:
        T, geom_name = urdf.scene.graph.get(node)
        scene.add_geometry(urdf.scene.geometry[geom_name].copy(), node_name=f"robot/{node}",
                           parent_node_name="robot", transform=T)

    if args.collision:
        add_group(scene, "collision")
        cs = urdf.collision_scene
        for node in cs.graph.nodes_geometry:
            T, geom_name = cs.graph.get(node)
            mesh = cs.geometry[geom_name].copy()
            mesh.visual = material((0.9, 0.3, 0.2, 0.35))
            scene.add_geometry(mesh, node_name=f"collision/{node}", parent_node_name="collision", transform=T)

    kin = yaml.safe_load(CUROBO_WHOLE_BODY_PATH.read_text())["robot_cfg"]["kinematics"]
    spheres = {link: s for link, s in kin["collision_spheres"].items() if link in urdf.link_map}
    add_group(scene, "spheres")
    unit = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    count, total_r = 0, []
    for k, (link, link_spheres) in enumerate(spheres.items()):
        rgb = colorsys.hsv_to_rgb((k * 0.618034) % 1.0, 0.75, 0.95)
        vis = material((*rgb, args.alpha))
        group = add_group(scene, f"spheres/{link}", parent="spheres")
        T_link = urdf.get_transform(frame_to=link, frame_from=urdf.base_link)
        for i, s in enumerate(link_spheres):
            if s["radius"] <= 0:  # unused slot
                continue
            ball = unit.copy()
            ball.apply_scale(s["radius"])
            ball.visual = vis
            T = T_link @ trimesh.transformations.translation_matrix(s["center"])
            scene.add_geometry(ball, node_name=f"{group}/{i}", parent_node_name=group, transform=T)
            count += 1
            total_r.append(s["radius"])

    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out, file_type="glb")
    r = np.array(total_r)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB): arm={pose_name} {np.round(arm, 3).tolist()}, "
          f"{count} spheres on {len(spheres)} links, radius {r.min() * 100:.1f}-{r.max() * 100:.1f} cm")
    skipped = sorted(set(kin["collision_spheres"]) - set(spheres))
    if skipped:
        print(f"not in the URDF (extra links, no spheres drawn): {skipped}")


if __name__ == "__main__":
    main()
