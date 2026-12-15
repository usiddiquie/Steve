"""Twin check: the real robot's wrist-camera views next to the same views rendered in Isaac Sim.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/twin_check.py --headless --views <dir>/twin/views.json

``views.json`` (made on the real-data side, RealSteve ``robot_reference/2026-12-15/camera/twin_scene.py``) has every
view's arm joints and image folder (``color.png``, ``depth_aligned.png``: the D435i's depth aligned to its colour
image, mm) and the scene measured from those images: the table top height and its near edge in ``base_link``,
the cube's top centre and yaw. One sub-env per view: the robot at the env origin (base joints 0, gripper open), the
table and cube placed as measured, the wrist camera ``wrist_camera.D435I_SENSOR`` at 640 x 480. Everything here
comes from the sim model (URDF, camera mount and intrinsics), so a mismatch with the real images points at it.

Per view:
* table: real minus sim depth on the pixels the renderer says are table (and the real camera has depth for);
* cube: the same on the cube's pixels, and the cube's outline: sim from the renderer, real where the real depth
  is more than 1 cm in front of the bare table (a second render without the cube), near the sim cube; their IoU and
  the offset of their centres [px];
* a panel image: real RGB | sim RGB | both blended, real depth | sim depth | real - sim (+-2 cm).
Results in ``--out``: ``report.json``, ``<view>.png`` (the panel), ``<view>_sim_rgb.png`` and ``<view>_sim_depth.png``
(16 bit, mm, 0 = nothing within the far clipping plane; no depth range applied).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--views", type=Path, required=True, help="views.json of the real captures")
parser.add_argument("--out", type=Path, default=ROOT / "logs" / "twin_check")
parser.add_argument("--renders", type=int, default=30, help="frames rendered per state (the RTX accumulation)")
parser.add_argument("--json-camera", action="store_true",
                    help="mount the camera at views.json's camera_in_tool0 (4x4) instead of wrist_camera.D435I_SENSOR's")
parser.add_argument("--light", type=float, default=None, help="dome light intensity (default: the env's)")
parser.add_argument("--table-color", type=float, nargs=3, default=None)
parser.add_argument("--cube-top-color", type=float, nargs=3, default=None)
parser.add_argument("--cube-side-color", type=float, nargs=3, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from PIL import Image  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.envs.pick_lift_env_cfg import PickLiftEnvCfg  # noqa: E402
from steve_il.envs.pick_place_env_cfg import WRIST_CAM, with_wrist_camera  # noqa: E402
from steve_il.envs.whole_body_pick_env_cfg import _spawn_cfg  # noqa: E402
from steve_il.envs.whole_body_scene import ObjectSpec  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402

SEG = "instance_id_segmentation_fast"
TABLE_SIZE = (1.6, 2.4)  # [m] depth (away from the robot), width: larger than anything the views see
DIFF_RANGE = 0.02  # [m] colour scale of the difference image
CUBE_STEP = 0.01  # [m] real cube pixels: this far in front of the bare table
AWAY = (0.0, 0.0, -5.0)  # where the cube goes for the bare-table render


def depth_vis(d: np.ndarray, near: float, far: float = 1.2) -> np.ndarray:
    v = cv2.applyColorMap((np.clip((d - near) / (far - near), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    v = v[..., ::-1].copy()
    v[~(d > 0)] = 0
    return v


def diff_vis(diff: np.ndarray) -> np.ndarray:
    """White: equal; red: the real surface farther than the sim one; blue: nearer; grey: no depth in one of them."""
    x = np.nan_to_num(np.clip(diff / DIFF_RANGE, -1, 1))
    v = np.full(diff.shape + (3,), 255.0)
    v[..., 0] -= 255 * np.clip(-x, 0, 1)
    v[..., 1] -= 255 * np.abs(x)
    v[..., 2] -= 255 * np.clip(x, 0, 1)
    v = v.astype(np.uint8)
    v[np.isnan(diff)] = 60
    return v


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def stats(x: np.ndarray) -> dict:
    if x.size < 50:
        return {"pixels": int(x.size)}
    p = np.percentile(x, [10, 50, 90]) * 1000
    return {"pixels": int(x.size), "median_mm": round(float(p[1]), 2), "p10_mm": round(float(p[0]), 2),
            "p90_mm": round(float(p[2]), 2)}


def main() -> int:
    spec = json.loads(args.views.read_text())
    scene, views = spec["scene"], spec["views"]
    cam_model = wcam.D435I_SENSOR
    if args.json_camera:  # try another calibration without touching the model
        from dataclasses import replace

        t = np.array(spec["camera_in_tool0"])
        cam_model = replace(cam_model, name="d435i_color_json", mount_pos=tuple(t[:3, 3]),
                            mount_wxyz=tuple(geo.quat_from_matrix(t[:3, :3])))
    top = scene["table_top_z"]

    cfg = with_wrist_camera(PickLiftEnvCfg(), camera=cam_model, data_types=(*wcam.DATA_TYPES, SEG))
    table = ObjectSpec(pls.TABLE_NAME, "box", (*TABLE_SIZE, top), tuple(args.table_color or pls.TABLE_COLOR))
    cfg.scene.table.spawn = _spawn_cfg(table, kinematic=True)
    if args.light is not None:
        cfg.scene.light.spawn.intensity = args.light
    if args.cube_top_color:
        cfg.scene.cube.spawn.top_color = tuple(args.cube_top_color)
    if args.cube_side_color:
        cfg.scene.cube.spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(args.cube_side_color))
    cfg.scene.num_envs = len(views)
    env = ManagerBasedRLEnv(cfg)
    env.reset()
    robot, cube, tab, cam = env.scene["robot"], env.scene["cube"], env.scene["table"], env.scene[WRIST_CAM]
    dev, nv = env.device, len(views)
    ids = torch.arange(nv, device=dev)
    origins = env.scene.env_origins

    # the robot: base joints 0 (base_link = env frame), arm as captured, gripper open
    q = torch.zeros(nv, len(robot.joint_names), device=dev)
    arm = [robot.joint_names.index(j) for j in n.ARM_JOINTS]
    q[:, arm] = torch.tensor([v["joints"] for v in views], dtype=torch.float32, device=dev)

    # the table: near edge x = edge_x + tan(edge_yaw) y in base_link, top at table_top_z
    yaw_t = -scene["table_edge_yaw"]  # the table's x axis, turned like the edge
    centre = np.array([scene["table_edge_x"], 0.0]) + TABLE_SIZE[0] / 2 * np.array([np.cos(yaw_t), np.sin(yaw_t)])
    t_pose = torch.tensor([[*centre, top / 2, *geo.quat_from_yaw(yaw_t)]] * nv, dtype=torch.float32, device=dev)
    t_pose[:, :3] += origins
    c = scene["cube_top_centre"]
    c_pose = torch.tensor([[c[0], c[1], c[2] - scene["cube_size"] / 2, *geo.quat_from_yaw(scene["cube_yaw"])]] * nv,
                          dtype=torch.float32, device=dev)
    c_pose[:, :3] += origins
    away = c_pose.clone()
    away[:, :3] = origins + torch.tensor(AWAY, device=dev)

    def render(cube_pose):
        for _ in range(args.renders):
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            tab.write_root_pose_to_sim(t_pose)
            cube.write_root_pose_to_sim(cube_pose)
            cube.write_root_velocity_to_sim(torch.zeros(nv, 6, device=dev))
            env.sim.render()
        cam.update(0.0, force_recompute=True)
        out = cam.data.output
        labels = cam.data.info[SEG]["idToLabels"]
        seg = out[SEG][..., 0].cpu().numpy()
        def ids_of(word):
            return np.array([int(i) for i, p in labels.items() if word in str(p)], dtype=seg.dtype)
        return (out["rgb"][..., :3].cpu().numpy(), out["distance_to_image_plane"][..., 0].cpu().numpy(),
                np.isin(seg, ids_of("/table")), np.isin(seg, ids_of("/cube")))

    rgb, depth, is_table, is_cube = render(c_pose)
    _, bare, _, _ = render(away)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"views_json": str(args.views), "camera": cam_model.to_dict(), "scene": scene, "views": {}}
    print(f"{'view':12s} {'table: real-sim median (p10..p90) mm':38s} {'cube: median mm':16s} {'outline IoU':11s} centre offset px")
    for k, v in enumerate(views):
        real_rgb = np.array(Image.open(Path(v["dir"]) / "color.png").convert("RGB"))
        real = np.array(Image.open(Path(v["dir"]) / "depth_aligned.png")).astype(np.float64) / 1000
        sim = np.nan_to_num(depth[k].astype(np.float64), nan=0.0, posinf=0.0)
        sim_seen = np.where((sim >= cam_model.min_depth) & (sim <= cam_model.max_depth), sim, 0.0)
        both = (real > 0) & (sim_seen > 0)
        diff = np.where(both, real - sim, np.nan)
        r = {"table": stats(diff[both & is_table[k]]), "cube": stats(diff[both & is_cube[k]])}

        sim_cube = is_cube[k]
        if sim_cube.sum() > 50:
            ys, xs = np.nonzero(sim_cube)
            win = np.zeros_like(sim_cube)
            win[max(0, ys.min() - 40):ys.max() + 41, max(0, xs.min() - 40):xs.max() + 41] = True
            real_cube = win & (real > 0) & (bare[k] > 0) & (real < bare[k] - CUBE_STEP) & ~((sim > 0) & (sim < 0.3))
            real_cube = cv2.morphologyEx(real_cube.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
            if real_cube.sum() > 50:
                iou = (sim_cube & real_cube).sum() / (sim_cube | real_cube).sum()
                yr, xr = np.nonzero(real_cube)
                off = (float(xr.mean() - xs.mean()), float(yr.mean() - ys.mean()))
                r["cube_outline"] = {"iou": round(float(iou), 3), "centre_offset_px": [round(off[0], 1), round(off[1], 1)],
                                     "sim_px": int(sim_cube.sum()), "real_px": int(real_cube.sum())}
        report["views"][v["name"]] = r
        t, cb, o = r["table"], r["cube"], r.get("cube_outline")
        ts = f"{t['median_mm']:+6.1f} ({t['p10_mm']:+6.1f} .. {t['p90_mm']:+6.1f})" if "median_mm" in t else "-"
        cs = f"{cb['median_mm']:+6.1f}" if "median_mm" in cb else "-"
        os_ = f"{o['iou']:.2f}        ({o['centre_offset_px'][0]:+5.1f}, {o['centre_offset_px'][1]:+5.1f})" if o else "-"
        print(f"{v['name']:12s} {ts:38s} {cs:16s} {os_}", flush=True)

        sim_rgb = rgb[k].astype(np.uint8)
        blend = (0.5 * real_rgb + 0.5 * sim_rgb).astype(np.uint8)
        near = cam_model.min_depth
        rows = [np.hstack([label(real_rgb, "real"), label(sim_rgb, "sim"), label(blend, "blend")]),
                np.hstack([label(depth_vis(real, near), "real depth"), label(depth_vis(sim_seen, near), "sim depth"),
                           label(diff_vis(diff), "real - sim, +-2 cm")])]
        Image.fromarray(np.vstack(rows)).save(args.out / f"{v['name']}.png")
        Image.fromarray(sim_rgb).save(args.out / f"{v['name']}_sim_rgb.png")
        Image.fromarray(np.clip(np.round(sim * 1000), 0, 65535).astype(np.uint16)).save(args.out / f"{v['name']}_sim_depth.png")

    tables = [r["table"]["median_mm"] for r in report["views"].values() if "median_mm" in r["table"]]
    report["summary"] = {"table_median_mm": [min(tables), max(tables)],
                         "cube_iou": [r["cube_outline"]["iou"] for r in report["views"].values() if "cube_outline" in r]}
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
