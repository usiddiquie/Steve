"""Render pass: the wrist RGB-D images of every recorded expert episode, at 10 Hz (``collect.dataset``).

    OMNI_KIT_ACCEPT_EULA=YES python scripts/render_dataset.py --headless                    # data/pick_place_v1
    OMNI_KIT_ACCEPT_EULA=YES python scripts/render_dataset.py --headless --check --limit 4  # render twice, compare
    OMNI_KIT_ACCEPT_EULA=YES python scripts/render_dataset.py --headless --data data/pick_lift_v1  # the real D435i

The task comes from the dataset's meta.json: pick_place with the D405-like 128 x 128 camera, pick_lift and
approach_pick with the real robot's D435i (``wrist_camera.D435I``, 128 x 96) and each episode's table where it was
(its recorded pose). approach_pick also gets the true masks of the table and the cube at every kept row
(``render/wrist_mask``, uint8: 0 nothing, ``MASK_TABLE``, ``MASK_CUBE``; the renderer's instance segmentation, in the
same renders), the policy's input in place of the RGB. approach_stack: the same with the red cube (``MASK_TARGET``),
replayed from ``state/target_pose``. approach_pick_side: also the tower camera's masks and depth
(``render/tower_mask``, ``render/tower_depth_mm``, ``tower_camera.ZED``: 256 x 144), in the same renders.

No physics: N sub-envs each take an episode. Each iteration puts every sub-env into the recorded state of its next
row: all robot joints and the cube. Then it renders once and reads the wrist camera. Every row of the 30 Hz
recording is rendered and rows ``0, 3, 6, ...`` are kept (10 Hz). The RTX renderer accumulates lighting over frames
(an image differs a little from a second render of the same state: mean ~2 of 255, a few pixels up to ~90, whatever
the anti-aliasing mode), so the images get the same frame history as in a live env, which renders once per control
step; a new episode holds its first state for ``SETTLE_RENDERS`` frames first, as the live env settles. The images go
into the episode file (``render/``); episodes that have them are skipped, so the pass can be stopped and started
again, and run after the dataset has been extended.

``--check`` renders every row a second time and compares: the depth must be the same (an image that showed an
earlier state, a lag, would differ); the RGB difference is the renderer's accumulation, reported.
``--video K``: MP4s of the first K episodes rendered (wrist RGB | depth 0-2 m [| approach_pick: table
mask blue, cube mask green, approach_stack: red cube mask red], 10 fps) in logs/videos/.

cabinet_full: as open_door, the tower camera's masks with the whole cabinet at once (``render/tower_mask_cabinet``), and only
the kept rows rendered (masks and depth do not accumulate; its RGB is only for looking).

``--gt-mask``: instead, the cube's true mask in episodes that have images: the renderer's instance segmentation at
the kept rows only (no settling: segmentation and depth do not accumulate over frames) -> ``render/wrist_mask_gt``
(``collect.dataset.add_render_arrays``), to measure the detector + SAM 2 masks against. The depth is rendered again
alongside and compared with the stored depth: the replayed states must give the same images (they do, but for
1-4 pixels per frame on silhouette edges).
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "pick_place_v1")
parser.add_argument("--envs", type=int, default=32, help="sub-envs rendering at once")
parser.add_argument("--limit", type=int, default=None, help="render at most this many episodes")
parser.add_argument("--check", action="store_true", help="render every row twice and compare")
parser.add_argument("--no-tiled", action="store_true", help="one render product per camera (slow; for comparison)")
parser.add_argument("--video", type=int, default=0, help="MP4s of the first K episodes rendered")
parser.add_argument("--gt-mask", action="store_true", help="render the cube's true masks (see above)")
parser.add_argument("--cabinet-mask", action="store_true",
                    help="open_door, shelf_pick, already rendered: add the tower camera's masks with the whole cabinet\n"
                    "(render/tower_mask_cabinet), kept rows only as --gt-mask, compared with the stored masks and depth")
parser.add_argument("--fast", action="store_true",
                    help="open_door, shelf_pick: as cabinet_full, only the kept rows, the tower masks with the whole cabinet at once")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il import PROJECT_ROOT  # noqa: E402
from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.envs.pick_place_env_cfg import WRIST_CAM, PickPlaceEnvCfg, with_wrist_camera  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402

TASK = json.loads((args.data / ds.META).read_text()).get("task", "pick_place")
FULL = TASK == "cabinet_full"  # labels with the whole cabinet at once, only the kept rows rendered (nobody needs its RGB)
FAST = FULL or args.fast
CABINET = FULL or TASK in ("open_door", "shelf_pick", "close_door")  # labels: the box MASK_CUBE, the red handle MASK_TARGET; the doors replayed
TOWER = TASK == "approach_pick_side" or CABINET  # also the tower camera: render/tower_mask, render/tower_depth_mm
MASKS = CABINET or TASK in ("approach_pick", "approach_pick_side", "approach_stack")  # table and cube (and target) masks in the main pass
if args.cabinet_mask and (FULL or not CABINET) or args.fast and not CABINET:
    raise SystemExit("--cabinet-mask and --fast are for open_door and shelf_pick")
TARGET = TASK == "approach_stack"  # the red cube, replayed from state/target_pose
if CABINET or TASK in ("pick_lift", "approach_pick", "approach_pick_side", "approach_stack"):
    if TASK == "pick_lift":
        from steve_il.envs.pick_lift_env_cfg import PickLiftEnvCfg as EnvCfg  # noqa: E402
    elif TASK == "approach_pick":
        from steve_il.envs.approach_pick_env_cfg import ApproachPickEnvCfg as EnvCfg  # noqa: E402
    elif CABINET:
        from steve_il.envs.approach_pick_side_env_cfg import TOWER_CAM  # noqa: E402
        from steve_il.envs.cabinet_env_cfg import own_labels, place_doors, tower_image, with_tower_camera  # noqa: E402
        from steve_il.envs.cabinet_env_cfg import CabinetEnvCfg as EnvCfg  # noqa: E402
        from steve_il.robots import tower_camera as tcam  # noqa: E402
    elif TOWER:
        from steve_il.envs.approach_pick_side_env_cfg import TOWER_CAM, own_labels, with_tower_camera  # noqa: E402
        from steve_il.envs.approach_pick_side_env_cfg import ApproachPickSideEnvCfg as EnvCfg  # noqa: E402
        from steve_il.robots import tower_camera as tcam  # noqa: E402
    else:
        from steve_il.envs.approach_stack_env_cfg import ApproachStackEnvCfg as EnvCfg  # noqa: E402

    CAM_MODEL = wcam.D435I
    H, W = CAM_MODEL.height, CAM_MODEL.width
else:
    CAM_MODEL, EnvCfg, H, W = None, PickPlaceEnvCfg, wcam.HEIGHT, wcam.WIDTH

MASK_COLORS = np.zeros((256, 3), np.uint8)  # --video mask panel: label -> RGB
MASK_COLORS[ds.MASK_TABLE], MASK_COLORS[ds.MASK_CUBE] = (90, 90, 200), (60, 220, 60)
MASK_COLORS[ds.MASK_TARGET] = (230, 50, 40)
SETTLE_RENDERS = 15  # frames of the first state before an episode's row 0 (0.5 s at 30 Hz)
SEG = "instance_id_segmentation_fast"
CAMERA = ({"width": wcam.WIDTH, "height": wcam.HEIGHT, "hfov_deg": wcam.HFOV_DEG, "mount_link": wcam.MOUNT_LINK,
           "mount_pos": list(wcam.MOUNT_POS), "look_at": list(wcam.LOOK_AT), "clip": list(wcam.CLIP),
           "depth": "distance to the image plane, uint16 mm, 0 = no hit"} if CAM_MODEL is None else
          {"model": CAM_MODEL.name, "width": W, "height": H, "fx": CAM_MODEL.fx, "fy": CAM_MODEL.fy,
           "cx": CAM_MODEL.cx, "cy": CAM_MODEL.cy, "mount_link": wcam.MOUNT_LINK,
           "mount_pos": list(CAM_MODEL.mount_pos), "mount_wxyz": list(CAM_MODEL.mount_wxyz), "clip": list(CAM_MODEL.clip),
           "depth": "distance to the image plane, uint16 mm, 0 = no hit"})
if TOWER:
    ZED = tcam.cabinet_camera(TASK) if CABINET else tcam.ZED
    TH, TW = ZED.height, ZED.width
    CAMERA = {**CAMERA, "tower": {"model": ZED.name, "width": TW, "height": TH, "fx": ZED.fx, "fy": ZED.fy,
                                  "cx": ZED.cx, "cy": ZED.cy, "mount_link": tcam.MOUNT_LINK,
                                  "mount_pos": list(ZED.mount_pos), "mount_wxyz": list(ZED.mount_wxyz)}}


class Job:
    """One episode being rendered."""

    def __init__(self, path: Path, gt_mask: bool = False):
        self.path, self.gt_mask = path, gt_mask
        with h5py.File(path, "r") as f:
            self.n_rows = len(f["t"])
            self.rows = ds.render_rows(self.n_rows)
            self.joint_pos = f["state/joint_pos"][()]
            self.cube_pose = f["state/cube_pose"][()]
            self.target_pose = f["state/target_pose"][()] if TARGET else None
            self.table_pose = f["obs/privileged/table_pose"][0] if "obs/privileged/table_pose" in f else None
            self.door = f["obs/privileged/door_pos"][:, 0] if CABINET else None
            self.t = f["t"][()][self.rows]
            self.phase = f["expert/phase"][()][self.rows]
            self.seed = int(f.attrs["seed"])
            self.depth_stored = f["render/wrist_depth_mm"][()] if gt_mask else None
            self.tower_stored = (f["render/tower_mask"][()], f["render/tower_depth_mm"][()]) if args.cabinet_mask else None
        # row being rendered (negative: settling on row 0); --gt-mask: only the kept rows, no settling
        self.k, self.step = (0, ds.RENDER_PERIOD) if gt_mask or args.cabinet_mask or FAST else (-SETTLE_RENDERS, 1)
        self.rgb = np.zeros((len(self.rows), H, W, 3), np.uint8)
        self.depth = np.zeros((len(self.rows), H, W), np.uint16)
        self.mask = np.zeros((len(self.rows), H, W), np.uint8)
        if TOWER:
            self.tower_depth = np.zeros((len(self.rows), TH, TW), np.uint16)
            self.tower_mask = np.zeros((len(self.rows), TH, TW), np.uint8)
            self.tower_rgb = np.zeros((len(self.rows), TH, TW, 3), np.uint8) if args.video else None


def write_video(job: Job, phases: list[str]) -> Path:
    import cv2
    import imageio

    out = PROJECT_ROOT / "logs" / "videos" / f"render_seed{job.seed:06d}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = 4
    with imageio.get_writer(out, fps=10, macro_block_size=1) as w:
        for k in range(len(job.rows)):
            depth = ds.depth_from_mm(job.depth[k], no_hit=wcam.DEPTH_MAX).clip(0, wcam.DEPTH_MAX)
            depth = cv2.applyColorMap((depth / wcam.DEPTH_MAX * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
            panels = [job.rgb[k], depth]
            if MASKS:  # the policy's view: table and cube masks
                panels.append(MASK_COLORS[job.mask[k]])
            if TOWER:  # the tower camera's picture and masks above, as wide as the wrist camera's panels
                top = np.concatenate([job.tower_rgb[k], MASK_COLORS[job.tower_mask[k]]], axis=1)
                bottom = np.concatenate([*panels, np.zeros_like(panels[0])], axis=1)
                img = np.concatenate([top, bottom], axis=0)
            else:
                img = np.concatenate(panels, axis=1)
            img = np.ascontiguousarray(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))
            text = f"seed {job.seed}  t={job.t[k]:5.2f}s  {phases[job.phase[k]]}"
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
            w.append_data(img)
    return out


def main() -> int:
    root = args.data
    meta = json.loads((root / ds.META).read_text())
    render_meta = {"period": ds.RENDER_PERIOD, "every_row_rendered": not FAST, "settle_renders": 0 if FAST else SETTLE_RENDERS,
                   "camera": {**CAMERA, "tiled": not args.no_tiled}}
    if (root / ds.RENDER).exists():
        if json.loads((root / ds.RENDER).read_text()) != json.loads(json.dumps(render_meta)):
            raise SystemExit(f"{root / ds.RENDER} has other camera settings; render into a copy of the dataset")
    elif args.gt_mask or args.cabinet_mask:
        raise SystemExit(f"{root} has no images yet: render them first")
    else:
        (root / ds.RENDER).write_text(json.dumps(render_meta, indent=1))
    episodes = sorted((root / "episodes").glob("seed_*.h5"))
    if args.gt_mask:
        todo = [p for p in episodes if ds.is_rendered(p) and not ds.has_render_array(p, "wrist_mask_gt")]
    elif args.cabinet_mask:
        todo = [p for p in episodes if ds.is_rendered(p) and not ds.has_render_array(p, ds.TOWER_CABINET)]
    else:  # (a crash between writing the images and the masks leaves an episode without masks: render it again)
        todo = [p for p in episodes if not ds.is_rendered(p) or (MASKS and not ds.has_render_array(p, ds.MASK))]
    total = len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{root}: {total} episodes to render, doing {len(todo)}", flush=True)
    if not todo:
        return 0

    data_types = (*wcam.DATA_TYPES, SEG) if args.gt_mask or MASKS else wcam.DATA_TYPES
    cfg = with_wrist_camera(EnvCfg(), tiled=not args.no_tiled, data_types=data_types, camera=CAM_MODEL)
    if TOWER:
        cfg = with_tower_camera(cfg, tiled=not args.no_tiled, data_types=data_types, **({"camera": ZED} if CABINET else {}))
    cfg.scene.num_envs = min(args.envs, len(todo))
    env = ManagerBasedRLEnv(cfg)
    env.reset()
    robot, cube, cam = env.scene["robot"], env.scene["cube"], env.scene[WRIST_CAM]
    tower = env.scene[TOWER_CAM] if TOWER else None
    if list(robot.joint_names) != meta["joint_names"]:
        raise SystemExit("the robot's joints differ from the dataset's (meta.json)")
    n, dev = env.num_envs, env.device
    origins = env.scene.env_origins

    def cube_mask(ids: list[int]) -> np.ndarray:
        """The cube's pixels: instance ids whose prim lies under an env's ``cube``."""
        labels = cam.data.info[SEG]["idToLabels"]
        cube_ids = [int(i) for i, path in labels.items() if "/cube" in str(path).lower()]
        seg = cam.data.output[SEG][ids, ..., 0]
        return torch.isin(seg, torch.tensor(cube_ids, dtype=seg.dtype, device=seg.device)).cpu().numpy()

    def scene_labels(ids: list[int], cam=cam) -> np.ndarray:
        """Per pixel: ds.MASK_TABLE where the table is, ds.MASK_CUBE where the cube is, else 0 (uint8)."""
        if TOWER:  # only the sub-env's own table and cube
            kw = {"cabinet": True} if (args.cabinet_mask or FAST) and cam is tower else {}
            return own_labels(cam, SEG, ids, **kw).cpu().numpy()
        labels = cam.data.info[SEG]["idToLabels"]
        seg = cam.data.output[SEG][ids, ..., 0]
        out = torch.zeros(seg.shape, dtype=torch.uint8, device=seg.device)
        for name, value in (("/table", ds.MASK_TABLE), ("/cube", ds.MASK_CUBE), ("/target", ds.MASK_TARGET)):
            inst = [int(i) for i, path in labels.items() if name in str(path).lower()]
            out[torch.isin(seg, torch.tensor(inst, dtype=seg.dtype, device=seg.device))] = value
        return out.cpu().numpy()

    table = env.scene["table"] if CAM_MODEL is not None and not CABINET else None
    target = env.scene["target"] if TARGET else None

    def render(ids: list[int], q: np.ndarray, pose: np.ndarray, target_pose=None) -> tuple[np.ndarray, np.ndarray]:
        env_ids = torch.tensor(ids, dtype=torch.long, device=dev)
        if table is not None:  # kinematic, per episode: where it stood
            tp = torch.as_tensor(np.stack([slots[i].table_pose for i in ids]), dtype=torch.float32, device=dev)
            tp[:, :3] += origins[env_ids]
            table.write_root_pose_to_sim(tp, env_ids=env_ids)
        if CABINET:
            place_doors(env, env_ids, [float(slots[i].door[max(slots[i].k, 0)]) for i in ids])
        q = torch.as_tensor(q, dtype=torch.float32, device=dev)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        pose = torch.as_tensor(pose, dtype=torch.float32, device=dev).clone()
        pose[:, :3] += origins[env_ids]
        cube.write_root_pose_to_sim(pose, env_ids=env_ids)
        cube.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=env_ids)
        if target is not None:
            tp = torch.as_tensor(target_pose, dtype=torch.float32, device=dev).clone()
            tp[:, :3] += origins[env_ids]
            target.write_root_pose_to_sim(tp, env_ids=env_ids)
            target.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=env_ids)
        env.sim.render()
        cam.update(0.0, force_recompute=True)
        if TOWER:
            tower.update(0.0, force_recompute=True)
        out = cam.data.output
        return (out["rgb"][env_ids, ..., :3].cpu().numpy(),
                out["distance_to_image_plane"][env_ids, ..., 0].cpu().numpy())

    queue = list(todo)
    slots: list[Job | None] = [None] * n
    done, frames, videos = 0, 0, []  # frames: images rendered (all rows, all sub-envs)
    diffs = {"rgb": [], "depth": []}
    gt_depth_off, gt_hit_diff, gt_area = [], [], []  # --gt-mask: per episode
    cab_off = []  # --cabinet-mask: per episode, the worst frame's pixels with another label, and another depth, than stored
    start = time.perf_counter()
    t_load = t_render = t_write = 0.0
    while True:
        t0 = time.perf_counter()
        for i in range(n):
            if slots[i] is None and queue:
                slots[i] = Job(queue.pop(0), gt_mask=args.gt_mask)
        t_load += time.perf_counter() - t0
        ids = [i for i in range(n) if slots[i] is not None]
        if not ids:
            break
        q = np.stack([slots[i].joint_pos[max(slots[i].k, 0)] for i in ids])
        pose = np.stack([slots[i].cube_pose[max(slots[i].k, 0)] for i in ids])
        tpose = np.stack([slots[i].target_pose[max(slots[i].k, 0)] for i in ids]) if TARGET else None
        t0 = time.perf_counter()
        rgb, depth = render(ids, q, pose, tpose)
        mask = cube_mask(ids) if args.gt_mask else scene_labels(ids) if MASKS else None
        tower_out = None
        if TOWER and not args.gt_mask:
            if CABINET:  # rendered larger, the camera's own picture cut out
                x0, y0 = tcam.centred(ZED)[1]
                cut = (slice(None), slice(y0, y0 + TH), slice(x0, x0 + TW))
                o = {k: tower_image(env, k, ZED) for k in ("distance_to_image_plane", "rgb")}
            else:
                o, cut = tower.data.output, slice(None)
            tower_out = (o["distance_to_image_plane"][ids, ..., 0].cpu().numpy(), scene_labels(ids, tower)[cut],
                         o["rgb"][ids, ..., :3].cpu().numpy())
        if args.check:
            rgb2, depth2 = render(ids, q, pose, tpose)
            diffs["rgb"].append(np.abs(rgb.astype(int) - rgb2).max(axis=(1, 2, 3)))
            both = np.isfinite(depth) & np.isfinite(depth2)
            diffs["depth"].append(np.where(both, np.abs(depth - depth2), 0).max(axis=(1, 2)))
        t_render += time.perf_counter() - t0
        frames += len(ids)
        for j, i in enumerate(ids):
            job = slots[i]
            if job.k >= 0 and job.k % ds.RENDER_PERIOD == 0:
                kept = job.k // ds.RENDER_PERIOD
                job.rgb[kept], job.depth[kept] = rgb[j], ds.depth_to_mm(depth[j])
                if job.gt_mask or MASKS:
                    job.mask[kept] = mask[j]
                if tower_out is not None:
                    job.tower_depth[kept], job.tower_mask[kept] = ds.depth_to_mm(tower_out[0][j]), tower_out[1][j]
                    if job.tower_rgb is not None:
                        job.tower_rgb[kept] = tower_out[2][j]
            job.k += job.step
            if job.k >= job.n_rows:
                t0 = time.perf_counter()
                if job.gt_mask:
                    both = (job.depth > 0) & (job.depth_stored > 0)
                    off = (np.where(both, np.abs(job.depth.astype(int) - job.depth_stored), 0) > 5).sum(axis=(1, 2))
                    gt_depth_off.append(int(off.max()))
                    gt_hit_diff.append(int(((job.depth > 0) != (job.depth_stored > 0)).sum()))
                    gt_area.append(job.mask.sum(axis=(1, 2)))
                    ds.add_render_arrays(job.path, {"wrist_mask_gt": job.mask},
                                         attrs={"source": f"renderer {SEG}, prims under */cube"})
                elif args.cabinet_mask:
                    old, was = job.tower_stored
                    new = np.where(job.tower_mask == ds.MASK_TABLE, 0, job.tower_mask)
                    cab_off.append((int((new != old).sum((1, 2)).max()),
                                    int((np.abs(job.tower_depth.astype(int) - was) > 5).sum((1, 2)).max()),
                                    float((job.tower_mask == ds.MASK_TABLE).mean())))
                    ds.add_render_arrays(job.path, {ds.TOWER_CABINET: job.tower_mask}, attrs={
                        "source": f"renderer {SEG}: {ds.MASK_TABLE} */cabinet, {ds.MASK_CUBE} */cube, {ds.MASK_TARGET} its red handle"})
                else:
                    ds.write_render(job.path, job.rows, job.rgb, job.depth, extra={
                        ds.TOWER_CABINET if FAST else ds.TOWER_MASK: job.tower_mask, ds.TOWER_DEPTH: job.tower_depth} if TOWER else None)
                    if MASKS:
                        ds.add_render_arrays(job.path, {ds.MASK: job.mask}, attrs={
                            "source": f"renderer {SEG}: {ds.MASK_TABLE} prims under */table, {ds.MASK_CUBE} */cube"
                                      + (f", {ds.MASK_TARGET} */target" if TARGET else "")})
                if len(videos) < args.video and not job.gt_mask:
                    videos.append(write_video(job, meta["phases"]))
                t_write += time.perf_counter() - t0
                done += 1
                slots[i] = None
                if done % 20 == 0 or done == len(todo):
                    wall = time.perf_counter() - start
                    print(f"  {done}/{len(todo)} episodes, {frames / wall:.0f} frames/s", flush=True)
    wall = time.perf_counter() - start
    print(f"\ndone: {done} episodes, {frames} frames in {wall:.0f} s ({frames / wall:.0f} frames/s; render "
          f"{t_render:.0f} s, load {t_load:.0f} s, write {t_write:.0f} s) with {n} sub-envs", flush=True)
    if args.check:
        rgb_d, depth_d = np.concatenate(diffs["rgb"]), np.concatenate(diffs["depth"])
        print(f"check, first vs second render of the same state: RGB max abs difference: median {np.median(rgb_d):.0f}, "
              f"max {rgb_d.max():.0f} (of 255), {np.mean(rgb_d > 0):.1%} of frames differ; depth max difference: "
              f"median {np.median(depth_d) * 1000:.1f} mm, max {depth_d.max() * 1000:.1f} mm", flush=True)
    if args.gt_mask:
        area = np.concatenate(gt_area)
        print(f"gt masks: cube in {np.mean(area > 0):.1%} of frames, area median {np.median(area[area > 0]):.0f} px; "
              f"depth vs stored: at most {max(gt_depth_off)} pixels per frame > 5 mm off (silhouette edges), "
              f"pixels hit in one and not the other: max {max(gt_hit_diff)} per episode", flush=True)
    if args.cabinet_mask:
        off = np.array(cab_off)
        print(f"cabinet masks: {off[:, 2].mean():.0%} of the pixels; against the stored ones at most {off[:, 0].max():.0f} pixels of a frame "
              f"have another label (median {np.median(off[:, 0]):.0f}), {off[:, 1].max():.0f} a depth > 5 mm off (median "
              f"{np.median(off[:, 1]):.0f})", flush=True)
    for v in videos:
        print(f"video: {v}", flush=True)
    sizes = [p.stat().st_size for p in (root / "episodes").glob("seed_*.h5")]
    print(f"episode files: {len(sizes)}, {sum(sizes) / 2**20:.0f} MiB in all, {np.mean(sizes) / 2**20:.1f} MiB each",
          flush=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # Kit's close() can hang
