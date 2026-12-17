"""Pick and lift in Isaac Sim: the expert (cuRobo MPC, base held still) picks the cube and lifts it 30 cm, in N sub-envs
at once (``collect.parallel`` with the ``pick_lift`` task). Nothing is recorded to a dataset; this is for looking.
``--task approach_pick``: the base first drives up to the table from about a metre away. ``--task approach_stack``:
then it puts the green cube on a red one.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_lift_demo.py --headless --envs 8 --episodes 16
    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_lift_demo.py --headless --task approach_pick   # -> logs/approach_pick/

Writes to ``logs/pick_lift/``:
* ``episode_seed<k>.mp4`` for the episodes of sub-env 0 (``--videos`` of them): side view | wrist RGB | wrist depth
  as the D435i would give it (black: no depth, closer than its ``min_depth`` or farther than ``max_depth``), the wrist
  images scaled up without smoothing;
* ``starts.png``: the first wrist image of every episode (is the cube in view?).
Prints each episode's outcome, how far the cube was lifted and how far the base moved (pick_lift: it should not;
approach_pick: how far from the stop pose it ended, its gap to the table, and its fastest planned twist).
"""

import argparse
import itertools
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--envs", type=int, default=8)
parser.add_argument("--episodes", type=int, default=16)
parser.add_argument("--servers", type=int, default=2)
parser.add_argument("--seed", type=int, default=0, help="first seed")
parser.add_argument("--videos", type=int, default=3, help="episodes of sub-env 0 to film")
parser.add_argument("--task", default="pick_lift", choices=["pick_lift", "approach_pick", "approach_stack"])
parser.add_argument("--out", type=Path, default=None, help="default logs/<task>")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il.collect import tasks  # noqa: E402
from steve_il.collect.parallel import EXPERT, SETTLE, ParallelExpertRunner  # noqa: E402
import importlib  # noqa: E402

from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.envs.pick_place_env_cfg import WRIST_CAM, with_wrist_camera  # noqa: E402
from steve_il.planning.client import ExpertPool  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402

CAM = wcam.D435I
SCALE = 4


def wrist_images(env, i: int) -> tuple[np.ndarray, np.ndarray]:
    """Wrist RGB [H, W, 3] uint8 and depth [H, W] metres (0: no depth, as the D435i: outside its range)."""
    d = env.scene[WRIST_CAM].data.output
    rgb = d["rgb"][i, ..., :3].cpu().numpy().astype(np.uint8)
    depth = d["distance_to_image_plane"][i, ..., 0].cpu().numpy()
    depth = np.where(np.isfinite(depth) & (depth >= CAM.min_depth) & (depth <= CAM.max_depth), depth, 0.0)
    return rgb, depth


def panel(env, i: int, caption: str) -> np.ndarray:
    rgb, depth = wrist_images(env, i)
    d = cv2.applyColorMap((np.clip(depth / CAM.max_depth, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    d[depth == 0] = 0
    wrist = np.concatenate([rgb, d], axis=0)
    wrist = cv2.resize(wrist, None, fx=SCALE / 2, fy=SCALE / 2, interpolation=cv2.INTER_NEAREST)
    side = env.scene["video_side"].data.output["rgb"][i, ..., :3].cpu().numpy().astype(np.uint8)
    h = max(side.shape[0], wrist.shape[0])
    pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)))  # noqa: E731
    frame = np.ascontiguousarray(np.concatenate([pad(side), pad(wrist)], axis=1))
    for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(frame, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
    return frame


def main() -> int:
    import imageio

    args.out = args.out or Path(__file__).resolve().parents[1] / "logs" / args.task
    args.out.mkdir(parents=True, exist_ok=True)
    task = tasks.get(args.task)
    env_module = importlib.import_module(task.env_cfg_name.split(":")[0])
    cfg = with_wrist_camera(env_module.with_video_cameras(task.env_cfg()), camera=CAM)
    cfg.scene.num_envs = args.envs
    env = ManagerBasedRLEnv(cfg)
    env_module.place_video_cameras(env)
    seeds = itertools.count(args.seed)
    left = [args.episodes]

    def next_seed():
        if left[0] <= 0:
            return None
        left[0] -= 1
        return next(seeds)

    base_ids = env.scene["robot"].find_joints(list(n.BASE_PLANAR_JOINTS), preserve_order=True)[0]
    results, starts, writer, filmed = [], [], None, 0
    with ExpertPool(args.envs, args.servers, client_cls=task.client_cls()) as pool:
        runner = ParallelExpertRunner(env, pool, next_seed, task=task)
        while runner.active:
            for i, s in enumerate(runner.slots):  # the expert starts in this step: the start image
                if s is not None and s.stage == SETTLE and s.steps_left <= 0:
                    starts.append((s.seed, wrist_images(env, i)[0]))
            s0 = runner.slots[0]
            if writer is None and s0 is not None and s0.stage == EXPERT and filmed < args.videos:
                writer = imageio.get_writer(args.out / f"episode_seed{s0.seed:04d}.mp4", fps=30, macro_block_size=1)
                filmed += 1
            if writer is not None and s0 is not None:
                writer.append_data(panel(env, 0, f"seed {s0.seed}  {s0.phase}  t {s0.t:.1f} s"))
            for r in runner.step():
                if r["env"] == 0 and writer is not None:
                    writer.close()
                    writer = None
                sc = r["scenario"]
                base = r["final"]["state/joint_pos"][base_ids]
                if args.task in ("approach_pick", "approach_stack"):
                    # how far from the stop pose, and the footprint's gap to the table edge
                    moved = float(np.hypot(*(base[:2] - np.array(sc.stop[:2]))))
                    gap = -float(base[0]) - pls.base_front_reach(float(base[2]))
                    extra = f"base {1000 * moved:4.1f} mm from the stop, gap to the table {100 * gap:4.1f} cm"
                    if args.task == "approach_stack":
                        extra += (f", on the red cube {1000 * r['stack_err']:4.1f} mm / "
                                  f"{np.degrees(r['stack_yaw_err']):4.1f} deg off, height {1000 * r['stack_height_err']:+5.1f} mm, "
                                  f"red cube moved {1000 * r['target_moved']:4.1f} mm")
                else:
                    moved = float(np.hypot(*(base[:2] - np.array(sc.base_start[:2]))))
                    extra = f"base moved {1000 * moved:4.1f} mm"
                results.append(dict(r, base_moved=moved))
                print(f"seed {r['seed']:3d} {r['status']:8s} ended in {r['phase']:8s} after {r['time']:4.1f} s, cube "
                      f"lifted {100 * (r.get('lifted') or 0):5.1f} cm, {extra}, table top {sc.table_top_z:.3f} m",
                      flush=True)
    if writer is not None:
        writer.close()

    ok = [r for r in results if r["status"] == "success"]
    print(f"\n{len(ok)}/{len(results)} successful; episode length {np.median([r['time'] for r in results]):.1f} s "
          f"(median); base {'moved' if args.task == 'pick_lift' else 'off the stop'} at most "
          f"{1000 * max(r['base_moved'] for r in results):.1f} mm", flush=True)
    starts.sort(key=lambda x: x[0])
    tiles = []
    for seed, img in starts:
        t = np.ascontiguousarray(cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        cv2.putText(t, str(seed), (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 8)
    sheet = np.concatenate([np.concatenate(tiles[k: k + 8], axis=1) for k in range(0, len(tiles), 8)], axis=0)
    cv2.imwrite(str(args.out / "starts.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"wrote {args.out}/starts.png and {filmed} videos", flush=True)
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
        os._exit(code)
