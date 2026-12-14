"""Look at the cube masks (``segment_dataset.py``) next to the true ones (``render_dataset.py --gt-mask``).

    python scripts/show_masks.py                       # 8 random episodes + two image grids -> logs/masks/
    python scripts/show_masks.py --seeds 767 147       # these episodes
    xdg-open logs/masks/                               # look

Videos (one per episode, 10 fps): wrist RGB | RGB with the tracker's mask (magenta) and the true mask's outline
(yellow) | depth (black 0, white ``--depth-max`` and beyond) with the tracker's mask (magenta), roughly what the
depth + mask policy will see. The header: seed, frame, expert phase, tracker state, IoU with the true mask.

Image grids (the same three panels per frame): ``sheet_random.png``, random frames with the cube in view;
``sheet_worst.png``, the frames with the lowest IoU (or a mask with no cube in view, or the cube in view without
a mask after the first mask), the ones to check first.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--data", type=Path, default=ROOT / "data" / "pick_place_v1")
parser.add_argument("--out", type=Path, default=ROOT / "logs" / "masks")
parser.add_argument("--seeds", type=int, nargs="*", default=None, help="episodes for videos (else --random)")
parser.add_argument("--random", type=int, default=8, help="random episodes for videos")
parser.add_argument("--sheet", type=int, default=48, help="frames per image grid (0: no grids)")
parser.add_argument("--min-area", type=int, default=20, help="[px] true mask this big: the cube is in view")
parser.add_argument("--depth-max", type=float, default=1.5, help="[m] depth shown white")
parser.add_argument("--scale", type=int, default=3)
parser.add_argument("--rng", type=int, default=0)
args = parser.parse_args()

STATES = {0: "searching", 1: "detected", 2: "tracked"}


def load(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        r = f["render"]
        return {"seed": int(f.attrs["seed"]), "rgb": r["wrist_rgb"][()], "depth": r["wrist_depth_mm"][()],
                "mask": r["wrist_mask"][()].astype(bool), "gt": r["wrist_mask_gt"][()].astype(bool),
                "state": r["wrist_mask_state"][()], "phase": f["expert/phase"][()][r["rows"][()]]}


def iou(m: np.ndarray, g: np.ndarray) -> np.ndarray:
    u = (m | g).sum(axis=(-2, -1))
    return np.where(u > 0, (m & g).sum(axis=(-2, -1)) / np.maximum(u, 1), 1.0)


def panels(ep: dict, k: int) -> np.ndarray:
    import cv2

    rgb, m, g = ep["rgb"][k], ep["mask"][k], ep["gt"][k]
    ov = rgb.copy()
    ov[m] = (0.5 * ov[m] + [127, 0, 127]).astype(np.uint8)
    g8 = g.astype(np.uint8)
    ov[(g8 - cv2.erode(g8, np.ones((3, 3), np.uint8))).astype(bool)] = (255, 255, 0)
    d = np.clip(ep["depth"][k] / 1000.0 / args.depth_max, 0, 1)
    dep = np.repeat((d * 255).astype(np.uint8)[..., None], 3, axis=-1)
    dep[m] = (0.4 * dep[m] + [153, 0, 153]).astype(np.uint8)
    img = np.concatenate([rgb, ov, dep], axis=1)
    return cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)


def label(img: np.ndarray, text: str, scale: float = 0.5) -> np.ndarray:
    import cv2

    img = np.ascontiguousarray(img)
    for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return img


def caption(ep: dict, k: int, phases: list[str]) -> str:
    view = ep["gt"][k].sum() >= args.min_area
    i = f"IoU {iou(ep['mask'][k], ep['gt'][k]):.2f}" if ep["mask"][k].any() and view else (
        "cube in view, no mask" if view else ("mask, no cube in view" if ep["mask"][k].any() else "no cube in view"))
    return f"seed {ep['seed']} f{k} {phases[ep['phase'][k]]} {STATES[int(ep['state'][k])]} {i}"


def write_video(ep: dict, phases: list[str]) -> Path:
    import imageio

    out = args.out / f"seed{ep['seed']:06d}.mp4"
    with imageio.get_writer(out, fps=10, macro_block_size=1) as w:
        for k in range(len(ep["rgb"])):
            w.append_data(label(panels(ep, k), caption(ep, k, phases)))
    return out


def write_sheet(items: list[tuple[dict, int]], phases: list[str], name: str, cols: int = 4) -> Path:
    import cv2

    tiles = [label(panels(ep, k), caption(ep, k, phases), 0.45) for ep, k in items]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    pad = lambda t: np.pad(t, ((2, 2), (2, 2), (0, 0)))  # noqa: E731
    rows = [np.concatenate([pad(t) for t in tiles[i: i + cols]], axis=1) for i in range(0, len(tiles), cols)]
    out = args.out / name
    cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR))
    return out


def main() -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    phases = json.loads((args.data / "meta.json").read_text())["phases"]
    paths = {int(p.stem.split("_")[1]): p for p in sorted((args.data / "episodes").glob("seed_*.h5"))}
    rng = np.random.default_rng(args.rng)
    seeds = args.seeds if args.seeds else sorted(rng.choice(sorted(paths), args.random, replace=False).tolist())
    for s in seeds:
        print(f"video: {write_video(load(paths[s]), phases)}", flush=True)
    if not args.sheet:
        return 0

    # random frames with the cube in view: one per episode from random episodes
    picks = []
    for s in rng.choice(sorted(paths), args.sheet, replace=False):
        ep = load(paths[int(s)])
        view = np.flatnonzero(ep["gt"].sum(axis=(1, 2)) >= args.min_area)
        if len(view):
            picks.append((ep, int(rng.choice(view))))
    print(f"grid: {write_sheet(picks, phases, 'sheet_random.png')}", flush=True)

    # the worst frames of the dataset (at most 2 per episode): low IoU, a mask with no cube, the cube lost
    worst = []  # (badness, seed, frame)
    for s, p in paths.items():
        ep = load(p)
        m, g = ep["mask"], ep["gt"]
        has, view = m.any(axis=(1, 2)), g.sum(axis=(1, 2)) >= args.min_area
        found = np.flatnonzero(has)
        bad = np.where(has & view, 1 - iou(m, g), 0.0)
        bad[has & ~g.any(axis=(1, 2))] = 2.0  # a mask with nothing there
        if len(found):
            bad[view & ~has & (np.arange(len(m)) > found[0])] = 1.5  # lost after the first mask
        for k in np.argsort(-bad)[:2]:
            if bad[k] > 0:
                worst.append((float(bad[k]), s, int(k)))
    worst = sorted(worst, reverse=True)[: args.sheet]
    print(f"grid: {write_sheet([(load(paths[s]), k) for _, s, k in worst], phases, 'sheet_worst.png')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
