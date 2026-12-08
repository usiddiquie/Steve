"""How good the detector + SAM 2 masks are: ``render/wrist_mask`` (``segment_dataset.py``) against the renderer's
true mask ``render/wrist_mask_gt`` (``render_dataset.py --gt-mask``), over the episodes that have both.

    python scripts/mask_report.py                  # data/pick_place_v1 -> printed, and masks_report.json

Per frame, with the cube "in view" when its true mask has at least ``--min-area`` pixels:
* IoU where both masks are there, overall and by expert phase (the grasp, with the fingers over the cube, is where
  tracking is hardest);
* missed: in view, no mask; split into "not found yet" (before the episode's first mask) and "lost" (after);
* wrong: a mask that does not overlap the true one (IoU < 0.1), or a mask with nothing in view;
* the delay from the cube coming into view to its first mask.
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
parser.add_argument("--min-area", type=int, default=20, help="[px] true mask this big: the cube is in view")
parser.add_argument("--policy-dt", type=float, default=0.1, help="[s] between rendered frames")
args = parser.parse_args()


def main() -> int:
    import h5py

    phases = json.loads((args.data / "meta.json").read_text())["phases"]
    iou_all, iou_phase = [], {p: [] for p in phases}
    n = {"frames": 0, "in_view": 0, "not_found_yet": 0, "lost": 0, "wrong": 0, "mask_nothing_in_view": 0}
    delays, never, episodes = [], 0, 0
    for path in sorted((args.data / "episodes").glob("seed_*.h5")):
        with h5py.File(path, "r") as f:
            if "render/wrist_mask" not in f or "render/wrist_mask_gt" not in f:
                continue
            m = f["render/wrist_mask"][()].astype(bool)
            gt = f["render/wrist_mask_gt"][()].astype(bool)
            phase = f["expert/phase"][()][f["render/rows"][()]]
        episodes += 1
        inter, union = (m & gt).sum(axis=(1, 2)), (m | gt).sum(axis=(1, 2))
        has, view = m.any(axis=(1, 2)), gt.sum(axis=(1, 2)) >= args.min_area
        found = np.flatnonzero(has)
        first = found[0] if len(found) else len(m)
        seen = np.flatnonzero(view)
        if len(seen) and first < len(m):
            delays.append((first - seen[0]) * args.policy_dt)
        elif len(seen):
            never += 1
        iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
        both = has & view
        iou_all.append(iou[both])
        for k in np.flatnonzero(both):
            iou_phase[phases[phase[k]]].append(iou[k])
        idx = np.arange(len(m))
        n["frames"] += len(m)
        n["in_view"] += int(view.sum())
        n["not_found_yet"] += int((view & ~has & (idx < first)).sum())
        n["lost"] += int((view & ~has & (idx > first)).sum())
        n["wrong"] += int((both & (iou < 0.1)).sum())
        n["mask_nothing_in_view"] += int((has & ~gt.any(axis=(1, 2))).sum())
    if not episodes:
        raise SystemExit("no episode has both masks")
    iou_all = np.concatenate(iou_all)
    report = {
        "episodes": episodes, "min_area": args.min_area, **n,
        "iou_mean": float(iou_all.mean()), "iou_p05": float(np.percentile(iou_all, 5)),
        "iou_by_phase": {p: {"frames": len(v), "mean": float(np.mean(v)), "p05": float(np.percentile(v, 5))}
                         for p, v in iou_phase.items() if v},
        "first_mask_delay_s": {"median": float(np.median(delays)), "p95": float(np.percentile(delays, 95)),
                               "max": float(np.max(delays))} if delays else None,
        "episodes_never_masked": never,
    }
    (args.data / "masks_report.json").write_text(json.dumps(report, indent=1))
    v = max(n["in_view"], 1)
    print(f"{episodes} episodes, {n['frames']} frames, cube in view in {n['in_view'] / n['frames']:.1%}")
    print(f"IoU (both masks there): mean {report['iou_mean']:.3f}, 5th percentile {report['iou_p05']:.3f}")
    for p, s in report["iou_by_phase"].items():
        print(f"  {p:10s} {s['frames']:7d} frames  IoU mean {s['mean']:.3f}  p05 {s['p05']:.3f}")
    print(f"in view without a mask: not found yet {n['not_found_yet'] / v:.1%}, lost {n['lost'] / v:.1%} of in-view "
          f"frames; wrong masks: {n['wrong']} frames (IoU < 0.1), {n['mask_nothing_in_view']} frames masked with "
          f"no cube in view")
    if delays:
        d = report["first_mask_delay_s"]
        print(f"first mask after the cube comes into view: median {d['median']:.1f} s, 95th percentile "
              f"{d['p95']:.1f} s, max {d['max']:.1f} s; never masked: {never} episodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
