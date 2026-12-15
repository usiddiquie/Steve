"""Mask pass: the cube's mask in every rendered wrist frame of the dataset, from Grounding DINO + SAM 2 on the wrist
RGB (``perception.tracker``), the way the real robot will make them.

    python scripts/segment_dataset.py                          # data/pick_place_v1, every episode without masks
    python scripts/segment_dataset.py --shard 0/3 &            # three processes sharing the GPU (~2.5x faster)
    python scripts/segment_dataset.py --limit 4 --video 4      # a few, with overlay videos in logs/videos/
    python scripts/segment_dataset.py --redo --seeds-file s.txt  # these episodes again (one seed per line)

No Isaac Sim. Each episode is tracked causally from its first frame, as a live run would be: the detector searches
until it finds the cube, SAM 2 tracks it from there, and a lost track goes back to searching. ``--batch`` episodes
are tracked side by side (one detector batch for those searching). Writes ``render/wrist_mask`` and
``render/wrist_mask_state`` into each episode file (``collect.dataset.add_render_arrays``) and the settings to
``masks.json``; episodes that have masks are skipped (``--redo``: done again), so the pass can be stopped and run again.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.collect.tasks import TASKS  # noqa: E402
from steve_il.perception import tracker as tr  # noqa: E402

MASKS = "masks.json"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--data", type=Path, default=ROOT / "data" / "pick_place_v1")
parser.add_argument("--batch", type=int, default=8, help="episodes tracked side by side")
parser.add_argument("--shard", default="0/1", help="k/n: this process does the episodes i with i %% n == k")
parser.add_argument("--limit", type=int, default=None, help="at most this many episodes (of this shard)")
parser.add_argument("--redo", action="store_true", help="also episodes that have masks")
parser.add_argument("--seeds-file", type=Path, default=None, help="only these episodes (one seed per line)")
parser.add_argument("--video", type=int, default=0, help="overlay MP4s of the first K episodes done")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()


class Job:
    def __init__(self, path: Path):
        import h5py

        self.path = path
        with h5py.File(path, "r") as f:
            self.rgb = f["render/wrist_rgb"][()]
            self.seed = int(f.attrs["seed"])
        self.k = 0
        self.mask = np.zeros(self.rgb.shape[:3], np.uint8)
        self.state = np.zeros(len(self.rgb), np.int8)

    @property
    def done(self) -> bool:
        return self.k == len(self.rgb)

    def stats(self) -> dict:
        s = self.state
        seen = np.flatnonzero(self.mask.any(axis=(1, 2)))
        return {"frames": len(s), "first_mask": int(seen[0]) if len(seen) else None,
                "with_mask": float(len(seen) / len(s)), "tracks": int((s == tr.DETECTED).sum())}


def write_meta(root: Path, cfg: tr.TrackerConfig) -> None:
    meta = {"tracker": cfg.to_dict(), "image": "render/wrist_rgb", "arrays": ["wrist_mask", "wrist_mask_state"],
            "states": {"searching": tr.SEARCHING, "detected": tr.DETECTED, "tracked": tr.TRACKED}}
    path = root / MASKS
    if path.exists() and json.loads(path.read_text()) != meta:
        if not args.redo:
            raise SystemExit(f"{path} has other settings; run with --redo to make every mask again")
    tmp = path.with_suffix(f".{args.shard.replace('/', '_')}.tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(path)


def write_video(job: Job) -> Path:
    import cv2
    import imageio

    out = ROOT / "logs" / "videos" / f"masks_seed{job.seed:06d}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    names = {tr.SEARCHING: "searching", tr.DETECTED: "detected", tr.TRACKED: "tracked"}
    with imageio.get_writer(out, fps=10, macro_block_size=1) as w:
        for k, (img, m) in enumerate(zip(job.rgb, job.mask.astype(bool))):
            ov = img.copy()
            ov[m] = (0.5 * ov[m] + [0, 127, 0]).astype(np.uint8)
            frame = np.ascontiguousarray(cv2.resize(np.concatenate([img, ov], 1), None, fx=4, fy=4,
                                                    interpolation=cv2.INTER_NEAREST))
            text = f"seed {job.seed}  frame {k}  {names[int(job.state[k])]}"
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(frame, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
            w.append_data(frame)
    return out


def main() -> int:
    k_shard, n_shard = (int(v) for v in args.shard.split("/"))
    meta_path = args.data / "meta.json"
    task = json.loads(meta_path.read_text()).get("task", "pick_place") if meta_path.exists() else "pick_place"
    cfg = tr.TrackerConfig(prompt=TASKS[task]().detector_prompt)  # the dataset's task's object
    paths = sorted((args.data / "episodes").glob("seed_*.h5"))
    if args.seeds_file is not None:
        seeds = {int(v) for v in args.seeds_file.read_text().split()}
        paths = [p for p in paths if int(p.stem.split("_")[1]) in seeds]
    paths = [p for i, p in enumerate(paths) if i % n_shard == k_shard]
    todo = [p for p in paths if ds.has_render_array(p, "wrist_rgb")
            and (args.redo or not ds.has_render_array(p, "wrist_mask"))]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{args.data} shard {args.shard}: {len(paths)} episodes, doing {len(todo)}", flush=True)
    if not todo:
        return 0
    write_meta(args.data, cfg)

    det, seg = tr.Detector(cfg, args.device), tr.Segmenter(cfg, args.device)
    trackers = [tr.ObjectTracker(det, seg, cfg) for _ in range(min(args.batch, len(todo)))]
    slots: list[Job | None] = [None] * len(trackers)
    queue, done, frames, stats, videos = list(todo), 0, 0, [], []
    start = time.perf_counter()
    while True:
        for i, t in enumerate(trackers):
            if slots[i] is None and queue:
                slots[i] = Job(queue.pop(0))
                t.reset()
        ids = [i for i in range(len(slots)) if slots[i] is not None]
        if not ids:
            break
        masks, states = tr.step_trackers([trackers[i] for i in ids], [slots[i].rgb[slots[i].k] for i in ids])
        frames += len(ids)
        for i, m, s in zip(ids, masks, states):
            job = slots[i]
            job.mask[job.k], job.state[job.k] = m, s
            job.k += 1
            if job.done:
                ds.add_render_arrays(job.path, {"wrist_mask": job.mask, "wrist_mask_state": job.state},
                                     attrs={"tracker": json.dumps(cfg.to_dict())})
                stats.append(job.stats())
                if len(videos) < args.video:
                    videos.append(write_video(job))
                slots[i] = None
                done += 1
                if done % 10 == 0 or done == len(todo):
                    wall = time.perf_counter() - start
                    rate = done / wall
                    print(f"  {done}/{len(todo)} episodes, {frames / wall:.1f} frames/s, "
                          f"~{(len(todo) - done) / rate / 60:.0f} min left", flush=True)
    wall = time.perf_counter() - start
    first = [s["first_mask"] for s in stats if s["first_mask"] is not None]
    print(f"\ndone: {done} episodes, {frames} frames in {wall / 60:.1f} min ({frames / wall:.1f} frames/s). "
          f"No mask in any frame: {sum(s['first_mask'] is None for s in stats)}; first mask at frame "
          f"{np.median(first):.0f} (median); frames with a mask {np.mean([s['with_mask'] for s in stats]):.1%}; "
          f"tracks per episode: mean {np.mean([s['tracks'] for s in stats]):.2f}, max "
          f"{max(s['tracks'] for s in stats)}", flush=True)
    for v in videos:
        print(f"video: {v}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
