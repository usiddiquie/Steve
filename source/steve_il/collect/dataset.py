"""The expert dataset on disk: one HDF5 file per episode and an index of every seed tried.

    data/pick_place_v1/
        meta.json                  joint names, phase names, action layout, control period, the runs that wrote here
        index.jsonl                one line per finished seed: status success / fail / aborted, outcome, file
        episodes/seed_000123.h5    a successful episode (failures only with --keep-failures, in failed/)
        render.json                the camera the render pass used (``scripts/render_dataset.py``)
        masks.json                 the detector / segmenter settings of the masks (``scripts/segment_dataset.py``)

An episode file (``write_episode``; ``read_episode`` gives it back as nested dicts of numpy arrays): attributes with
the seed, outcome and scenario; datasets with one row per control step the expert acted in (30 Hz, see
``collect.parallel``): ``t``, ``state/{joint_pos, joint_vel, cube_pose}`` (enough to replay it: all robot joints
in ``meta.json``'s order, cube in the env frame), ``obs/<group>/<term>``, ``action`` (as sent to the env),
``expert/{phase, base_twist, arm_target, grip, tcp, goal}``; ``final/`` the state after the last settle.

The render pass adds ``render/``: ``rows`` (the rows rendered, every ``RENDER_PERIOD``-th: 10 Hz),
``wrist_rgb`` [T, H, W, 3] uint8 and ``wrist_depth_mm`` [T, H, W] uint16 (distance to the image plane in mm, 0 where
nothing was hit), the wrist camera's images in the recorded state of those rows (``write_render``). Later passes
add per-frame arrays to it (``add_render_arrays``): ``wrist_mask`` [T, H, W] uint8 (the cube's mask from Grounding
DINO + SAM 2 on ``wrist_rgb``, ``perception.tracker``) with ``wrist_mask_state`` [T] int8 (searching / detected /
tracked), and ``wrist_mask_gt`` [T, H, W] uint8 (the cube's mask from the renderer's instance segmentation).

h5py is imported where it is used, so the rest imports without it.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

INDEX = "index.jsonl"
META = "meta.json"
RENDER = "render.json"
RENDER_PERIOD = 3  # render every 3rd recorded row: 30 Hz -> 10 Hz, the policy's rate
MASK = "wrist_mask"  # render/ array of the scene masks (approach_pick): uint8 labels per pixel
MASK_TABLE, MASK_CUBE = 1, 2
# the tower camera (approach_pick_side): the same two, 144 x 256
TOWER_MASK, TOWER_DEPTH = "tower_mask", "tower_depth_mm"
TOWER_CABINET = "tower_mask_cabinet"  # open_door, shelf_pick: TOWER_MASK with the rest of the cabinet as MASK_TABLE
MASK_TARGET = 3  # approach_stack: the red-top cube the green one goes on
OUTCOME_KEYS = ("success", "place_err", "yaw_err", "height_err", "tilt", "phase", "time", "stall_resets", "lifted")
# (pick-lift episodes have no place_* / *_err: NaN)


def episode_path(root: Path, seed: int, failed: bool = False) -> Path:
    return Path(root) / ("failed" if failed else "episodes") / f"seed_{seed:06d}.h5"


def write_episode(path: Path, result: dict) -> None:
    """``result`` as ``ParallelExpertRunner`` returns it (recording on)."""
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs["seed"] = int(result["seed"])
        for k in OUTCOME_KEYS:
            v = result.get(k)
            f.attrs[k] = np.nan if v is None else v
        f.attrs["phase_start"] = json.dumps(result.get("phase_start", {}))
        for k, v in dataclasses.asdict(result["scenario"]).items():  # pick-place: cube_xy_yaw, base_start, arm_start
            f.attrs[f"scenario/{k}"] = np.asarray(v, dtype=float)
        for k, v in result["frames"].items():
            f.create_dataset(k, data=v, compression="gzip", compression_opts=4, shuffle=True)
        for k, v in result.get("final", {}).items():
            f.create_dataset(f"final/{k}", data=v)
    tmp.replace(path)  # a file under its final name is complete


def read_episode(path: Path) -> dict:
    """``{"attrs": {...}, <dataset path>: array, ...}`` (paths as written, e.g. ``"obs/policy/arm_joint_pos"``)."""
    import h5py

    out: dict = {}
    with h5py.File(path, "r") as f:
        out["attrs"] = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in f.attrs.items()}
        f.visititems(lambda name, obj: out.__setitem__(name, obj[()]) if isinstance(obj, h5py.Dataset) else None)
    out["attrs"]["phase_start"] = json.loads(out["attrs"]["phase_start"])
    return out


def render_rows(n_rows: int, period: int = RENDER_PERIOD) -> np.ndarray:
    return np.arange(0, n_rows, period, dtype=np.int32)


def depth_to_mm(depth: np.ndarray) -> np.ndarray:
    """Distance [m] -> uint16 millimetres; no hit (inf, nan, <= 0) -> 0, beyond 65.534 m saturates."""
    d = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0)
    out = np.zeros(d.shape, dtype=np.uint16)
    out[ok] = np.clip(np.round(d[ok] * 1000.0), 1, 65534)
    return out


def depth_from_mm(depth_mm: np.ndarray, no_hit: float = np.inf) -> np.ndarray:
    """uint16 millimetres -> float32 metres, 0 (no hit) -> ``no_hit``."""
    d = np.asarray(depth_mm).astype(np.float32) / 1000.0
    d[np.asarray(depth_mm) == 0] = no_hit
    return d


def is_rendered(path: Path) -> bool:
    import h5py

    with h5py.File(path, "r") as f:
        return "render" in f


def write_render(path: Path, rows: np.ndarray, rgb: np.ndarray, depth_mm: np.ndarray,
                 extra: dict[str, np.ndarray] | None = None) -> None:
    """Add ``render/`` to an episode file: via a copy that replaces it, so a crash leaves the original intact.
    ``extra``: more per-frame arrays, in the same go."""
    import shutil

    import h5py

    path = Path(path)
    tmp = path.with_suffix(".render.tmp")
    shutil.copyfile(path, tmp)
    with h5py.File(tmp, "a") as f:
        if "render" in f:
            del f["render"]
        g = f.create_group("render")
        g.create_dataset("rows", data=np.asarray(rows, dtype=np.int32))
        img = dict(compression="gzip", compression_opts=4, shuffle=True)
        g.create_dataset("wrist_rgb", data=rgb, chunks=(1, *rgb.shape[1:]), **img)
        g.create_dataset("wrist_depth_mm", data=depth_mm, chunks=(1, *depth_mm.shape[1:]), **img)
        for k, v in (extra or {}).items():
            g.create_dataset(k, data=v, chunks=(1, *v.shape[1:]), **img)
    tmp.replace(path)


def has_render_array(path: Path, name: str) -> bool:
    import h5py

    with h5py.File(path, "r") as f:
        return f"render/{name}" in f


def add_render_arrays(path: Path, arrays: dict[str, np.ndarray], attrs: dict | None = None) -> None:
    """Add (or replace) per-frame arrays in an episode's ``render/`` group, e.g. masks; one chunk per frame, gzip.
    Via a copy that replaces the file, like ``write_render``. ``attrs`` go on every array written."""
    import shutil

    import h5py

    path = Path(path)
    arrays = {name: np.asarray(a) for name, a in arrays.items()}
    with h5py.File(path, "r") as f:
        n = len(f["render/rows"])
    for name, a in arrays.items():
        if len(a) != n:
            raise ValueError(f"{name}: {len(a)} frames, the episode has {n}")
    tmp = path.with_suffix(".render.tmp")
    shutil.copyfile(path, tmp)
    try:
        with h5py.File(tmp, "a") as f:
            g = f["render"]
            for name, a in arrays.items():
                if name in g:
                    del g[name]
                d = g.create_dataset(name, data=a, chunks=(1, *a.shape[1:]) if a.ndim > 1 else None,
                                     compression="gzip", compression_opts=4, shuffle=True)
                for k, v in (attrs or {}).items():
                    d.attrs[k] = v
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Index:
    """``index.jsonl``: what happened to every seed. Seeds with a final status (success, fail) are not run again;
    aborted ones (their planner server failed) are."""

    def __init__(self, root: Path):
        self.path = Path(root) / INDEX
        self.entries: dict[int, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    if e["status"] != "aborted" or e["seed"] not in self.entries:
                        self.entries[e["seed"]] = e

    def done(self, seed: int) -> bool:
        return self.entries.get(seed, {}).get("status") in ("success", "fail")

    @property
    def successes(self) -> int:
        return sum(e["status"] == "success" for e in self.entries.values())

    def add(self, result: dict, file: Path | None) -> dict:
        e = {"seed": int(result["seed"]), "status": result["status"], "file": None if file is None else str(file)}
        for k in OUTCOME_KEYS:
            v = result.get(k)
            e[k] = v.item() if isinstance(v, np.generic) else v
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(e) + "\n")
        if e["status"] != "aborted" or not self.done(e["seed"]):
            self.entries[e["seed"]] = e
        return e


class SeedSource:
    """Hands out seeds from ``first`` on, skipping those the index has finished, aborted ones again first, while
    ``successes + in flight < target`` (so the run stops near the target instead of starting episodes it will not
    need). Call ``finished(result)`` for every result."""

    def __init__(self, index: Index, first: int, target: int):
        self.index, self.target = index, target
        self._next = first
        self._retry: list[int] = []
        self.in_flight = 0

    def __call__(self) -> int | None:
        if self.index.successes + self.in_flight >= self.target:
            return None
        if self._retry:
            seed = self._retry.pop(0)
        else:
            while self.index.done(self._next):
                self._next += 1
            seed, self._next = self._next, self._next + 1
        self.in_flight += 1
        return seed

    def finished(self, result: dict) -> None:
        self.in_flight -= 1
        if result["status"] == "aborted":
            self._retry.append(int(result["seed"]))
