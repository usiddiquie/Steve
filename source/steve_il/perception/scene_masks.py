"""The approach_pick policy's masks on the real robot: the cube and the table in the wrist camera's colour image.

``SceneMasker``: two ``tracker.ObjectTracker``s (cube, table) on one camera stream, sharing one Grounding DINO and one
SAM 2. Per frame the searching trackers are detected in one batch (each with its own prompt) and the image goes
through SAM 2's encoder once for both. The labels are made at the camera's full resolution (640 x 480: a cube 1 m
away is ~3 px wide at the policy's 128 x 96) and then shrunk with ``downscale_labels``, as the simulator's masks
(``collect.dataset.MASK``, ``render/wrist_mask``): 0 nothing, ``MASK_TABLE``, ``MASK_CUBE`` (the cube in front of
the table). ``target=TARGET`` (approach_stack): a third tracker for the red cube, ``MASK_TARGET`` (in front of the
table, behind the green cube).
"""

from __future__ import annotations

import numpy as np

from ..collect.dataset import MASK_CUBE, MASK_TABLE, MASK_TARGET
from .tracker import SEARCHING, Detector, ObjectTracker, PromptedDetector, Segmenter, TrackerConfig

POLICY_SIZE = (128, 96)  # (width, height): the policy's image, wrist_camera.D435I
# the cube: up to ~19% of the image at the grasp (approach_pick_v1's true masks), so max_area_frac 0.3 (the table,
# which the detector at times returns for "cube", covers 40-100% of the image from the stop pose on)
CUBE = TrackerConfig(prompt="a green cube.", max_area_frac=0.3, min_area=10)
# the table: never "too big" (it fills the view near the stop); a lower score threshold. "a white table.": on the
# 2026-12-15 wrist images (lab table, near the pick pose) 0.38-0.68 on the table, 0.34 on a view without one; "a
# table." scores 0.30-0.50 and boxes the robot's own base plate at the bottom of the image in 2 of 12 views
TABLE = TrackerConfig(prompt="a white table.", box_threshold=0.35, max_area_frac=1.01, min_area=400)
# the red cube (approach_stack): as the green one. Not tried on real images yet (no red cube on 2026-12-15)
TARGET = TrackerConfig(prompt="a red cube.", max_area_frac=0.3, min_area=10)
# the cabinet (open_door, shelf_pick): on the ZED's pictures of 2026-12-27 the box on the shelf 0.61-0.68, the handle
# 0.47-0.48 (three exposures). The wrist camera sees both much larger (box up to ~25 %)
BOX = TrackerConfig(prompt="a small yellow box.", box_threshold=0.42, max_area_frac=0.4, min_area=30)
HANDLE = TrackerConfig(prompt="a red handle.", box_threshold=0.40, max_area_frac=0.15, min_area=30)
# the whole cabinet, tower camera only: 0.69-0.79 on six pictures of 2026-12-27 (door open, no arm in view); the mask has the
# doors, the frame, the inside and mostly the blocks, not the wall behind
# 2026-12-31, standing at it (the view cuts it off on the left): 0.41-0.72 in 32 pictures of five runs, always the right box; at 0.5 two
# runs began without it. Without a cabinet in view up to 0.5: the robot has to stand at one
CABINET = TrackerConfig(prompt="a cabinet with sliding doors.", box_threshold=0.35, max_area_frac=1.01, min_area=8000)
SAME_OBJECT = 0.5  # the red cube's mask overlapping the green one's by more than this fraction of it: the same cube


def downscale_labels(labels: np.ndarray, size: tuple[int, int] = POLICY_SIZE) -> np.ndarray:
    """uint8 labels [H, W] -> [h, w] (``size`` = (w, h), H and W integer multiples): a small pixel gets a class
    when at least half of it is that class, the cube first."""
    H, W = labels.shape
    w, h = size
    if H % h or W % w:
        raise ValueError(f"labels {W}x{H} do not shrink evenly to {w}x{h}")
    blocks = labels.reshape(h, H // h, w, W // w)
    out = np.zeros((h, w), np.uint8)
    out[(blocks == MASK_TABLE).mean(axis=(1, 3)) >= 0.5] = MASK_TABLE
    out[(blocks == MASK_TARGET).mean(axis=(1, 3)) >= 0.5] = MASK_TARGET
    out[(blocks == MASK_CUBE).mean(axis=(1, 3)) >= 0.5] = MASK_CUBE
    return out


class SearchTurns:
    """Which searching trackers of several cameras may use the detector on this frame. A detection takes ~100 ms, a frame
    with every object tracked ~70 ms (both cameras, RTX 4080 SUPER), and an object out of sight is searched for all the time
    (the box behind the closed door): all of them on every frame took 260 ms, the 10 Hz images came three times faster.
    So all on the first frame, then one tracker on every ``EVERY``-th frame, in turns; ``first``, the tracker the task
    needs most, gets twice as many."""

    EVERY = 3

    def __init__(self, first: str | None = None):
        self.first = first
        self.reset()

    def reset(self) -> None:
        self.frame, self.last = -1, {}  # (camera, tracker) -> the frame it was last looked for

    def __call__(self, maskers: dict[str, SceneMasker]) -> dict[str, set[str]]:
        """Camera -> its trackers that may search on this frame. Call once a frame."""
        self.frame += 1
        waiting = [(c, k) for c, m in maskers.items() for k, (t, _) in m.trackers.items() if t.searching]
        if self.frame and self.frame % self.EVERY:
            waiting = []
        elif self.frame and waiting:
            waiting = [max(waiting, key=lambda w: (self.frame - self.last.get(w, 0)) * (2 if w[1] == self.first else 1))]
        self.last.update(dict.fromkeys(waiting, self.frame))
        return {c: {k for d, k in waiting if d == c} for c in maskers}


class SceneMasker:
    """``reset`` at the start of an episode, then ``step(rgb)`` on every frame (10 Hz), in order."""

    def __init__(self, detector, segmenter, cube: TrackerConfig = CUBE, table: TrackerConfig | None = TABLE,
                 size: tuple[int, int] = POLICY_SIZE, target: TrackerConfig | None = None):
        self.detector, self.segmenter, self.size = detector, segmenter, size
        self.cube = ObjectTracker(PromptedDetector(detector, cube.prompt), segmenter, cube)
        self.table = ObjectTracker(PromptedDetector(detector, table.prompt), segmenter, table) if table else None
        self.target = ObjectTracker(PromptedDetector(detector, target.prompt), segmenter, target) if target else None
        # drawn in this order: later ones in front
        self.trackers = {"table": (self.table, MASK_TABLE)} if self.table is not None else {}
        if self.target is not None:
            self.trackers["target"] = (self.target, MASK_TARGET)
        self.trackers["cube"] = (self.cube, MASK_CUBE)

    @classmethod
    def load(cls, device: str = "cuda", **kw) -> SceneMasker:
        """Grounding DINO + SAM 2 from the Hugging Face cache."""
        return cls(Detector(device=device), Segmenter(device=device), **kw)

    def reset(self) -> None:
        for t, _ in self.trackers.values():
            t.reset()

    def step(self, rgb: np.ndarray, hints: dict[str, list[float]] | None = None,
             search: set[str] | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
        """uint8 RGB [H, W, 3] -> (labels at full resolution, labels at ``size``, tracker states). ``hints``: tracker
        -> the box (x0, y0, x1, y1) where its object must be, from elsewhere; used while the detector does not find it.
        ``search``: the trackers that may use the detector on this frame (None: all; ``SearchTurns``)."""
        trackers = {k: t for k, (t, _) in self.trackers.items()}
        searching = [k for k, t in trackers.items() if t.searching and (search is None or k in search)]
        detections = {}
        if searching:
            found = self.detector([rgb] * len(searching), prompts=[trackers[k].cfg.prompt for k in searching])
            detections = dict(zip(searching, found))
            for k in searching:
                if k in (hints or {}) and not trackers[k].will_segment(detections[k], rgb.shape):
                    detections[k] = (1.0, list(hints[k]))
        encoded = None
        if any(t.will_segment(detections.get(k), rgb.shape) for k, t in trackers.items()):
            encoded = self.segmenter.encode([rgb])[0]  # once for all trackers
        masks, states = {}, {}
        for k, (t, _) in self.trackers.items():
            masks[k], states[k] = t.step_with(rgb, detections.get(k), encoded)
        if self.target is not None and masks["target"].any():
            # the red cube's tracker on the green cube (the detector mixing up the prompts): drop it, search again
            if (masks["target"] & masks["cube"]).sum() > SAME_OBJECT * masks["target"].sum():
                self.target.reset()
                masks["target"] = np.zeros_like(masks["target"])
                states["target"] = SEARCHING
        labels = np.zeros(rgb.shape[:2], np.uint8)
        for k, (_, value) in self.trackers.items():  # the cube in front of the table (and of the red cube)
            labels[masks[k]] = value
        return labels, downscale_labels(labels, self.size), states
