"""Object masks on the wrist camera, the way they will be made on the real robot: Grounding DINO finds the object
from a text prompt, SAM 2 then tracks it frame by frame (no Isaac; the same code for the dataset and for a live env).

* ``Detector``: Grounding DINO (tiny), a batch of RGB images + the prompt -> the best box and its score per image.
* ``Segmenter``: SAM 2.1 (small, bfloat16), video model in streaming mode: ``start(box)`` then ``step(image)`` per frame ->
  mask. Only the past ``MEMORY_FRAMES`` frames are kept (SAM 2 reads its 6 memory frames and 16 object pointers
  back, never further), so a long episode does not fill the GPU.
* ``ObjectTracker``: one camera stream. Causal: a frame's mask only depends on it and earlier frames. Searching:
  the detector runs on every frame until the best box scores ``BOX_THRESHOLD`` and is no larger than
  ``MAX_AREA_FRAC`` of the image; that frame starts a SAM 2 track from the box. The track is dropped when its mask
  stays smaller than ``MIN_AREA`` for ``LOST_FRAMES`` frames (the object left the view, or SAM 2 lost it), or at
  once when the mask grows past ``MAX_AREA_FRAC`` (it is not the object); searching starts again with the next
  frame.
* ``step_trackers``: many streams at once (episodes of a dataset, sub-envs of a live env): one detector batch for
  all searching streams, the SAM 2 image encoder in batches, then SAM 2's memory and mask decoder stream by stream.

Images are uint8 RGB [H, W, 3]; masks bool [H, W]; ``state`` per frame: ``SEARCHING`` (no mask), ``DETECTED``
(a new track started on this frame), ``TRACKED``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DETECTOR = "IDEA-Research/grounding-dino-tiny"
SEGMENTER = "facebook/sam2.1-hiera-small"
PROMPT = "a red cube."
BOX_THRESHOLD = 0.5  # best-box score; background boxes (table edges, floor) score ~0.3, the cube ~0.6-0.9
MIN_AREA = 4  # [px] a smaller mask counts as no mask
# the object's box and mask are never larger than this fraction of the image (the cube: at most 7%, held in the
# gripper). With the cube far away or not in view, the detector's best box is at times the table or the gripper
# (score 0.5-0.67, box 6-100% of the image); SAM 2 then tracks that, and the gripper is never lost.
MAX_AREA_FRAC = 0.1
LOST_FRAMES = 3  # frames without a mask before a track is dropped (0.3 s at 10 Hz)
MEMORY_FRAMES = 16  # past frames SAM 2 reads back: 6 memory frames, 16 object pointers
ENCODE_BATCH = 16  # frames per SAM 2 image-encoder call

SEARCHING, DETECTED, TRACKED = 0, 1, 2


@dataclass(frozen=True)
class TrackerConfig:
    detector: str = DETECTOR
    segmenter: str = SEGMENTER
    prompt: str = PROMPT
    box_threshold: float = BOX_THRESHOLD
    min_area: int = MIN_AREA
    lost_frames: int = LOST_FRAMES
    max_area_frac: float = MAX_AREA_FRAC
    segmenter_dtype: str = "bfloat16"  # ~2x faster than float32 on an RTX 4080; masks IoU ~0.99 with float32's

    def to_dict(self) -> dict:
        return asdict(self)


class Detector:
    def __init__(self, cfg: TrackerConfig = TrackerConfig(), device: str = "cuda"):
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection

        self.cfg, self.device, self._torch = cfg, device, torch
        self.processor = AutoProcessor.from_pretrained(cfg.detector)
        self.model = GroundingDinoForObjectDetection.from_pretrained(cfg.detector).to(device).eval()

    def __call__(self, images: list[np.ndarray], batch: int = 2,
                 prompts: list[str] | None = None) -> list[tuple[float, list[float]]]:
        """Best box (x0, y0, x1, y1 in pixels) and its score per image; ``prompts``: one per image (default: the
        config's prompt for all)."""
        prompts = prompts or [self.cfg.prompt] * len(images)
        out = []
        for i in range(0, len(images), batch):
            imgs = [np.asarray(im) for im in images[i: i + batch]]
            inp = self.processor(images=imgs, text=list(prompts[i: i + batch]), padding=True,  # prompts of other lengths
                                 return_tensors="pt").to(self.device)
            with self._torch.no_grad():
                pred = self.model(**inp)
            # the best of the 900 queries, as post_process_grounded_object_detection scores them (sigmoid, max over
            # the prompt's tokens), without its decoding of every query's text label (~150 ms an image)
            scores = pred.logits.sigmoid().max(dim=-1).values  # [B, queries]
            best = scores.argmax(dim=-1)
            for b, im in enumerate(imgs):
                cx, cy, w, h = pred.pred_boxes[b, best[b]].tolist()  # normalised centre / size
                H, W = im.shape[:2]
                box = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                out.append((float(scores[b, best[b]]), box))
        return out


class Segmenter:
    """Makes ``Sam2Stream``s; the model is shared."""

    def __init__(self, cfg: TrackerConfig = TrackerConfig(), device: str = "cuda"):
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.cfg, self.device, self._torch = cfg, device, torch
        self.dtype = getattr(torch, cfg.segmenter_dtype)
        self.processor = Sam2VideoProcessor.from_pretrained(cfg.segmenter)
        self.model = Sam2VideoModel.from_pretrained(cfg.segmenter).to(device, self.dtype).eval()

    def start(self, box: list[float]) -> Sam2Stream:
        return Sam2Stream(self, box)

    def encode(self, images: list[np.ndarray], batch: int = ENCODE_BATCH) -> list[Encoded]:
        """The image encoder on many frames at once (of different streams): far faster than one by one."""
        torch, out = self._torch, []
        for i in range(0, len(images), batch):
            with torch.no_grad():
                inp = self.processor(images=list(images[i: i + batch]), device=self.device, return_tensors="pt")
                pix = inp.pixel_values.to(self.dtype)
                feats, pos, _, _ = self.model.get_image_features(pix)
            for b in range(len(pix)):  # features are [H*W, batch, C]
                out.append(Encoded(pix[b], [f[:, b: b + 1] for f in feats], [p[:, b: b + 1] for p in pos],
                                   [int(v) for v in inp.original_sizes[b]]))
        return out


@dataclass
class Encoded:
    pixel_values: object  # torch.Tensor [3, 1024, 1024]
    feats: list
    pos: list
    original_size: list[int]


class Sam2Stream:
    def __init__(self, seg: Segmenter, box: list[float]):
        self.seg, self.box = seg, box
        self.session = seg.processor.init_video_session(inference_device=seg.device, dtype=seg.dtype)
        self.frame = 0  # frame index in the session (counted here: the session's own count shrinks when pruned)

    def step(self, image: np.ndarray, encoded: Encoded | None = None) -> np.ndarray:
        """The mask in the next frame; ``encoded``: the frame's ``Segmenter.encode`` (else it is encoded here)."""
        p, torch = self.seg.processor, self.seg._torch
        e = encoded or self.seg.encode([image])[0]
        with torch.no_grad():
            # the session finds the frame's features in its cache and skips the image encoder
            self.session.cache.cache_vision_features(self.frame, {"vision_feats": e.feats, "vision_pos_embeds": e.pos})
            if self.frame == 0:
                p.add_inputs_to_inference_session(self.session, frame_idx=0, obj_ids=1, input_boxes=[[self.box]],
                                                  original_size=e.original_size)
            out = self.seg.model(inference_session=self.session, frame=e.pixel_values, frame_idx=self.frame)
            mask = p.post_process_masks([out.pred_masks.float()], original_sizes=[e.original_size], binarize=True)[0]
        self._prune(self.frame)
        self.frame += 1
        return mask[0, 0].cpu().numpy().astype(bool)

    def _prune(self, frame_idx: int) -> None:
        s = self.session
        for k in [k for k in s.processed_frames if k < frame_idx]:
            del s.processed_frames[k]  # the frame's image, 3 x 1024 x 1024 floats; its features are in the outputs
        old = frame_idx - MEMORY_FRAMES
        for obj in s.output_dict_per_obj.values():
            for k in [k for k in obj["non_cond_frame_outputs"] if k < old]:
                del obj["non_cond_frame_outputs"][k]
        for tracked in s.frames_tracked_per_obj.values():
            for k in [k for k in tracked if k < old]:
                del tracked[k]


class ObjectTracker:
    """One camera stream: ``reset`` at the start of an episode, then ``step`` (or ``step_trackers``) every frame."""

    def __init__(self, detector, segmenter, cfg: TrackerConfig = TrackerConfig()):
        self.detector, self.segmenter, self.cfg = detector, segmenter, cfg
        self.reset()

    def reset(self) -> None:
        self.stream = None
        self.missing = 0  # frames in a row without a mask on the current track

    @property
    def searching(self) -> bool:
        return self.stream is None

    def step(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        detection = self.detector([image])[0] if self.searching else None
        return self.step_with(image, detection)

    def will_segment(self, detection: tuple[float, list[float]] | None, image_shape: tuple[int, ...]) -> bool:
        """Whether ``step_with(image, detection)`` runs SAM 2: tracking, or the detection starts a track."""
        return not self.searching or self._starts(detection, image_shape)

    def _starts(self, detection: tuple[float, list[float]], image_shape: tuple[int, ...]) -> bool:
        if detection is None:  # not looked for on this frame (scene_masks.SearchTurns)
            return False
        score, (x0, y0, x1, y1) = detection
        return score >= self.cfg.box_threshold and (x1 - x0) * (y1 - y0) <= self._max_area(image_shape)

    def _max_area(self, image_shape: tuple[int, ...]) -> float:
        return self.cfg.max_area_frac * image_shape[0] * image_shape[1]

    def step_with(self, image: np.ndarray, detection: tuple[float, list[float]] | None,
                  encoded=None) -> tuple[np.ndarray, int]:
        """``detection``: the detector's (score, box) for this image when ``searching`` (None: it did not look, no
        mask); ``encoded``: the image's ``Segmenter.encode``, if done already."""
        empty = np.zeros(image.shape[:2], bool)
        state = TRACKED
        if self.searching:
            if not self._starts(detection, image.shape):
                return empty, SEARCHING
            self.stream, self.missing, state = self.segmenter.start(detection[1]), 0, DETECTED
        mask = self.stream.step(image, encoded)
        if mask.sum() > self._max_area(image.shape):
            self.reset()  # too big to be the object: search again from the next frame
            return empty, state
        if mask.sum() >= self.cfg.min_area:
            self.missing = 0
            return mask, state
        self.missing += 1
        if self.missing >= self.cfg.lost_frames:
            self.reset()
        return empty, state


class PromptedDetector:
    """A shared ``Detector`` with a prompt of its own (several trackers, one Grounding DINO)."""

    def __init__(self, detector, prompt: str):
        self.detector, self.prompt = detector, prompt

    def __call__(self, images: list[np.ndarray], batch: int = 2) -> list[tuple[float, list[float]]]:
        return self.detector(images, batch, prompts=[self.prompt] * len(images))


def step_trackers(trackers: list[ObjectTracker], images: list[np.ndarray]) -> tuple[list[np.ndarray], list[int]]:
    """One frame for every tracker (they share one detector and segmenter, and one prompt: the first searching
    tracker's detector runs for all): the searching ones are detected in one batch, then the frames that SAM 2 will
    see are encoded in batches, then each tracker steps."""
    searching = [i for i, t in enumerate(trackers) if t.searching]
    detections: dict[int, tuple] = {}
    if searching:
        found = trackers[searching[0]].detector([images[i] for i in searching])
        detections = dict(zip(searching, found))
    seg = [i for i, t in enumerate(trackers) if t.will_segment(detections.get(i), images[i].shape)]
    encoded = dict(zip(seg, trackers[seg[0]].segmenter.encode([images[i] for i in seg]))) if seg else {}
    out = [t.step_with(im, detections.get(i), encoded.get(i)) for i, (t, im) in enumerate(zip(trackers, images))]
    return [m for m, _ in out], [s for _, s in out]
