"""The tracker's logic (``perception.tracker``) with a fake detector and a fake SAM 2: no models, no GPU.

    python -m unittest tests.test_perception -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.perception import tracker as tr  # noqa: E402

# a fake "video": each frame's image holds the object's size in pixel [0, 0, 0] (0: not in view) and the
# detector's score in pixel [0, 0, 1] (in hundredths)


def frame(area: int, score: float = 0.0) -> np.ndarray:
    img = np.zeros((8, 8, 3), np.uint8)
    img[0, 0] = (area, int(round(score * 100)), 0)
    return img


class FakeDetector:
    def __init__(self):
        self.calls: list[int] = []  # images per call

    def __call__(self, images):
        self.calls.append(len(images))
        return [(im[0, 0, 1] / 100, [1.0, 1.0, 4.0, 4.0]) for im in images]


class FakeStream:
    def __init__(self, box):
        self.box, self.frames = box, 0

    def step(self, image, encoded=None):
        assert encoded is None or encoded == ("enc", int(image[0, 0, 0]))
        self.frames += 1
        m = np.zeros(image.shape[:2], bool)
        m.flat[: image[0, 0, 0]] = True
        return m


class FakeSegmenter:
    def __init__(self):
        self.streams: list[FakeStream] = []
        self.encoded: list[int] = []  # images per encode call

    def start(self, box):
        self.streams.append(FakeStream(box))
        return self.streams[-1]

    def encode(self, images):
        self.encoded.append(len(images))
        return [("enc", int(im[0, 0, 0])) for im in images]


CFG = tr.TrackerConfig(min_area=2, lost_frames=2, max_area_frac=0.5)  # 8 x 8 images: box 9 px, masks up to 32 px


def make(cfg=CFG):
    det, seg = FakeDetector(), FakeSegmenter()
    return tr.ObjectTracker(det, seg, cfg), det, seg


class TestTracker(unittest.TestCase):
    def test_search_then_track(self):
        t, det, seg = make()
        video = [frame(0, 0.3), frame(5, 0.4), frame(6, 0.7), frame(7, 0.2), frame(8, 0.1)]
        out = [t.step(im) for im in video]
        self.assertEqual([s for _, s in out], [tr.SEARCHING, tr.SEARCHING, tr.DETECTED, tr.TRACKED, tr.TRACKED])
        self.assertEqual([int(m.sum()) for m, _ in out], [0, 0, 6, 7, 8])
        self.assertEqual(det.calls, [1, 1, 1])  # no detection while tracking (scores of later frames unused)
        self.assertEqual(len(seg.streams), 1)
        self.assertEqual(seg.streams[0].frames, 3)  # SAM 2 sees the detection frame and every one after

    def test_lost_track_searches_again(self):
        t, det, seg = make()
        video = [frame(5, 0.9), frame(1, 0.0), frame(4, 0.0), frame(0, 0.0), frame(0, 0.0), frame(0, 0.3),
                 frame(6, 0.8), frame(6, 0.0)]
        out = [t.step(im) for im in video]
        areas = [int(m.sum()) for m, _ in out]
        # one frame below min_area does not drop the track; two in a row (frames 3, 4) do; frame 5 is searched
        self.assertEqual(areas, [5, 0, 4, 0, 0, 0, 6, 6])
        self.assertEqual([s for _, s in out], [tr.DETECTED, tr.TRACKED, tr.TRACKED, tr.TRACKED, tr.TRACKED,
                                               tr.SEARCHING, tr.DETECTED, tr.TRACKED])
        self.assertEqual(len(seg.streams), 2)
        self.assertTrue(t.stream is seg.streams[1])

    def test_too_big_is_not_the_object(self):
        # a box over max_area_frac does not start a track (the fake box is 9 px of 64: 14%)
        t, det, seg = make(tr.TrackerConfig(min_area=2, lost_frames=2, max_area_frac=0.1))
        self.assertEqual(t.step(frame(5, 0.9))[1], tr.SEARCHING)
        self.assertEqual(len(seg.streams), 0)
        # a mask that grows past it drops the track at once; the next frame is searched
        t, det, seg = make()
        out = [t.step(im) for im in (frame(5, 0.9), frame(40, 0.9), frame(6, 0.2), frame(6, 0.9), frame(7, 0.0))]
        self.assertEqual([int(m.sum()) for m, _ in out], [5, 0, 0, 6, 7])
        self.assertEqual([s for _, s in out], [tr.DETECTED, tr.TRACKED, tr.SEARCHING, tr.DETECTED, tr.TRACKED])
        self.assertEqual(len(seg.streams), 2)

    def test_reset(self):
        t, _, seg = make()
        t.step(frame(5, 0.9))
        self.assertFalse(t.searching)
        t.reset()
        self.assertTrue(t.searching)
        _, s = t.step(frame(5, 0.1))
        self.assertEqual(s, tr.SEARCHING)

    def test_step_trackers_batches_detection(self):
        det, seg = FakeDetector(), FakeSegmenter()
        cfg = CFG
        ts = [tr.ObjectTracker(det, seg, cfg) for _ in range(3)]
        masks, states = tr.step_trackers(ts, [frame(5, 0.9), frame(5, 0.1), frame(0, 0.0)])
        self.assertEqual(states, [tr.DETECTED, tr.SEARCHING, tr.SEARCHING])
        self.assertEqual(det.calls, [3])
        masks, states = tr.step_trackers(ts, [frame(6, 0.0), frame(5, 0.6), frame(0, 0.0)])
        self.assertEqual(states, [tr.TRACKED, tr.DETECTED, tr.SEARCHING])
        self.assertEqual(det.calls, [3, 2])  # only the searching ones
        self.assertEqual(seg.encoded, [1, 2])  # only the frames SAM 2 sees: tracked or just detected
        self.assertEqual([int(m.sum()) for m in masks], [6, 5, 0])
        # the same as stepping each alone
        alone, _, _ = make(cfg)
        self.assertEqual([int(alone.step(im)[0].sum()) for im in (frame(5, 0.1), frame(5, 0.6))], [0, 5])

    def test_config_round_trip(self):
        cfg = tr.TrackerConfig()
        self.assertEqual(tr.TrackerConfig(**cfg.to_dict()), cfg)
        self.assertEqual(cfg.prompt, tr.PROMPT)


if __name__ == "__main__":
    unittest.main()
