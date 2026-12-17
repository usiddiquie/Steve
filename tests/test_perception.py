"""The tracker's logic (``perception.tracker``) with a fake detector and a fake SAM 2: no models, no GPU.

    python -m unittest tests.test_perception -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.collect.dataset import MASK_CUBE, MASK_TABLE  # noqa: E402
from steve_il.perception import scene_masks as sm  # noqa: E402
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


# SceneMasker: a 10 x 10 image; pixel [0, 0] holds the detector's scores (in hundredths) for the cube (channel 1)
# and the table (channel 2). The table's track covers rows 5-9, the cube's the 2 x 2 block at rows 4-5, cols 4-5.
CUBE_BOX, TABLE_BOX = [4.0, 4.0, 6.0, 6.0], [0.0, 5.0, 10.0, 10.0]


def scene(cube_score: float, table_score: float) -> np.ndarray:
    img = np.zeros((10, 10, 3), np.uint8)
    img[0, 0] = (0, int(round(cube_score * 100)), int(round(table_score * 100)))
    return img


class FakePromptDetector:
    def __init__(self):
        self.calls: list[list[str]] = []  # prompts per call

    def __call__(self, images, batch=2, prompts=None):
        self.calls.append(list(prompts))
        return [((im[0, 0, 1] if p == "cube" else im[0, 0, 2]) / 100, CUBE_BOX if p == "cube" else TABLE_BOX)
                for im, p in zip(images, prompts)]


class FakeRegionStream:
    def __init__(self, box):
        self.box = box

    def step(self, image, encoded=None):
        assert encoded == "enc"
        m = np.zeros(image.shape[:2], bool)
        if self.box == TABLE_BOX:
            m[5:] = True
        else:
            m[4:6, 4:6] = True
        return m


class FakeSceneSegmenter:
    def __init__(self):
        self.encoded: list[int] = []

    def start(self, box):
        return FakeRegionStream(box)

    def encode(self, images):
        self.encoded.append(len(images))
        return ["enc"] * len(images)


class TestSceneMasker(unittest.TestCase):
    def make(self):
        det, seg = FakePromptDetector(), FakeSceneSegmenter()
        cube = tr.TrackerConfig(prompt="cube", min_area=2, max_area_frac=0.3)
        table = tr.TrackerConfig(prompt="table", box_threshold=0.35, max_area_frac=1.01, min_area=10)
        return sm.SceneMasker(det, seg, cube=cube, table=table, size=(5, 5)), det, seg

    def test_two_trackers_one_detector_one_encoding(self):
        m, det, seg = self.make()
        full, small, states = m.step(scene(0.2, 0.5))
        self.assertEqual(states, {"table": tr.DETECTED, "cube": tr.SEARCHING})
        self.assertEqual(det.calls, [["table", "cube"]])  # one batch, a prompt each
        self.assertEqual(seg.encoded, [1])
        self.assertTrue((full[5:] == MASK_TABLE).all() and (full[:5] == 0).all())
        full, small, states = m.step(scene(0.9, 0.0))
        self.assertEqual(states, {"table": tr.TRACKED, "cube": tr.DETECTED})
        self.assertEqual(det.calls[1], ["cube"])
        self.assertEqual(seg.encoded, [1, 1])  # once for both trackers
        self.assertTrue((full[4:6, 4:6] == MASK_CUBE).all())  # the cube in front of the table
        self.assertEqual(int((full == MASK_TABLE).sum()), 50 - 2)
        self.assertEqual(small[2, 2], MASK_CUBE)
        self.assertTrue((small[3:] == MASK_TABLE).all())
        m.step(scene(0.0, 0.0))
        self.assertEqual(len(det.calls), 2)  # both tracking: no detection
        m.reset()
        self.assertTrue(m.cube.searching and m.table.searching)

    def test_nothing_found_no_sam(self):
        m, det, seg = self.make()
        full, small, states = m.step(scene(0.1, 0.1))
        self.assertEqual(states, {"table": tr.SEARCHING, "cube": tr.SEARCHING})
        self.assertEqual(seg.encoded, [])
        self.assertFalse(full.any() or small.any())

    def test_downscale_labels(self):
        lab = np.zeros((4, 6), np.uint8)
        lab[0, 0:2] = MASK_TABLE  # block (0, 0): half table -> table
        lab[0, 2] = MASK_TABLE  # block (0, 1): a quarter -> nothing
        lab[2:4, 4] = MASK_CUBE  # block (1, 2): half cube, half table -> cube first
        lab[2:4, 5] = MASK_TABLE
        out = sm.downscale_labels(lab, (3, 2))
        self.assertEqual(out.tolist(), [[MASK_TABLE, 0, 0], [0, 0, MASK_CUBE]])
        with self.assertRaises(ValueError):
            sm.downscale_labels(lab, (4, 2))

    def test_policy_size_is_the_cameras(self):
        from steve_il.robots import wrist_camera as wcam
        self.assertEqual(sm.POLICY_SIZE, (wcam.D435I.width, wcam.D435I.height))
        self.assertEqual((wcam.D435I_SENSOR.width % sm.POLICY_SIZE[0], wcam.D435I_SENSOR.height % sm.POLICY_SIZE[1]),
                         (0, 0))


if __name__ == "__main__":
    unittest.main()
