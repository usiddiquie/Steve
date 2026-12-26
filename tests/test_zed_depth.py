"""The tower camera's rectification from its factory calibration (no GPU, no camera).

    python -m unittest tests.test_zed_depth -v
"""

import configparser
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.perception.zed_depth import CALIBRATION, HEIGHT, WIDTH, Rectifier, colour_depth  # noqa: E402


class ZedDepthTest(unittest.TestCase):
    def test_rectified_points_share_a_row_and_give_their_depth(self):
        """Points projected through the factory calibration into both raw eyes: rectified, they lie on one row and their
        disparity gives the depth back."""
        c = configparser.ConfigParser()
        c.read(CALIBRATION)
        cam = {}
        for side in ("LEFT", "RIGHT"):
            v = {k: float(x) for k, x in c[f"{side}_CAM_HD"].items()}
            cam[side] = (np.array([[v["fx"], 0, v["cx"]], [0, v["fy"], v["cy"]], [0, 0, 1]]),
                         np.array([v[k] for k in ("k1", "k2", "p1", "p2", "k3")]))
        s = {k: float(x) for k, x in c["STEREO"].items()}
        rvec = np.array([s["rx_hd"], s["cv_hd"], s["rz_hd"]])
        tvec = -np.array([s["baseline"], s["ty"], s["tz"]]) / 1000
        points = np.array([[x, y, z] for x in (-0.4, 0.0, 0.4) for y in (-0.2, 0.2) for z in (0.8, 1.5, 3.0)])
        left = cv2.projectPoints(points, np.zeros(3), np.zeros(3), *cam["LEFT"])[0][:, 0]
        right = cv2.projectPoints(points, rvec, tvec, *cam["RIGHT"])[0][:, 0]

        r = Rectifier()
        maps = [cv2.convertMaps(*m, cv2.CV_32FC1) for m in r.maps]

        def rectified(raw, m):  # the rectified pixel whose map entry is the raw point
            d = np.hypot(m[0][None] - raw[:, 0, None, None], m[1][None] - raw[:, 1, None, None])
            v, u = np.unravel_index(d.reshape(len(raw), -1).argmin(1), d.shape[1:])
            return np.stack([u, v], 1).astype(float)

        a, b = rectified(left, maps[0]), rectified(right, maps[1])
        self.assertLessEqual(np.abs(a[:, 1] - b[:, 1]).max(), 1)
        depth = r.K[0, 0] * r.baseline / (a[:, 0] - b[:, 0])
        np.testing.assert_allclose(depth, points[:, 2], rtol=0.06)  # whole pixels: 1 px of ~21 at 3 m
        self.assertAlmostEqual(r.baseline, 0.11995, delta=1e-4)

    def test_rectifier_wants_the_raw_720p_pair(self):
        r = Rectifier()
        left, right = r(np.full((HEIGHT, 2 * WIDTH, 3), 90, np.uint8))
        self.assertEqual((left.shape, right.shape), ((HEIGHT, WIDTH, 3),) * 2)
        with self.assertRaises(ValueError):
            r(np.zeros((HEIGHT, WIDTH, 3), np.uint8))

    def test_colour_depth_leaves_missing_depth_black(self):
        out = colour_depth(np.array([[0.0, 1.0]], np.float32))
        self.assertFalse(out[0, 0].any())
        self.assertTrue(out[0, 1].any())


if __name__ == "__main__":
    unittest.main()
