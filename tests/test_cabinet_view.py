"""Where the cabinet is, from the tower camera's depth (no detector, no simulator)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from steve_il.perception import tower_view as tv  # noqa: E402
from steve_il.robots import tower_camera as tcam  # noqa: E402


def plane_depth(y0: float, yaw: float, x0: float, noise: float, right: float) -> np.ndarray:
    """Depth [mm] of a wall through (x0, y0) in base_link, turned by ``yaw``, 0.2-0.9 m high, ending at x = ``right``; a
    wall 1.5 m further back elsewhere."""
    cam = tcam.ZED_CABINET
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    ray = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones(u.shape)], -1) @ cam.mount_rotation().T
    o = np.array(cam.mount_pos) + [tv.TOWER_FOOT_X, 0, tv.TOWER_FOOT_Z]
    n = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    out = (n @ ([x0, y0 + 1.5, 0] - o)) / (ray @ n)
    d = (n @ ([x0, y0, 0] - o)) / (ray @ n)
    p = o + ray * d[..., None]
    on = (d > 0) & (p[..., 2] > 0.2) & (p[..., 2] < 0.9) & (p[..., 0] < right)
    out = np.where(on, d, out) + np.random.default_rng(0).normal(0, noise, d.shape)
    return np.where((out > 0) & (out < 8), out * 1000, 0).astype(np.uint16)


class TestFront(unittest.TestCase):
    def test_measures_the_face_and_its_heading(self):
        for y0, deg, noise in ((0.80, 0.0, 0.0), (0.75, 3.0, 0.004), (0.85, -3.0, 0.004)):
            handle = np.array([0.45, y0 - 0.026, 0.78])
            y, yaw = tv.cabinet_front(plane_depth(y0, np.radians(deg), 0.45, noise, 0.5), handle)
            self.assertAlmostEqual(y, y0, delta=0.004)
            self.assertAlmostEqual(np.degrees(yaw), deg, delta=0.4)

    def test_the_left_door_further_back(self):
        """Both doors shut: the left one is 2.3 cm further back than the right one with the handle."""
        for deg in (0.0, 2.0, -2.0):
            handle, yaw = np.array([0.42, 0.79, 0.78]), np.radians(deg)
            right = plane_depth(0.82, yaw, 0.42, 0.002, 0.47)
            left = plane_depth(0.843, yaw, 0.42, 0.002, -0.13)
            y, found = tv.cabinet_front(np.where(left < 1.3 * right, left, right).astype(np.uint16), handle, tcam.ZED_CABINET)
            self.assertAlmostEqual(y, 0.82, delta=0.004)
            self.assertAlmostEqual(np.degrees(found), deg, delta=0.6)

    def test_nothing_there(self):
        self.assertTrue(np.isnan(tv.cabinet_front(np.zeros((144, 256), np.uint16), np.array([0.4, 0.8, 0.78]))).all())
        self.assertTrue(np.isnan(tv.cabinet_front(plane_depth(0.8, 0, 0.4, 0, 0.5), np.full(3, np.nan))).all())


class TestLocate(unittest.TestCase):
    def test_a_handle_in_two_groups(self):
        """The arm hides most of the handle: 17 pixels, 3 of them on the arm 20 cm in front of it (robot, 2026-12-31: no
        pixel near the percentile between the groups, an error in the middle of the run)."""
        depth = plane_depth(0.80, 0.0, 0.45, 0.0, 0.5)
        labels = np.zeros(depth.shape, np.uint8)
        v, u = np.nonzero(np.abs(depth.astype(int) - np.median(depth[depth > 0])) < 100)
        v, u = v[:17], u[:17]
        labels[v, u] = tv.MASK_TARGET
        depth[v[:3], u[:3]] -= 250
        self.assertTrue(np.isfinite(tv.locate(labels, depth)["handle"]).all())


if __name__ == "__main__":
    unittest.main()
