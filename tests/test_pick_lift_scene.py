"""The pick-and-lift scenario sampler (``envs.pick_lift_scene``): plain numpy, no Isaac Sim.

    python -m unittest tests.test_pick_lift_scene -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402


class TestPickLiftScene(unittest.TestCase):
    def setUp(self):
        self.scs = [pls.sample_scenario(np.random.default_rng(s)) for s in range(500)]

    def test_deterministic(self):
        self.assertEqual(pls.sample_scenario(np.random.default_rng(7)), self.scs[7])

    def test_within_the_ranges(self):
        for sc in self.scs:
            self.assertLessEqual(abs(sc.table_top_z - pls.TABLE_TOP_Z), pls.TABLE_TOP_Z_NOISE)
            x, y, yaw = sc.base_start
            gap = pls.base_edge_gap(sc.base_start)
            self.assertTrue(pls.BASE_EDGE_GAP[0] - 1e-9 <= gap <= pls.BASE_EDGE_GAP[1] + 1e-9, gap)
            self.assertTrue(pls.BASE_LATERAL[0] <= y <= pls.BASE_LATERAL[1])
            self.assertTrue(pls.BASE_YAW[0] <= yaw <= pls.BASE_YAW[1])
            np.testing.assert_array_less(np.abs(np.subtract(sc.arm_start, pls.ARM_START)), pls.ARM_START_NOISE + 1e-12)

    def test_cube_on_the_table_in_view(self):
        for sc in self.scs:
            cube = sc.cube_prim()
            self.assertTrue(pls.on_table(cube.pose[:2]))
            self.assertAlmostEqual(cube.pose[2], sc.table_top_z + pls.CUBE_SIZE / 2)
            # in the base frame: within the region around where the camera looks
            x, y, yaw = sc.base_start
            d = cube.pose[:2] - [x, y]
            local = [np.cos(yaw) * d[0] + np.sin(yaw) * d[1], -np.sin(yaw) * d[0] + np.cos(yaw) * d[1]]
            for k in range(2):
                self.assertLessEqual(abs(local[k] - pls.CUBE_REGION_XY[k]), pls.CUBE_REGION[k] + 1e-9)
            # any heading relative to the base (modulo 90 deg)
            rel = geo.wrap_angle(geo.quat_to_yaw(cube.pose[3:]) - yaw)
            self.assertTrue(-1e-9 <= rel % (np.pi / 2) < np.pi / 2)

    def test_footprint_gap(self):
        # every corner of the footprint rectangle is at least the gap from the edge; one is exactly at it
        for sc in self.scs[:50]:
            x, y, yaw = sc.base_start
            c, s = np.cos(yaw), np.sin(yaw)
            xs = [x + c * fx - s * fy for fx in (pls.BASE_FRONT_X, -pls.BASE_FRONT_X)
                  for fy in (pls.BASE_HALF_WIDTH, -pls.BASE_HALF_WIDTH)]
            self.assertAlmostEqual(-max(xs), pls.base_edge_gap(sc.base_start))

    def test_table(self):
        t = pls.table_prim(0.73)
        self.assertAlmostEqual(t.pose[2] + t.size[2] / 2, 0.73)
        self.assertAlmostEqual(t.pose[0] - t.size[0] / 2, 0.0)  # near edge at x = 0


if __name__ == "__main__":
    unittest.main()
