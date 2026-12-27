import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.robots import tower_camera as tc  # noqa: E402


def in_view(point, base, cam=tc.ZED_CABINET, margin=2):
    """Pixel of a cabinet-frame point, None if outside."""
    c, s = np.cos(base[2]), np.sin(base[2])
    d = np.asarray(point, float) - [base[0], base[1], 0]
    u, v, z = cam.project(np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]]) - [-0.115, 0, 0.766])
    return (u, v) if z > 0 and margin <= u < cam.width - margin and margin <= v < cam.height - margin else None


class CabinetSceneTest(unittest.TestCase):
    def test_gap(self):
        for seed in range(200):
            for sample in (cs.sample_open_door, cs.sample_shelf_pick):
                x, y, yaw = sample(np.random.default_rng(seed)).base_start
                corner = max(y + sx * 0.35 * np.sin(yaw) + cs.SIDE_REACH * np.cos(yaw) for sx in (-1, 1))
                self.assertGreaterEqual(-corner, cs.GAP[0] - 1e-6)
                self.assertLessEqual(-corner, cs.GAP[1] + 1e-6)

    def test_box_stands_on_the_shelf_inside_the_opening(self):
        for seed in range(200):
            sc = cs.sample_shelf_pick(np.random.default_rng(seed))
            x, y, _ = sc.box_xy_yaw
            self.assertGreater(x - (cab.INNER - cab.TRAVEL), 0.12)
            self.assertGreater(cab.INNER - x, 0.12)
            self.assertGreater(y - cs.BOX_SIZE[1] / 2, cab.SHELF_FRONT)

    def test_tower_camera_sees_handle_and_box(self):
        for seed in range(300):
            sc = cs.sample_open_door(np.random.default_rng(seed))
            for door in (0.0, -cab.TRAVEL):
                for z in (cab.HANDLE_BOTTOM, cab.HANDLE_TOP):
                    self.assertIsNotNone(in_view((cab.handle_x(True) + door, -0.03, z), sc.base_start), (seed, door, z))
            sc = cs.sample_shelf_pick(np.random.default_rng(seed))
            for dz in (-0.07, 0.07):
                self.assertIsNotNone(in_view(sc.box_pose()[:3] + [0, 0, dz], sc.base_start), seed)

    def test_centred(self):
        for cam in (tc.ZED_CABINET, tc.ZED_LEFT_SIDE, tc.ZED):
            big, (x, y) = tc.centred(cam)
            self.assertAlmostEqual(big.cx + 0.5, big.width / 2, delta=0.26)
            self.assertAlmostEqual(big.cy + 0.5, big.height / 2, delta=0.26)
            self.assertAlmostEqual(big.cx - x, cam.cx)
            self.assertAlmostEqual(big.cy - y, cam.cy)
            self.assertGreaterEqual(big.width - x, cam.width)
            self.assertGreaterEqual(big.height - y, cam.height)


if __name__ == "__main__":
    unittest.main()
