"""real/table_gap.gap_after: the footprint's gap to the table's edge line after the base moved."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "real"))
import table_gap as tg  # noqa: E402


def by_corners(dist, yaw, moved, front_x, half_width):
    """The same from the footprint's corners: the nearest one's distance to the line, in the frame of the start."""
    normal = np.array([np.cos(yaw), -np.sin(yaw)])
    x, y, turn = moved
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    corners = [R @ [front_x, s * half_width] + [x, y] for s in (-1, 1)]
    return min(dist - normal @ c for c in corners)


class TestGapAfter(unittest.TestCase):
    def test_against_the_corners(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            dist, yaw = rng.uniform(1.0, 1.5), rng.uniform(-0.35, 0.35)
            moved = (rng.uniform(-0.1, 0.8), rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4))
            self.assertAlmostEqual(tg.gap_after(dist, yaw, moved, 0.29, 0.35), by_corners(dist, yaw, moved, 0.29, 0.35), 9)

    def test_plain_cases(self):
        self.assertAlmostEqual(tg.gap_after(1.26, 0.0, (0, 0, 0), 0.29, 0.35), 0.97)
        self.assertAlmostEqual(tg.gap_after(1.26, 0.0, (0.5, 0, 0), 0.29, 0.35), 0.47)
        self.assertAlmostEqual(tg.gap_after(1.26, 0.0, (0, 0.3, 0), 0.29, 0.35), 0.97)  # along the table: no closer

    def test_measured_yaw_convention(self):
        """The edge line as ``measure`` describes it (x = a + b y): a point on it has no distance left."""
        a, b = 1.3, 0.2
        yaw = np.arctan(b)
        dist = a * np.cos(yaw)
        for y in (-0.3, 0.0, 0.4):
            on = (a + b * y, y, -yaw)  # base_link on the line, squared up
            self.assertAlmostEqual(tg.gap_after(dist, yaw, on, 0.0, 0.0), 0.0, 9)


if __name__ == "__main__":
    unittest.main()
