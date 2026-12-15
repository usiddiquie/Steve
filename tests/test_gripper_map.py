"""The real <-> simulated gripper map (``robots.gripper``, measured 2026-12-15): plain numpy.

    python -m unittest tests.test_gripper_map -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from steve_il.robots import gripper as g  # noqa: E402


class GripperMapTest(unittest.TestCase):
    def test_monotonic_and_in_range(self):
        self.assertTrue(np.all(np.diff(g._REAL_READING) > 0) and np.all(np.diff(g._SIM_THETA) > 0))
        self.assertLessEqual(g._SIM_THETA[-1], 0.8)
        np.testing.assert_allclose(g._REAL_READING, g._REAL_COUNT / 255 * g.REAL_CLOSED, atol=0.02)  # URCap ~count

    def test_round_trip(self):
        for r in np.linspace(g._REAL_READING[0], g._REAL_READING[-1] - 1e-6, 20):  # at the end: fully closed
            self.assertAlmostEqual(g.real_command_from_sim(g.sim_angle_from_real(r)), r, places=9)

    def test_ends(self):
        self.assertEqual(g.real_command_from_sim(g.GRIP_TARGET) < g.REAL_CLOSED, True)
        self.assertEqual(g.real_command_from_sim(0.8), g.REAL_CLOSED)
        self.assertLess(g.sim_angle_from_real(0.0), 0.05)  # open is open

    def test_holding_the_real_cube(self):
        # the real gripper read 0.323 rad on the 5 cm cube: in the sim's terms a bit past where its pads meet 5 cm
        th = g.sim_angle_from_real(0.323)
        self.assertTrue(g.finger_angle_for_width(0.05) < th < g.finger_angle_for_width(0.05) + 0.06, th)


if __name__ == "__main__":
    unittest.main()
