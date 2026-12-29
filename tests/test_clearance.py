"""The robot program's watch on the wrist camera and the robot's body (real/clearance.py)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real")]

import cabinet_bridge as cb  # noqa: E402
import clearance  # noqa: E402
from kinematics import Chain  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402


class TestClearance(unittest.TestCase):
    def setUp(self):
        self.c = clearance.Clearance()

    def test_the_arm_stands_where_the_urdf_has_it(self):
        chain = Chain((ROOT / "assets/steve/urdf/steve_minimal.urdf").read_text(), "base_link", "ur5e_wrist_3_link")
        for q in np.random.default_rng(0).uniform(-3, 3, (20, 6)):
            np.testing.assert_allclose(self.c.links(q)[5], chain.fk(dict(zip(n.ARM_JOINTS, q))), atol=1e-9)

    def test_rest_is_clear(self):
        self.assertIsNone(self.c.problem([cb.ARM_REST]))

    def test_the_forearm_reaches_the_camera(self):
        """Turning the hand's last joint swings the camera round the wrist; with the hand tilted back it meets the forearm."""
        worst = {}
        for a in np.linspace(-np.pi, np.pi, 73):
            for tilt in np.linspace(-1.5, 1.5, 13):
                q = cb.ARM_REST + [0, 0, 0, 0, tilt, a]
                for k, d in self.c.distances(q).items():
                    if d < worst.get(k, (9,))[0]:
                        worst[k] = (d, q)
        self.assertLess(worst["forearm"][0], 0.0)
        self.assertIn("wrist camera", self.c.problem([cb.ARM_REST, worst["forearm"][1]]))

    def test_the_arm_reaches_the_body(self):
        q = min((cb.ARM_REST + [0, a, b, 0, 0, 0] for a in np.linspace(-1.5, 1.5, 13) for b in np.linspace(-1, 1, 9)),
                key=lambda q: self.c.distances(q)["body"])
        self.assertLess(self.c.distances(q)["body"], 0.0)
        self.assertIsNotNone(self.c.problem([q]))


if __name__ == "__main__":
    unittest.main()
