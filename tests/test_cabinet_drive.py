"""The base's way to the cabinet on the robot: distances, speed cap and stops, against a simulated base (no ROS)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real")]

import cabinet_drive as cd  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402

ORIGIN = np.array([1.3, -0.4, 0.7])  # the cabinet's frame in the odometry's


def odom(world):
    return np.array([*cd.to_odom(world[:2], ORIGIN), cd.turned(world[2] + ORIGIN[2])])


def seen(world):
    """What the camera measures from there: the handle and the front, base_link."""
    h = cd.to_base([cab.handle_x(True), -0.028], world)
    # the front, y = 0, at the handle's x in base_link
    c, s = np.cos(world[2]), np.sin(world[2])
    y = (-world[1] - s * h[0]) / c
    return np.array([*h, 0.78]), np.array([y, -world[2]])


def drive(d, world, twist, seconds=10.0, delay=0.0, moves=True):
    """The base under the same twist all the time, ``delay`` s late -> where it is, and why it was stopped."""
    world, queue = np.array(world, float), [np.zeros(3)] * round(delay / cd.PERIOD)
    for k in range(round(seconds / cd.PERIOD)):
        now = k * cd.PERIOD
        if k % 16 == 0:
            d.run(now, np.tile(twist, (8, 1)), 0.1)
        t, why = d.tick(now, odom(world))
        if why:
            return world, why
        queue.append(t)
        t = queue.pop(0)
        if moves:
            c, s = np.cos(world[2]), np.sin(world[2])
            world += cd.PERIOD * np.array([c * t[0] - s * t[1], s * t[0] + c * t[1], t[2]])
    return world, d.locked


class TestGap(unittest.TestCase):
    def test_as_in_the_simulation(self):
        for seed in range(40):
            rng = np.random.default_rng(seed)
            sc = cs.sample_cabinet_full(rng)
            d = cd.Drive()
            self.assertIsNone(d.measured(*seen(sc.base_start), odom(sc.base_start)))
            for w in (sc.base_start, sc.stop):  # the odometry carries it on
                self.assertAlmostEqual(d.gap(odom(w)), cs.gap(w), places=6)
                handle, front = d.now(odom(w))
                want = seen(w)
                np.testing.assert_allclose(handle, want[0], atol=1e-6)
                np.testing.assert_allclose(front, want[1], atol=1e-6)

    def test_camera_against_odometry(self):
        d, w = cd.Drive(), np.array([cs.STOP_X, -1.2, 0.05])
        self.assertIsNone(d.measured(*seen(w), odom(w)))
        self.assertIsNone(d.measured(np.full(3, np.nan), np.full(2, np.nan), odom(w)))
        near = w + [0.02, 0.03, 0]
        self.assertIsNone(d.measured(*seen(near), odom(w)))
        self.assertIn("odometry", d.measured(*seen(w + [0.0, 0.2, 0]), odom(w)))


class TestStops(unittest.TestCase):
    def ready(self, w, **kw):
        d = cd.Drive(**kw)
        d.measured(*seen(w), odom(w))
        return d

    def test_never_closer_than_the_stop_gap(self):
        for delay in (0.0, 0.5):
            for yaw in (-0.17, 0.0, 0.17):
                w = (cs.STOP_X, cs.base_y(1.0, yaw), yaw)
                end, why = drive(self.ready(w), w, [0.0, 0.6, 0.0], delay=delay)
                self.assertIn("from the cabinet", why)
                self.assertGreater(cs.gap(end), cd.STOP_GAP - 0.005, (delay, yaw))
                self.assertLess(cs.gap(end), cd.STOP_GAP + 0.03)

    def test_turning_towards_it_stops_the_run(self):
        w = (cs.STOP_X, cs.base_y(0.47), 0.0)
        _, why = drive(self.ready(w), w, [0.0, 0.0, 0.3])
        self.assertIn("from the cabinet", why)

    def test_no_measurement_no_odometry(self):
        d = cd.Drive()
        d.run(0.0, np.tile([0, 0.2, 0], (8, 1)), 0.1)
        t, why = d.tick(0.0, odom((0, -1.3, 0)))
        self.assertFalse(t.any())
        self.assertIn("unknown", why)
        d = self.ready((0, -1.3, 0))
        self.assertIn("unknown", d.tick(0.0, None)[1])

    def test_sideways_and_not_following(self):
        w = (cs.STOP_X, cs.base_y(0.9), 0.0)
        end, why = drive(self.ready(w, max_drive=0.15), w, [0.2, 0.0, 0.0])
        self.assertIn("drove", why)
        self.assertLess(np.hypot(end[0] - w[0], end[1] - w[1]), 0.2)
        _, why = drive(self.ready(w), w, [0.0, 0.2, 0.0], moves=False)
        self.assertIn("does not follow", why)

    def test_scanner_and_lock(self):
        w = (cs.STOP_X, cs.base_y(0.9), 0.0)
        d = self.ready(w)
        d.run(0.0, np.tile([0, 0.2, 0], (8, 1)), 0.1)
        self.assertTrue(d.tick(0.0, odom(w))[0].any())
        self.assertFalse(d.tick(0.05, odom(w), scan=0.2)[0].any())
        self.assertIn("scanner", d.locked)
        self.assertFalse(d.tick(0.1, odom(w))[0].any())  # for good

    def test_the_chunk_runs_out(self):
        w = (cs.STOP_X, cs.base_y(0.9), 0.0)
        d = self.ready(w)
        d.run(0.0, np.tile([0, 0.2, 0], (8, 1)), 0.1)
        self.assertTrue(d.wanted(0.8 + cd.HOLD - 0.01).any())
        self.assertFalse(d.wanted(0.8 + cd.HOLD + 0.01).any())
        d.run(2.0, np.tile([0.005, 0.01, 0.01], (8, 1)), 0.1)
        self.assertFalse(d.wanted(2.1).any())  # too slow to mean anything


if __name__ == "__main__":
    unittest.main()
