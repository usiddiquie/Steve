"""close_door without a simulator: the scenarios, the plan, what counts as shut, the camera's view.

    python -m unittest tests.test_close_door -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real")]

import clearance  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.planning import cabinet_expert as ce  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.robots import tower_camera as tcam  # noqa: E402


class TestPlan(unittest.TestCase):
    def test_every_start(self):
        task, near = tasks.get("close_door"), clearance.Clearance()
        kinds = set()
        for seed in range(40):
            sc = task.sample(np.random.default_rng(seed))
            rest = np.abs(np.array(sc.arm_start) - cs.ARM_REST).max() < 0.05
            kinds.add((rest, sc.box_on_top))
            qs, phases, goals = ce.plan(*task.expert_reset_args(sc, sc.cube_prim(), sc.base_start, sc.arm_start, 1.0)[:3])
            tips = np.array([g[:3, 3] + g[:3, 2] * ce.OPEN_TIP for g in goals])
            push = np.array([p == wbc.CARRY for p in phases])
            if push.any():  # it ends with the door shut, never beyond, the tips between the door and the bar
                self.assertAlmostEqual(tips[push][-1, 0], ce.close_contact_x(ce.CLOSE_END), places=3)
                self.assertTrue((tips[push][-20:, 1] < 0).all() and (tips[push][-20:, 1] > -cab.HANDLE_OUT).all())
            self.assertLess(tips[-1, 1], -0.10)  # and the hand is back
            for q in qs[::15]:
                d = near.distances(q)
                self.assertGreater(min(d["forearm"], d["wrist1"]), 0.028, seed)
                self.assertGreater(min(d["body"], d["tower"]), 0.03, seed)
        self.assertGreaterEqual(len(kinds), 3)

    def test_pushes_from_the_left(self):
        for door in (-0.49, -0.2, 0.0):
            bar = cab.handle_x(True) + door - cab.HANDLE_WIDTH / 2
            self.assertLess(ce.close_contact_x(door) - ce.OPEN_HALF - 0.004, bar)  # the left finger's inside
            self.assertGreater(ce.close_contact_x(door) - ce.OPEN_HALF + 0.004, bar)

    def test_starts_where_the_full_run_ends(self):
        for seed in range(10):
            sc = cs.sample_close_door(np.random.default_rng(seed), after_full=True)
            end = ce.place_moves(sc.box_pose())[-1].goal
            tcp = ce.tcp_in_world(sc.base_start, sc.arm_start)
            self.assertTrue(sc.box_on_top and not sc.start_closed)
            self.assertLess(np.abs(tcp[:3, 3] - end[:3, 3]).max(), 0.031)


class TestOutcome(unittest.TestCase):
    def test_shut(self):
        task = tasks.get("close_door")
        sc = cs.sample_close_door(np.random.default_rng(0), after_full=True)
        self.assertAlmostEqual(sc.box_pose()[2], cab.TOP + cs.BOX_SIZE[2] / 2, places=2)
        for door, shift, want in ((-0.004, 0, True), (-0.03, 0, False), (0.0, 0.02, False)):
            box = sc.box_pose()
            box[0] += shift
            self.assertEqual(task.outcome(sc, box, wbc.DONE, np.array([door]))["success"], want)


class TestInput(unittest.TestCase):
    def test_the_wide_view(self):
        cam = tcam.cabinet_camera("close_door")
        self.assertIs(cam, tcam.ZED_FULL)
        foot = np.array([-0.115, 0.0, tcam.FOOT_Z])
        for seed in range(100):
            sc = cs.sample_close_door(np.random.default_rng(seed), after_full=False)
            x, y, yaw = sc.base_start
            c, s = np.cos(yaw), np.sin(yaw)
            points = [(cab.handle_x(True) + d, 0.0, z) for d in (-cab.TRAVEL, 0.0) for z in (cab.HANDLE_BOTTOM, cab.HANDLE_TOP)]
            for p in [*points, sc.box_pose()[:3] + [0, 0, 0.072]]:
                d = np.array(p) - [x, y, 0]
                u, v, z = cam.project(np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]]) - foot)
                self.assertTrue(5 <= u < 251 and 1 <= v < 143, (seed, p, u, v))
                self.assertTrue(pdata.FULL_DEPTH[0] < z < pdata.FULL_DEPTH[1], z)


if __name__ == "__main__":
    unittest.main()
