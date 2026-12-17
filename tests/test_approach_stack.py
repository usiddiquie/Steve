"""The approach-and-stack scene and the expert's numpy parts (``envs.approach_stack_scene``, the grasp choice of
``planning.approach_stack``, the task's outcome): no Isaac, no cuRobo.

    python -m unittest tests.test_approach_stack -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import approach_pick_scene as aps  # noqa: E402
from steve_il.envs import approach_stack_scene as ass  # noqa: E402
from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.planning import grasps  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402


class TestScene(unittest.TestCase):
    def test_samples(self):
        for seed in range(300):
            sc = ass.sample_scenario(np.random.default_rng(seed))
            c, t = np.array(sc.cube_xy_yaw[:2]), np.array(sc.target_xy_yaw[:2])
            self.assertTrue(ass.CUBE_GAP[0] - 1e-9 <= np.hypot(*(t - c)) <= ass.CUBE_GAP[1] + 1e-9)
            for xy in (c, t):
                self.assertTrue(aps.CUBE_X[0] <= xy[0] <= aps.CUBE_X[1] and abs(xy[1]) <= aps.CUBE_Y[1])
            # the midpoint where approach_pick has its cube, seen from the stop pose
            mid_y = (c[1] + t[1]) / 2 - sc.stop[1]
            self.assertTrue(ass.STOP_PAIR_Y[0] - 1e-9 <= mid_y <= ass.STOP_PAIR_Y[1] + 1e-9)
            self.assertAlmostEqual(pls.base_edge_gap(sc.stop), aps.STOP_GAP, delta=aps.STOP_GAP_NOISE + 1e-9)
            self.assertEqual([p.name for p in sc.prims()], [pls.TABLE_NAME, pls.CUBE_NAME, ass.TARGET_NAME])
            self.assertAlmostEqual(sc.target_prim().pose[2], sc.table_top_z + pls.CUBE_SIZE / 2)

    def test_stack_errors(self):
        t = ass.target_prim(0.2, 0.1, 0.3).pose
        on = np.array([0.2 + 0.01, 0.1, t[2] + pls.CUBE_SIZE, *geo.quat_from_yaw(0.3 + np.pi / 2 + 0.05)])
        e = ass.stack_errors(on, t)
        self.assertAlmostEqual(e["stack_err"], 0.01, places=6)
        self.assertAlmostEqual(e["stack_yaw_err"], 0.05, places=6)  # modulo 90 deg
        self.assertAlmostEqual(e["stack_height_err"], 0.0, places=6)
        self.assertTrue(ass.stacked(e))
        beside = on.copy()
        beside[0] += 0.06
        beside[2] = t[2]
        self.assertFalse(ass.stacked(ass.stack_errors(beside, t)))

    def test_outcome(self):
        sc = ass.sample_scenario(np.random.default_rng(1))
        t = sc.target_prim().pose
        on = np.array([*t[:2], t[2] + pls.CUBE_SIZE, *t[3:]])
        self.assertTrue(tasks.approach_stack_outcome(sc, on, wbc.DONE, t)["success"])
        self.assertFalse(tasks.approach_stack_outcome(sc, on, wbc.RETREAT, t)["success"])  # not finished
        task = tasks.get("approach_stack")
        self.assertTrue(task.has_target and task.drives)
        self.assertFalse(tasks.get("approach_pick").has_target)


class TestGraspChoice(unittest.TestCase):
    def test_closing_line_off_the_target(self):
        from steve_il.planning.approach_stack import MIN_CLOSING_ANGLE, grasp_clear_of

        for yaw, ang in ((0.0, 0.0), (0.3, 0.3), (0.2, 1.4), (-0.6, 2.5)):
            cube = pls.cube_prim(0.2, 0.0, yaw)
            cands = grasps.topdown_grasps(cube, pls.TABLE_TOP_Z)
            target = cube.pose[:2] + 0.12 * np.array([np.cos(ang), np.sin(ang)])
            ok = grasp_clear_of(cands, cube.pose, target)
            self.assertEqual(len(ok), 2)  # one closing line of the two: both wrist directions
            for i in ok:
                off = abs(np.sin(grasps.closing_yaw_of(cands[i][3:]) - ang))
                self.assertGreaterEqual(off, np.sin(MIN_CLOSING_ANGLE) - 1e-9)


if __name__ == "__main__":
    unittest.main()
