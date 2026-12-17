"""The approach-and-stack scene and the expert's numpy parts (``envs.approach_stack_scene``: scenes, carry poses;
the task's outcome): no Isaac, no cuRobo.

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
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402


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


class TestCarryPoses(unittest.TestCase):
    """The red cube is in view where the policy has to find it (D435i, centre of its top)."""

    def pixel(self, tcp, target):
        top = target.pose[:3] + np.array([0, 0, pls.CUBE_SIZE / 2])
        tool = geo.quat_rotate(geo.quat_conj(tcp[3:]), top - tcp[:3]) + np.array([*n.TCP_OFFSET[:2], n.TCP_OFFSET_Z])
        return wcam.D435I.project(tool)

    def test_red_cube_in_view(self):
        for seed in range(300):
            sc = ass.sample_scenario(np.random.default_rng(seed))
            t = sc.target_prim()
            u, v, _ = self.pixel(ass.carry_look(sc.stop, sc.table_top_z), t)
            self.assertTrue(0 < u < wcam.D435I.width and 0 < v < wcam.D435I.height, (seed, u, v))
            place = np.array([*t.pose[:2], t.pose[2] + pls.CUBE_SIZE, *grasps.topdown_quat(t.yaw)])
            u, v, _ = self.pixel(ass.align_pose(place), t)
            self.assertTrue(10 < u < wcam.D435I.width - 10 and 5 < v < wcam.D435I.height / 2, (seed, u, v))

    def test_align_pose(self):
        place = np.array([0.2, 0.1, 0.8, *grasps.topdown_quat(0.4)])
        a = ass.align_pose(place)
        self.assertAlmostEqual(a[2] - place[2], ass.ALIGN_UP)
        self.assertAlmostEqual(float(np.hypot(*(a - place)[:2])), ass.ALIGN_BACK)
        self.assertTrue(np.allclose(a[3:], place[3:]))


if __name__ == "__main__":
    unittest.main()
