"""approach_pick_side without Isaac Sim: the scene's geometry, the tower camera and the two-camera policy.

    python -m unittest tests/test_approach_pick_side.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real")]

from kinematics import Chain  # noqa: E402

from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.envs import approach_pick_scene as aps  # noqa: E402
from steve_il.envs import approach_pick_side_scene as ss  # noqa: E402
from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import tower_camera as tc  # noqa: E402

CHAIN = Chain((ROOT / "assets/steve/urdf/steve_minimal.urdf").read_text(), "base_link", "ur5e_tool0")
TOWER = Chain((ROOT / "assets/steve/urdf/steve_minimal.urdf").read_text(), "base_link", tc.MOUNT_LINK).fk({})


def tcp_pose(arm):
    T = CHAIN.fk(dict(zip(n.ARM_JOINTS, arm)))
    return np.array([*(T[:3, 3] + T[:3, :3] @ np.array(n.TCP_OFFSET)), *geo.quat_from_matrix(T[:3, :3])])


def tower_pixel(p_world, base, cam=tc.ZED):
    """(u, v, depth) in the policy's tower image."""
    p = geo.world_to_base(np.array([*p_world, 1, 0, 0, 0]), base)[:3]
    return cam.project(TOWER[:3, :3].T @ (p - TOWER[:3, 3]))


class SceneTest(unittest.TestCase):
    def test_right_side_faces_the_table(self):
        right = geo.base_to_world(np.array([0, -1.0, 0, 1, 0, 0, 0]), (0, 0, -ss.FRONT_YAW))[:3]
        np.testing.assert_allclose(right, [1, 0, 0], atol=1e-9)

    def test_scenarios(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            sc = ss.sample_scenario(rng)
            self.assertTrue(ss.START_GAP[0] - 1e-9 <= ss.edge_gap(sc.base_start) <= ss.START_GAP[1] + 1e-9)
            self.assertAlmostEqual(ss.edge_gap(sc.stop), ss.STOP_GAP, delta=ss.STOP_GAP_NOISE + 1e-9)
            base, stop = np.array(sc.base_start), np.array(sc.stop)  # a straight drive never gets near the curve
            self.assertGreater(min(ss.curve_gap(base + f * (stop - base)) for f in np.linspace(0, 1, 15)), 0.2)
            self.assertLessEqual(abs(ss.front_yaw(sc.base_start[2])), ss.START_YAW[1] + 1e-9)

    def test_arm_poses(self):
        look = ss.front_to_base([ss.LOOK_REACH, ss.ARM_SIDE, pls.TABLE_TOP_Z + aps.LOOK_HOVER, *aps.look_quat(aps.LOOK_TILT)])
        for arm, goal in ((ss.ARM_START, ss.front_to_base(ss.start_goal_front(pls.TABLE_TOP_Z))), (ss.ARM_LOOK, look)):
            p = tcp_pose(arm)
            np.testing.assert_allclose(p[:3], goal[:3], atol=2e-3)
            self.assertGreater(abs(float(p[3:] @ goal[3:])), 1 - 1e-5)

    def test_tower_camera_always_has_the_cube(self):
        """From the start through the lift, the cube stays inside the crop the policy gets, wherever that is cut."""
        rng = np.random.default_rng(1)
        ch, cw = 132, 236
        for _ in range(200):
            sc = ss.sample_scenario(rng)
            top = np.array([*sc.cube_xy_yaw[:2], sc.table_top_z + pls.CUBE_SIZE])
            a, b = np.array(sc.base_start), np.array(sc.stop)
            points = [(top, a + f * (b - a)) for f in np.linspace(0, 1, 11)] + [(top + [0, 0, pls.LIFT_HEIGHT], b)]
            for p, base in points:
                u, v, z = tower_pixel(p, base)
                self.assertGreater(z, 0)
                self.assertTrue(tc.WIDTH - cw <= u <= cw - 1, u)
                self.assertTrue(tc.HEIGHT - ch <= v <= ch - 1, v)

    def test_tower_camera_matches_the_rectifier(self):
        from steve_il.perception.zed_depth import Rectifier

        K = Rectifier().K
        np.testing.assert_allclose([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                                   [tc.ZED_LEFT.fx, tc.ZED_LEFT.fy, tc.ZED_LEFT.cx, tc.ZED_LEFT.cy], atol=1e-3)


class PolicyTest(unittest.TestCase):
    def test_packed_frames(self):
        from steve_il.policy import data as pdata

        rng = np.random.default_rng(0)
        mask, depth = rng.integers(0, 4, (9, 144, 256)).astype(np.uint8), rng.integers(0, 8000, (9, 144, 256)).astype(np.uint16)
        f = pdata.PackedFrames(11)
        f.put(2, mask, depth)
        m, d = f.get([10, 2, 2, 5])
        np.testing.assert_array_equal(m.numpy(), mask[[8, 0, 0, 3]])
        np.testing.assert_array_equal(d.numpy(), depth[[8, 0, 0, 3]])

    def test_policy_two_cameras(self):
        import torch

        from steve_il.policy import data as pdata
        from steve_il.policy.model import FlowMatchingPolicy, PolicyConfig

        torch.manual_seed(0)
        cfg = PolicyConfig(task="approach_pick_side", image_mode="masks_two", crop=(88, 116), crop_tower=(132, 236))
        p = FlowMatchingPolicy(cfg).eval()
        wrist, tower = torch.zeros(2, 2, 3, 88, 116), torch.zeros(2, 2, 3, 132, 236)
        tower[1, :, 0, 60:66, 100:106] = 1  # only the second sample's tower camera sees the cube
        low = torch.zeros(2, 2, pdata.LOWDIM_DIM)
        c = p.condition((wrist, tower), low).reshape(2, 2, -1)
        self.assertEqual(c.shape[-1], 2 * (64 + 1) + pdata.LOWDIM_DIM)
        self.assertEqual(c[:, 0, 64].tolist(), [-1, -1])
        self.assertEqual(c[:, 0, 129].tolist(), [-1, 1])
        self.assertEqual(p.sample((wrist, tower), low).shape, (2, cfg.horizon, pdata.ACTION_DIM))
        q = FlowMatchingPolicy.from_checkpoint(p.checkpoint()).eval()
        torch.testing.assert_close(q.condition((wrist, tower), low), p.condition((wrist, tower), low))
        self.assertTrue(torch.isfinite(p.loss((wrist, tower), low, torch.zeros(2, cfg.horizon, pdata.ACTION_DIM))))

    def test_dataset_array_names(self):
        self.assertNotEqual(ds.TOWER_MASK, ds.MASK)


if __name__ == "__main__":
    unittest.main()
