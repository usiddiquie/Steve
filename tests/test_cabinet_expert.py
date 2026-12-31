"""The cabinet tasks' scripted experts and their policy input (no simulator)."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.planning import arm_ik  # noqa: E402
from steve_il.planning import cabinet_expert as ce  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy import rollout  # noqa: E402
from steve_il.policy.model import FlowMatchingPolicy, PolicyConfig  # noqa: E402


class TestArmIk(unittest.TestCase):
    def test_ik_inverts_fk(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            q = np.array(cs.ARM_REST) + rng.uniform(-0.3, 0.3, 6)
            near, err = arm_ik.ik(arm_ik.fk(q), q + rng.uniform(-0.05, 0.05, 6))
            self.assertLess(err, 1e-4)
            np.testing.assert_allclose(near, q, atol=1e-2)


class TestPaths(unittest.TestCase):
    def test_every_start_has_a_path(self):
        for name, sample in (("open_door", cs.sample_open_door), ("shelf_pick", cs.sample_shelf_pick)):
            task = tasks.get(name)
            for seed in range(6):
                sc = sample(np.random.default_rng(seed))
                args = task.expert_reset_args(sc, sc.cube_prim(), sc.base_start, sc.arm_start, 1.0)
                qs, phases, goals = ce.plan(*args[:3])
                q = np.array([sc.arm_start, *qs])
                self.assertLessEqual(np.abs(np.diff(q, axis=0)).max() * 30, ce.JOINT_SPEED + 1e-6)
                self.assertEqual(len(qs), len(phases))

    def test_the_fingers_stay_off_the_door_and_the_handle(self):
        moves = ce.open_door_moves(0.0)
        tips = [m.goal[1, 3] + ce.OPEN_TIP for m in moves]
        self.assertLess(max(tips), -0.005)  # the door's face is y = 0
        for m in moves[1:3]:
            tip = m.goal[:3, 3] + m.goal[:3, 2] * ce.OPEN_TIP
            for side in (1, -1):  # both fingertips stay off the door, and reach behind the bar
                y = tip[1] + side * m.goal[1, 0] * ce.OPEN_HALF
                self.assertLess(y, -0.005)
                self.assertGreater(y, -cab.HANDLE_OUT + 0.008)
        beside = moves[1].goal[0, 3] + moves[1].goal[0, 2] * ce.OPEN_TIP - cab.handle_x(True)
        self.assertGreater(beside + ce.OPEN_HALF - cab.HANDLE_WIDTH / 2, 0.025)
        self.assertGreater(ce.OPEN_HALF - beside - cab.HANDLE_WIDTH / 2, 0.025)


class TestOutcome(unittest.TestCase):
    def test_open_door(self):
        t = tasks.get("open_door")
        sc = t.sample(np.random.default_rng(1))
        self.assertTrue(t.outcome(sc, sc.box_pose(), "done", [-0.48])["success"])
        self.assertFalse(t.outcome(sc, sc.box_pose(), "done", [-0.30])["success"])
        moved = sc.box_pose() + np.array([0.05, 0, 0, 0, 0, 0, 0])
        self.assertFalse(t.outcome(sc, moved, "done", [-0.48])["success"])

    def test_shelf_pick_judge(self):
        t = tasks.get("shelf_pick")
        sc = t.sample(np.random.default_rng(1))
        out = sc.box_pose()
        out[1], out[2] = -0.10, out[2] + 0.05
        j = rollout.CabinetJudge(t, sc, 30.0)
        self.assertIsNone(j.update(sc.box_pose(), True, [sc.door]))
        for _ in range(21):
            over = j.update(out, True, [sc.door])
        self.assertEqual(over, "done")
        self.assertTrue(j.result(out, True, [sc.door])["success"])
        self.assertFalse(j.result(out, True, [sc.door + 0.05])["success"])  # the door was pushed


class TestInput(unittest.TestCase):
    def test_masks_cabinet(self):
        mask = torch.zeros(1, 20, 30, dtype=torch.uint8)
        mask[0, 5:9, 5:9], mask[0, 2:12, 20] = ds.MASK_CUBE, ds.MASK_TARGET
        depth = torch.full((1, 20, 30), 1500, dtype=torch.int32)
        x = pdata.tower_image_tensor(mask, depth, "masks_cabinet")
        self.assertEqual(x.shape, (1, 3, 20, 30))
        self.assertEqual((int(x[0, 0].sum()), int(x[0, 1].sum())), (16, 10))
        self.assertAlmostEqual(float(x[0, 2].sum()), 26 * 0.5, places=3)

    def test_depth_of_the_whole_cabinet(self):
        mask = torch.zeros(1, 20, 30, dtype=torch.uint8)
        mask[0, :, :25], mask[0, 5:9, 5:9], mask[0, 2:12, 20] = ds.MASK_TABLE, ds.MASK_CUBE, ds.MASK_TARGET
        depth = torch.full((1, 20, 30), 1300, dtype=torch.int32)
        x = pdata.tower_image_tensor(mask, depth, "masks_cabinet", cabinet_depth=True)
        self.assertEqual((int(x[0, 0].sum()), int(x[0, 1].sum())), (16, 10))  # the masks as without
        self.assertAlmostEqual(float(x[0, 2].sum()), 20 * 25 * 0.5, places=2)  # half way from 0.6 to 2.0 m

    def test_cabinet_mask_noise(self):
        from steve_il.perception.tower_view import heights
        from steve_il.robots import tower_camera as tcam

        depth = torch.full((4, 144, 256), 1000, dtype=torch.int32)
        depth[:, :72] = 700
        mask = torch.full((4, 144, 256), ds.MASK_TABLE, dtype=torch.uint8)
        mask[:, 60:70, 240:250] = ds.MASK_CUBE
        draws = torch.tensor([[0.9, 0.9, 0.9, 0.5], [0.0, 0.9, 0.9, 0.5], [0.9, 0.0, 0.9, 0.5], [0.9, 0.9, 0.0, 0.0]])
        m = pdata.cabinet_mask_noise(mask, depth, draws)
        z = heights(depth[0].numpy() / 1000.0, tcam.ZED_CABINET)
        table = mask[0].numpy() == ds.MASK_TABLE
        self.assertTrue(torch.equal(m[0], mask[0]))
        np.testing.assert_array_equal((m[1] == 0).numpy(), table & (z > pdata.CABINET_TOP_Z))
        np.testing.assert_array_equal((m[2] == 0).numpy(), table & (z < pdata.CABINET_BLOCKS_Z))
        self.assertTrue((m[1] == 0).any())
        self.assertEqual(int((m[3] == 0).any(0).sum()), 25)  # the right tenth of the picture
        self.assertTrue(((m == ds.MASK_CUBE) == (mask == ds.MASK_CUBE)).all())  # the box stays

    def test_policy_with_only_the_joints(self):
        p = FlowMatchingPolicy(PolicyConfig(crop=(88, 116), crop_tower=(132, 236), image_mode="masks_cabinet", task="open_door",
                                            cabinet_depth=True, joints_only=True))
        images = torch.rand(2, 2, 3, 88, 116), torch.rand(2, 2, 3, 132, 236)
        self.assertEqual(p.sample(images, torch.rand(2, 2, 7), steps=2).shape, (2, 16, pdata.ACTION_DIM))
        q = PolicyConfig.from_dict(p.cfg.to_dict())
        self.assertTrue(q.cabinet_depth and q.joints_only)

    def test_noise_does_not_shrink_the_handle_away(self):
        mask = torch.zeros(400, 40, 60, dtype=torch.uint8)
        mask[:, 10:30, 30] = ds.MASK_TARGET
        m, _ = pdata.mask_noise(mask, torch.full(mask.shape, 1000, dtype=torch.int32), target=True, edge=(1.0, 0.0),
                                generator=torch.Generator().manual_seed(0))
        gone = float((~(m == ds.MASK_TARGET).flatten(1).any(1)).float().mean())
        self.assertLess(gone, 0.1)  # only the misses

    def test_policy_runs(self):
        p = FlowMatchingPolicy(PolicyConfig(crop=(88, 116), crop_tower=(132, 236), image_mode="masks_cabinet", task="open_door"))
        images = torch.rand(2, 2, 3, 88, 116), torch.rand(2, 2, 3, 132, 236)
        self.assertEqual(p.sample(images, torch.rand(2, 2, pdata.LOWDIM_DIM), steps=2).shape, (2, 16, pdata.ACTION_DIM))


if __name__ == "__main__":
    unittest.main()
