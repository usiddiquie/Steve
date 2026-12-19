"""Policy data and model (torch, CPU; skipped without torch)."""

import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

try:
    import torch

    from steve_il.policy import data as pdata
    from steve_il.policy import model as pmodel
    from steve_il.policy import rollout
except ImportError:  # plain python without torch
    torch = None


def fake_episode(n_rows=10, seed=0):
    """What ``dataset.read_episode`` returns, only the keys the policy reads."""
    rng = np.random.default_rng(seed)
    rows = np.arange(0, n_rows, 3)
    action = rng.uniform(-1, 1, (n_rows, 10)).astype(np.float32)
    grip = np.zeros(n_rows, np.float32)
    grip[5:8] = 0.4
    return {
        "t": np.arange(n_rows, dtype=np.float32) / 30,
        "action": action,
        "expert/arm_target": rng.normal(size=(n_rows, 6)).astype(np.float32),
        "expert/grip": grip,
        "obs/policy/arm_joint_pos": rng.normal(size=(n_rows, 6)).astype(np.float32),
        "obs/policy/gripper_pos": rng.normal(size=(n_rows, 1)).astype(np.float32),
        "obs/policy/base_pose": rng.normal(size=(n_rows, 3)).astype(np.float32),
        "obs/policy/base_odom_vel": rng.normal(size=(n_rows, 3)).astype(np.float32),
        "render/rows": rows.astype(np.int32),
        "render/wrist_rgb": rng.integers(0, 255, (len(rows), 128, 128, 3), dtype=np.uint8),
        "render/wrist_depth_mm": rng.integers(0, 3000, (len(rows), 128, 128)).astype(np.uint16),
        "attrs": {},
    }


@unittest.skipIf(torch is None, "torch not installed")
class TestData(unittest.TestCase):
    def test_episode_steps(self):
        e = fake_episode(10)  # rows 0..9 -> steps at rows 0, 3, 6, 9; the last step has one row
        s = pdata.episode_steps(e)
        self.assertEqual(s["action"].shape, (4, 10))
        np.testing.assert_allclose(s["action"][1, :3], e["action"][3:6, :3].mean(0), rtol=1e-6)
        np.testing.assert_allclose(s["action"][1, 3:9], e["expert/arm_target"][5])  # the step's last row
        np.testing.assert_allclose(s["action"][3, 3:9], e["expert/arm_target"][9])  # padded with the last row
        np.testing.assert_allclose(s["action"][3, :3], e["action"][9, :3], rtol=1e-6)
        np.testing.assert_array_equal(s["action"][:, 9], [0, 1, 1, 0])  # rows 5-7 close
        np.testing.assert_allclose(s["arm_q"][2], e["obs/policy/arm_joint_pos"][6])
        yaw = e["obs/policy/base_pose"][3, 2]
        np.testing.assert_allclose(s["lowdim"][1, 7:11], [*e["obs/policy/base_pose"][3, :2], np.sin(yaw), np.cos(yaw)],
                                   rtol=1e-6)
        self.assertEqual(s["lowdim"].shape, (4, pdata.LOWDIM_DIM))

    def test_chunk_indices(self):
        o, a = pdata.chunk_indices(5, 2, 4)
        np.testing.assert_array_equal(o[0], [0, 0])
        np.testing.assert_array_equal(o[3], [2, 3])
        np.testing.assert_array_equal(a[3], [3, 4, 4, 4])

    def test_relative_round_trip(self):
        a = torch.randn(2, 4, 10)
        q = torch.randn(2, 6)
        r = pdata.relative(a, q)
        torch.testing.assert_close(r[:, :, 3:9], a[:, :, 3:9] - q[:, None])
        torch.testing.assert_close(r[..., :3], a[..., :3])
        torch.testing.assert_close(pdata.absolute(r, q), a)

    def test_image_tensor(self):
        rgb = torch.tensor([[[[255, 0, 0]]]], dtype=torch.uint8)
        x = pdata.image_tensor(rgb, torch.tensor([[[1000]]]))
        self.assertEqual(x.shape, (1, 4, 1, 1))
        torch.testing.assert_close(x[0, :, 0, 0], torch.tensor([1.0, -1.0, -1.0, 0.0]))
        far = pdata.image_tensor(rgb, torch.tensor([[[0]]]))  # no hit = far
        self.assertEqual(far[0, 3, 0, 0].item(), 1.0)

    def test_depth_mm_tensor_matches_the_dataset(self):
        from steve_il.collect import dataset as ds

        d = np.array([0.5, 1.2345, np.inf, np.nan, 0.0, 0.0004, 1.0005], dtype=np.float32)
        np.testing.assert_array_equal(pdata.depth_mm_tensor(torch.as_tensor(d)).numpy(), ds.depth_to_mm(d))

    def test_normalizer(self):
        x = torch.randn(100, 3) * torch.tensor([1.0, 5.0, 0.0]) + 2
        for mode in ("minmax", "std"):
            n = pdata.Normalizer(3).fit(x, mode)
            torch.testing.assert_close(n.inverse(n(x)), x)
        n = pdata.Normalizer(3).fit(x, "minmax")
        self.assertAlmostEqual(n(x)[:, 0].max().item(), 1.0, places=5)
        self.assertAlmostEqual(n(x)[:, 0].min().item(), -1.0, places=5)

    def test_chunk_dataset(self):
        from steve_il.collect import dataset as ds

        with tempfile.TemporaryDirectory() as d, \
                unittest.mock.patch.object(ds, "read_episode", side_effect=lambda p: fake_episode(10, int(Path(p).stem))), \
                unittest.mock.patch.object(pdata.ChunkDataset, "_length", return_value=4), \
                unittest.mock.patch.object(pdata.ChunkDataset, "_image_shape", return_value=(128, 128)):
            data = pdata.ChunkDataset([Path(d) / "0", Path(d) / "1"], horizon=4)
        self.assertEqual(len(data), 8)
        b = data.batch(torch.tensor([5, 7]), crop=116, random_crop=True)
        self.assertEqual(b.images.shape, (2, 2, 4, 116, 116))
        self.assertEqual(b.action.shape, (2, 4, 10))
        s = pdata.episode_steps(fake_episode(10, 1))  # sample 5 = step 1 of episode 1
        np.testing.assert_allclose(b.action[0, 0, 3:9].numpy(), s["action"][1, 3:9] - s["arm_q"][1], rtol=1e-5)
        np.testing.assert_allclose(b.lowdim[0, 0].numpy(), s["lowdim"][0])  # previous step
        centre = data.batch(torch.tensor([4]), crop=116, random_crop=False)
        rgb = torch.as_tensor(s["rgb"][0, 6:122, 6:122])
        torch.testing.assert_close(centre.images[0, 1, :3], (rgb.float() / 255 * 2 - 1).movedim(-1, 0))


    def test_pick_lift_data(self):
        """A pick-lift episode: no base observations (zeros), 96 x 128 images, a rectangular crop, the near depth
        cut, colour jitter."""
        from steve_il.collect import dataset as ds

        def lift_episode(p):
            e = fake_episode(10, int(Path(p).stem))
            del e["obs/policy/base_pose"], e["obs/policy/base_odom_vel"]
            e["render/wrist_rgb"] = e["render/wrist_rgb"][:, :96]
            e["render/wrist_depth_mm"] = e["render/wrist_depth_mm"][:, :96]
            return e

        s = pdata.episode_steps(lift_episode("0"))
        np.testing.assert_array_equal(s["lowdim"][:, 7:], np.tile([0, 0, 0, 1, 0, 0, 0], (4, 1)))  # sin 0, cos 0
        with tempfile.TemporaryDirectory() as d, \
                unittest.mock.patch.object(ds, "read_episode", side_effect=lift_episode), \
                unittest.mock.patch.object(pdata.ChunkDataset, "_length", return_value=4), \
                unittest.mock.patch.object(pdata.ChunkDataset, "_image_shape", return_value=(96, 128)):
            data = pdata.ChunkDataset([Path(d) / "0", Path(d) / "1"], horizon=4, min_depth_mm=155)
        self.assertTrue(((data.depth == 0) | (data.depth >= 155)).all())
        b = data.batch(torch.tensor([1, 6]), crop=(88, 116), random_crop=True, jitter=True)
        self.assertEqual(b.images.shape, (2, 2, 4, 88, 116))
        self.assertTrue((b.images >= -1).all() and (b.images <= 1).all())
        c = data.batch(torch.tensor([1]), crop=(88, 116), random_crop=False)
        torch.testing.assert_close(c.images[0, 1, :3], pdata.image_tensor(
            pdata.center_crop(data.rgb[1], (88, 116)), torch.zeros(88, 116, dtype=torch.int32))[:3])

    def test_color_jitter(self):
        rgb = torch.full((64, 2, 8, 8, 3), 120, dtype=torch.uint8)
        out = pdata.color_jitter(rgb, torch.Generator().manual_seed(0))
        self.assertEqual(out.shape, rgb.shape)
        torch.testing.assert_close(out[:, 0], out[:, 1])  # the same for a sample's observation steps
        m = out.mean(dim=(1, 2, 3, 4))
        self.assertTrue(m.min() < 120 * 0.7 and m.max() > 120 * 1.1, (m.min(), m.max()))


@unittest.skipIf(torch is None, "torch not installed")
class TestModel(unittest.TestCase):
    def small(self):
        return pmodel.PolicyConfig(horizon=8, crop=64, down_dims=(32, 64, 128), time_embed=32)

    def test_shapes_and_checkpoint(self):
        torch.manual_seed(0)
        policy = pmodel.FlowMatchingPolicy(self.small())
        images = torch.randn(3, 2, 4, 64, 64)
        lowdim = torch.randn(3, 2, pdata.LOWDIM_DIM)
        action = torch.randn(3, 8, pdata.ACTION_DIM)
        loss = policy.loss(images, lowdim, action)
        self.assertEqual(loss.shape, ())
        loss.backward()
        policy.eval()
        out = policy.sample(images, lowdim, generator=torch.Generator().manual_seed(1))
        self.assertEqual(out.shape, (3, 8, pdata.ACTION_DIM))
        again = pmodel.FlowMatchingPolicy.from_checkpoint(policy.checkpoint()).eval()
        torch.testing.assert_close(again.sample(images, lowdim, generator=torch.Generator().manual_seed(1)), out)

    def test_learns_a_condition_dependent_chunk(self):
        """Two observations (different low-dim state), each with its own action chunk: after a short training each
        one's samples are clearly closer to its own chunk than to the other's."""
        torch.manual_seed(0)
        policy = pmodel.FlowMatchingPolicy(pmodel.PolicyConfig(horizon=8, crop=32, down_dims=(32, 64, 128),
                                                               time_embed=32))
        images = torch.zeros(2, 2, 4, 32, 32)
        lowdim = torch.tensor([-1.0, 1.0])[:, None, None].expand(2, 2, pdata.LOWDIM_DIM).clone()
        ramp = torch.linspace(-0.5, 0.5, 8)[:, None].expand(8, 10)
        action = torch.stack([ramp, -ramp])
        policy.lowdim_norm.fit(lowdim, "std")
        policy.action_norm.fit(action, "minmax")
        opt = torch.optim.AdamW(policy.parameters(), 2e-3)
        for _ in range(250):
            loss = policy.loss(images.repeat(8, 1, 1, 1, 1), lowdim.repeat(8, 1, 1), action.repeat(8, 1, 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        policy.eval()
        out = policy.sample(images.repeat(4, 1, 1, 1, 1), lowdim.repeat(4, 1, 1),
                            generator=torch.Generator().manual_seed(0)).reshape(4, 2, 8, 10).mean(0)
        own = (out - action).abs().mean(dim=(1, 2))
        other = (out - action.flip(0)).abs().mean(dim=(1, 2))
        self.assertTrue(bool((own < 0.4 * other).all()), (own, other))


@unittest.skipIf(torch is None, "torch not installed")
class TestRollout(unittest.TestCase):
    def test_action_queue(self):
        q = rollout.ActionQueue(n_exec=2, period=3)
        q.reset(np.zeros(6))
        self.assertTrue(q.empty)
        chunk = np.zeros((4, 10))
        chunk[:, 3:9] = np.arange(1, 5)[:, None] * 0.3  # targets 0.3, 0.6, ...
        chunk[:, 0] = [0.1, 0.2, 0.3, 0.4]
        chunk[:, 9] = [0, 1, 1, 1]
        q.push(chunk)
        twist, arm, closed = q.pop()
        np.testing.assert_allclose(arm[:, 0], [0.1, 0.2, 0.3])  # from the observed joints to the first target
        self.assertEqual(twist[0], 0.1)
        self.assertFalse(closed)
        twist, arm, closed = q.pop()
        np.testing.assert_allclose(arm[:, 0], [0.4, 0.5, 0.6])
        self.assertTrue(closed)
        self.assertTrue(q.empty)  # only n_exec of the chunk

    def test_action_queue_smooth(self):
        q = rollout.ActionQueue(n_exec=8, period=3, smooth=(0.5, 1.5))
        q.reset(np.zeros(6))
        chunk = np.zeros((16, 10))
        chunk[:, 3:9] = np.linspace(0.05, 0.8, 16)[:, None]  # 0.4 rad in the executed 8 steps: must take longer
        chunk[:, 0] = 0.8
        chunk[6:, 9] = 1
        q.push(chunk)
        steps = [q.pop() for _ in range(len(q.actions))]
        self.assertGreater(len(steps), 8)  # stretched
        arm = np.concatenate([s[1] for s in steps])
        np.testing.assert_allclose(arm[-1], chunk[7, 3:9], atol=1e-9)  # ends on the last executed target
        self.assertLess(np.abs(arm[1] - arm[0]).max(), np.abs(arm[len(arm) // 2] - arm[len(arm) // 2 - 1]).max())
        f = len(steps) / 8
        self.assertAlmostEqual(sum(s[0][0] for s in steps) * 1.0, 0.8 * 8, places=6)  # same ground: twist / f, f x long
        self.assertAlmostEqual(steps[0][0][0], 0.8 / f)
        self.assertTrue(steps[-1][2] and not steps[0][2])
        np.testing.assert_allclose(q.tail, chunk[8:, 3:9])

    def test_base_cap(self):
        """The base ends within base_cap.LOCK of the stop gap, never past it, whether it gets its twists at once or
        DELAY s late (1D: a base that accelerates at 0.5 and brakes at 1 m/s^2)."""
        from steve_il.policy import base_cap as bc
        self.assertEqual(bc.max_speed(0.0), 0.0)
        self.assertLess(bc.max_speed(0.05), bc.max_speed(0.1))
        np.testing.assert_allclose(bc.BaseCap(0.1)([0.0, 0.0, 0.3], 0.0), [0, 0, 0.3])  # turning kept
        tw = bc.BaseCap(0.1)([0.3, 0.4, 0.1], 0.05)
        self.assertAlmostEqual(tw[0] / tw[1], 0.75)  # direction kept
        for dt in (0.05, 0.1):
            for delay in (0.0, bc.DELAY):
                for want in (0.15, 0.25):
                    x, v, q, cap, locked = 0.0, 0.0, [0.0] * round(delay / dt), bc.BaseCap(dt), False
                    for _ in range(int(30 / dt)):
                        left = 0.6 - x
                        locked = locked or left <= bc.LOCK
                        q.append(0.0 if locked else float(cap([want, 0, 0], left)[0]))
                        tgt = q.pop(0)
                        for _ in range(10):
                            v = max(tgt, v - 0.1 * dt) if tgt < v else min(tgt, v + 0.05 * dt)
                            x += v * dt / 10
                    self.assertTrue(locked)
                    self.assertGreaterEqual(0.6 - x, -0.002, (dt, delay, want))
                    self.assertLessEqual(0.6 - x, bc.LOCK + 0.001, (dt, delay, want))

    def test_smooth_chunk_limits(self):
        from steve_il.policy import smooth_chunk as smc
        rng = np.random.default_rng(0)
        for _ in range(20):
            q0 = rng.uniform(-1, 1, 6)
            T = q0 + np.cumsum(rng.normal(0.03, 0.02, (8, 6)), 0)
            sc = smc.SmoothChunk(q0, T, 0.1, 0.5, 1.5)
            t = np.linspace(0, sc.duration, 2001)
            q, v, a = sc.at(t)
            np.testing.assert_allclose(q[0], q0, atol=1e-12)
            np.testing.assert_allclose(q[-1], T[-1], atol=1e-12)
            self.assertLessEqual(np.abs(v).max(), 0.5 + 1e-6)
            self.assertLessEqual(np.abs(a).max(), 1.5 + 1e-3)
            self.assertLess(np.abs(v[[0, -1]]).max(), 1e-9)  # at rest at both ends
            self.assertLess(np.abs(a[[0, -1]]).max(), 1e-9)
            np.testing.assert_allclose(np.gradient(q, t, axis=0)[5:-5], v[5:-5], atol=2e-3)
            self.assertGreaterEqual(sc.duration, 0.8 - 1e-9)

    def test_pick_sample(self):
        arm = np.zeros((3, 16, 6))
        arm[0] += 0.3
        arm[2] -= 0.05
        self.assertEqual(rollout.pick_sample(arm, None, 8), 1)  # the medoid
        self.assertEqual(rollout.pick_sample(arm, np.full((8, 6), 0.25), 8), 0)  # carries on the last chunk
        self.assertEqual(rollout.pick_sample(arm[:1], np.ones((8, 6)), 8), 0)

    def test_gripper_driver_follows_the_expert(self):
        from steve_il.collect import episode as epi
        from steve_il.envs import pick_place_scene as pps
        from steve_il.planning import whole_body_control as wbc

        sc = pps.sample_scenario(np.random.default_rng(3))
        schedule = epi.GripperSchedule(sc.cube_prim())
        driver = rollout.GripperDriver()
        for _ in range(60):
            self.assertAlmostEqual(driver.command(True), schedule.command(wbc.CLOSING, rollout.CONTROL_DT))
        self.assertEqual(driver.command(False), 0.0)
        self.assertEqual(driver.command(True), 0.0)  # a new close starts from open

    def test_judge(self):
        from steve_il.envs import pick_place_scene as pps

        start = pps.sample_scenario(np.random.default_rng(0)).cube_prim().pose
        place = pps.PickPlaceScenario.place_prim().pose
        j = rollout.Judge(start[2], max_time=5.0)
        self.assertIsNone(j.update(start, False))
        lifted = start.copy()
        lifted[2] += 0.1
        j.update(lifted, True)
        self.assertTrue(j.t_picked is not None)
        j.update(place, True)  # on the target, still held
        self.assertIsNone(j.over)
        for _ in range(9):
            self.assertIsNone(j.update(place, False))
        self.assertEqual(j.update(place, False), "placed")  # open for 1 s
        self.assertTrue(j.result(place, False)["success"])
        self.assertFalse(j.result(place, True)["success"])  # still holding it

        j = rollout.Judge(start[2])
        floor = start.copy()
        floor[2] = 0.025
        self.assertEqual(j.update(floor, False), "dropped")
        j = rollout.Judge(start[2], max_time=0.3)
        self.assertEqual([j.update(start, False) for _ in range(3)], [None, None, "timeout"])
        self.assertFalse(j.result(start, False)["success"])

    def test_lift_judge(self):
        start = np.array([0.7, 0.0, 0.74, 1, 0, 0, 0])
        up = start.copy()
        up[2] += 0.28
        j = rollout.LiftJudge(start[2], lift_success=0.25, max_time=10.0)
        self.assertIsNone(j.update(start, False))
        overs = [j.update(up, True) for _ in range(20)]
        self.assertEqual(overs[:19], [None] * 19)
        self.assertEqual(overs[19], "lifted")  # held up for 2 s
        self.assertTrue(j.result(up, True)["success"])
        self.assertFalse(j.result(start, False)["success"])  # dropped back during the final settle
        down = start.copy()
        down[2] -= 0.2
        self.assertEqual(rollout.LiftJudge(start[2], 0.25).update(down, False), "dropped")


if __name__ == "__main__":
    unittest.main()
