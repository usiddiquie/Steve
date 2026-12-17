"""The approach_pick server session (``policy.serve``) with a fake policy and a fake masker: no models, no GPU.

    python -m unittest tests.test_serve -v
"""

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.collect.dataset import MASK_CUBE, MASK_TABLE, MASK_TARGET  # noqa: E402
from steve_il.envs import approach_pick_scene as aps  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy import serve  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import gripper as grip  # noqa: E402

H, W = 96, 128


@dataclass
class Cfg:
    obs_horizon: int = 2
    n_action_steps: int = 3
    crop: tuple = (88, 120)
    min_depth_mm: int = 155
    image_mode: str = "masks"


class FakePolicy:
    def __init__(self):
        self.cfg = Cfg()
        self.seen = []  # (images, lowdim) per call

    def sample(self, images, lowdim, steps=None, generator=None):
        self.seen.append((images, lowdim))
        chunk = torch.zeros(1, 16, pdata.ACTION_DIM)
        chunk[0, :, pdata.BASE] = torch.tensor([2.0, 0.0, 0.0])  # beyond the normalised range
        chunk[0, :, pdata.ARM] = 0.01 * torch.arange(16)[:, None]  # relative arm targets
        chunk[0, 2:, pdata.GRIPPER] = 1.0
        return chunk


class FakeMasker:
    """The "JPEG" is the frame index; the cube mask grows with it."""

    def __init__(self):
        self.seen, self.resets = [], 0

    def reset(self):
        self.resets += 1

    def step(self, image):
        i = int(image)
        self.seen.append(i)
        labels = np.full((H, W), MASK_TABLE, np.uint8)
        labels[:i + 1, :i + 1] = MASK_CUBE
        return None, labels, {"cube": 2, "table": 2}


def frame(i, depth_mm=1000):
    return {"index": np.int64(i), "jpeg": np.int64(i), "depth_mm": np.full((H, W), depth_mm, np.uint16),
            "arm_q": np.full(6, 0.1 * i), "gripper_reading": np.float64(0.0), "odom": np.array([0.1 * i, 0.0, 0.0])}


def session():
    policy, masker = FakePolicy(), FakeMasker()
    return serve.ApproachSession(policy, masker, "cpu", decode=lambda j: j), policy, masker


class TestBaseTwist(unittest.TestCase):
    def test_scaled_down_as_a_whole(self):
        t = serve.base_twist(np.array([[1.0, 0.0, 0.0], [0.1, 0.1, 0.0], [0.5, 0.0, 1.0], [-3.0, 0.0, 0.0]]))
        np.testing.assert_allclose(t[0], [aps.APPROACH_SPEED[0], 0, 0])
        np.testing.assert_allclose(t[1], [0.08, 0.08, 0.0])  # within the limits: unchanged (x SIM_MAX_SPEED)
        # 0.4 m/s and 1.0 rad/s: the yaw is 2x over, the x 1.6x: both halved, the direction kept
        np.testing.assert_allclose(t[2], [0.2, 0.0, 0.5])
        np.testing.assert_allclose(t[3], [-aps.APPROACH_SPEED[0], 0, 0])  # clipped to -1 first
        self.assertEqual(lim.SIM_MAX_SPEED[0], 0.8)


class TestSession(unittest.TestCase):
    def test_act_from_the_two_newest_masked_frames(self):
        s, policy, masker = session()
        for i in range(3):
            s.add_frame(frame(i))
            s.mask_newest()
        ans = s.act()
        self.assertEqual(ans["frames"].tolist(), [1, 2])
        images, low = policy.seen[-1]
        self.assertEqual(tuple(images.shape), (1, 2, 3, 88, 120))
        self.assertEqual(tuple(low.shape), (1, 2, pdata.LOWDIM_DIM))
        np.testing.assert_allclose(low[0, :, :6].numpy(), [[0.1] * 6, [0.2] * 6], atol=1e-6)
        np.testing.assert_allclose(low[0, :, 6].numpy(), grip.sim_angle_from_real(0.0), atol=1e-6)
        np.testing.assert_allclose(low[0, :, 7:11].numpy(), [[0, 0, 0, 1]] * 2)  # base pose zero (sin 0, cos 0)
        np.testing.assert_allclose(low[0, :, 11].numpy(), [0.1, 0.2], atol=1e-6)  # odometry
        # the chunk: n_action_steps, arm absolute from the newest frame's joints, twist capped
        self.assertEqual(ans["arm"].shape, (3, 6))
        np.testing.assert_allclose(ans["arm"][:, 0], [0.2, 0.21, 0.22], atol=1e-6)
        self.assertEqual(ans["closed"].tolist(), [False, False, True])
        np.testing.assert_allclose(ans["twist"], [[aps.APPROACH_SPEED[0], 0, 0]] * 3)
        self.assertEqual(ans["labels"].shape, (2, H, W))

    def test_masks_and_depth_in_the_image(self):
        s, policy, _ = session()
        f = frame(5, depth_mm=100)  # nearer than the camera's range: no depth
        f["depth_mm"][:, W // 2:] = 1000
        s.add_frame(f)
        s.act()
        images, _ = policy.seen[-1]
        cube, table, depth = images[0, -1]  # crop (88, 120) of (96, 128): 4 rows, 4 cols off each side
        self.assertEqual(float(cube[:2, :2].sum()), 4.0)  # rows/cols 4-5 of the 6 x 6 cube block
        self.assertEqual(float(cube.sum()), 4.0)
        self.assertEqual(float(table[10, 10]), 1.0)
        self.assertEqual(float(depth[10, 10]), 0.0)  # 100 mm < min_depth_mm
        self.assertGreater(float(depth[10, 100]), 0.0)
        # one frame so far: it fills both observation steps
        self.assertTrue(torch.equal(images[0, 0], images[0, 1]))

    def test_stack_policy_sees_the_red_cube(self):
        s, policy, masker = session()
        policy.cfg.image_mode = "masks_target"
        real_step = masker.step

        def step(image):
            _, labels, states = real_step(image)
            labels[40:44, 60:64] = MASK_TARGET
            return None, labels, {**states, "target": 2}
        masker.step = step
        s.add_frame(frame(3))
        ans = s.act()
        images, _ = policy.seen[-1]
        self.assertEqual(tuple(images.shape), (1, 2, 4, 88, 120))  # cube, target, table, depth
        self.assertEqual(float(images[0, -1, 1].sum()), 16.0)
        self.assertEqual(int(ans["target_state"]), 2)

    def test_behind_only_the_newest_is_masked(self):
        s, policy, masker = session()
        s.add_frame(frame(0))
        s.mask_newest()
        for i in (1, 2, 3):
            s.add_frame(frame(i))
        ans = s.act()  # masks the newest waiting frame first
        self.assertEqual(masker.seen, [0, 3])
        self.assertEqual(ans["frames"].tolist(), [0, 3])
        self.assertEqual(int(ans["skipped"]), 2)
        self.assertFalse(s.mask_newest())

    def test_reset_and_order(self):
        s, _, masker = session()
        with self.assertRaises(RuntimeError):
            s.act()  # nothing masked
        s.add_frame(frame(4))
        with self.assertRaises(ValueError):
            s.add_frame(frame(4))
        s.reset()
        self.assertEqual(masker.resets, 2)
        s.add_frame(frame(0))  # a new run starts again at 0
        self.assertEqual(s.act()["frames"].tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()
