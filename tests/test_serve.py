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
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real"), str(ROOT / "tests")]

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
    task: str = "approach_pick"
    reference: bool = False
    cabinet_depth = False
    joints_only = False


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



LOOK_DOWN = np.array([[1.0, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1.7], [0, 0, 0, 1]])  # 1.7 m up, straight down


class FakeTower:
    """Labels and depth from the frame index; counts the slow part."""

    table_z = 0.7

    def __init__(self):
        self.finished, self.resets = [], 0

    def reset(self):
        self.resets += 1

    def track(self, both, cube=None):
        self.cube = cube
        return int(both[0, 0, 0]), {"cube": 2, "table": 1}

    def finish(self, i):
        self.finished.append(i)
        labels = np.zeros((144, 256), np.uint8)
        labels[60:60 + i + 1, 100:110] = MASK_CUBE
        return labels, np.full((144, 256), 1500, np.uint16), {"ok": i > 1, "gap": 0.1 * i}


class TestTwoCameras(unittest.TestCase):
    def session(self):
        policy, tower = FakePolicy(), FakeTower()
        policy.cfg.image_mode, policy.cfg.crop, policy.cfg.crop_tower = "masks_two", (88, 116), (132, 236)
        decode = lambda j: np.full((2, 2, 3), int(j), np.uint8) if j >= 100 else j  # noqa: E731
        return serve.ApproachSession(policy, FakeMasker(), "cpu", decode=decode, tower=tower), policy, tower

    def test_both_cameras_in_every_input(self):
        s, policy, tower = self.session()
        for i in range(3):
            s.add_frame({**frame(i), "tower_jpeg": np.int64(100 + i), "cam_T": LOOK_DOWN})
            s.mask_newest()
        ans = s.act()
        wrist, top = policy.seen[0][0]
        self.assertEqual((tuple(wrist.shape), tuple(top.shape)), ((1, 2, 3, 88, 116), (1, 2, 3, 132, 236)))
        self.assertEqual(tower.finished, [101, 102])  # depth only for the two frames looked at
        self.assertEqual(int((top[0, 1, 0] > 0.5).sum()), 10 * min(103, 132 - 54))
        self.assertAlmostEqual(float(ans["tower_gap"]), 10.2)
        s.act()
        self.assertEqual(tower.finished, [101, 102])  # not again

    def test_first_frame_repeated_and_reset(self):
        s, policy, tower = self.session()
        s.add_frame({**frame(0), "tower_jpeg": np.int64(100), "cam_T": LOOK_DOWN})
        s.act()
        self.assertEqual(tower.finished, [100])
        torch.testing.assert_close(policy.seen[0][0][1][0, 0], policy.seen[0][0][1][0, 1])
        s.reset()
        self.assertEqual(tower.resets, 2)

    def test_table_only_at_its_height(self):
        labels = np.full((H, W), MASK_TABLE, np.uint8)
        labels[:5] = MASK_CUBE
        depth = np.full((H, W), 1000, np.uint16)  # 0.7 m high
        depth[-20:] = 1700  # the floor
        depth[-25:-20] = 0
        depth[-35:-30] = 1120  # glare: 12 cm too deep
        out, d, ok = serve.table_at_height(labels, depth, LOOK_DOWN, 0.7)
        self.assertTrue(ok)
        self.assertTrue((out[-20:] == 0).all() and (out[5:-20] == MASK_TABLE).all() and (out[:5] == MASK_CUBE).all())
        self.assertTrue((d[-35:-30] == 0).all() and (d[:-35] == 1000).all() and (depth[-35:-30] == 1120).all())
        out, _, ok = serve.table_at_height(labels, np.full((H, W), 1700, np.uint16), LOOK_DOWN, 0.7)  # all floor
        self.assertFalse(ok)
        self.assertTrue((out[5:] == 0).all() and (out[:5] == MASK_CUBE).all())

    def test_cube_from_the_wrist_for_the_tower(self):
        from steve_il.perception import tower_view as tv

        cam = serve.wcam.D435I
        T = np.array(LOOK_DOWN, float)
        T[:3, 3] = [0.2, -1.4, 1.5]
        want = np.array([0.24, -1.45, 0.7 + serve.CUBE_HALF])
        p = T[:3, :3].T @ (want - T[:3, 3])
        u, v = int(round(cam.cx + cam.fx * p[0] / p[2])), int(round(cam.cy + cam.fy * p[1] / p[2]))
        labels = np.zeros((H, W), np.uint8)
        labels[v - 2:v + 3, u - 2:u + 3] = MASK_CUBE
        got = serve.cube_on_table(labels, T, 0.7)
        self.assertLess(np.abs(got - want).max(), 0.005)
        labels[:3, u] = MASK_CUBE  # cut off by the image's edge
        self.assertIsNone(serve.cube_on_table(labels, T, 0.7))
        x0, y0, x1, y1 = tv.cube_box(want)
        self.assertTrue(20 < x1 - x0 < 60 and 20 < y1 - y0 < 60)
        self.assertIsNone(tv.cube_box([3.0, -1.4, 0.7]))

    def test_a_cabinet_session(self):
        """masks_cabinet: the box and the handle reach the policy from both cameras; no table, no gap."""
        from steve_il.collect.dataset import MASK_TARGET
        from steve_il.policy import data as pdata

        policy = FakePolicy()
        policy.cfg.image_mode, policy.cfg.crop, policy.cfg.crop_tower = "masks_cabinet", (88, 116), (132, 236)
        wrist, tower = np.zeros((H, W), np.uint8), np.zeros((144, 256), np.uint8)
        wrist[40:50, 60:70], wrist[20:60, 30:33] = MASK_CUBE, MASK_TARGET
        tower[60:80, 100:110], tower[40:70, 130] = MASK_CUBE, MASK_TARGET

        class Masker:
            target = type("Tracker", (), {"searching": False, "reset": lambda self: None})()
            cube = target
            trackers = {}

            def reset(self):
                pass

            def step(self, rgb, hints=None, search=None):
                return None, wrist, {"cube": 2, "target": 2}

        class Tower:
            table_z = None
            masker = Masker()

            def reset(self):
                pass

            def track(self, both, cube=None, search=None):
                return (), {"cube": 2, "target": 1}

            def finish(self, tracked):
                return tower, np.full(tower.shape, 1500, np.uint16), {"ok": False}

        s = serve.ApproachSession(policy, Masker(), "cpu", decode=lambda x: np.full((480, 640, 3), (230, 190, 30), np.uint8), tower=Tower())
        s.add_frame(dict(index=0, depth_mm=np.full((H, W), 600, np.uint16), arm_q=np.zeros(6), gripper_reading=0.0,
                         odom=np.zeros(3), jpeg=0, tower_jpeg=0, cam_T=np.eye(4)))
        s.mask_newest()
        (w, t), _, _ = s.observation()
        self.assertEqual((w.shape[1:], t.shape[1:]), ((2, 3, 88, 116), (2, 3, 132, 236)))
        self.assertEqual([int(x) for x in w[0, 1, :2].sum((1, 2))], [100, 120])
        s.masked[-1].gripper_reading = 0.712  # the real gripper closed, nothing in it
        self.assertAlmostEqual(float(s.observation()[1][0, -1, 6]), 0.748, places=5)
        s.masked[-1].gripper_reading = 0.0
        self.assertEqual([int(x) for x in t[0, 1, :2].sum((1, 2))], [200, 30])
        self.assertAlmostEqual(float(t[0, 1, 2].max()), 0.5, places=5)
        self.assertEqual(pdata.IMAGE_MODES["masks_cabinet"], w.shape[2])
        policy.cfg.cabinet_depth = policy.cfg.joints_only = True  # the whole cabinet's depth, nothing of the base
        from steve_il.collect.dataset import MASK_TABLE

        tower[tower == 0] = MASK_TABLE
        (_, t2), low, _ = s.observation()
        self.assertEqual([int(x) for x in t2[0, 1, :2].sum((1, 2))], [200, 30])
        self.assertAlmostEqual(float(t2[0, 1, 2].min()), (2.0 - 1.5) / 1.4, places=5)
        self.assertEqual(low.shape, (1, 2, 7))
        policy.cfg.cabinet_depth = policy.cfg.joints_only = False
        policy.cfg.reference = True  # a policy that is told where the handle was at the start
        with self.assertRaises(RuntimeError):
            s.observation()
        s.reset(np.array([0.4, 0.8, 0.02]))
        s.add_frame(dict(index=0, depth_mm=np.full((H, W), 600, np.uint16), arm_q=np.zeros(6), gripper_reading=0.0,
                         odom=np.zeros(3), jpeg=0, tower_jpeg=0, cam_T=np.eye(4)))
        s.mask_newest()
        low = s.observation()[1]
        self.assertEqual(low.shape, (1, 2, pdata.LOWDIM_DIM + 3))
        np.testing.assert_allclose(low[0, :, -3:], [[0.4, 0.8, 0.02]] * 2, atol=1e-6)

    def test_needs_the_tower(self):
        policy = FakePolicy()
        policy.cfg.image_mode = "masks_two"
        with self.assertRaises(ValueError):
            serve.ApproachSession(policy, FakeMasker(), "cpu")

class TestHandleOnTheRobot(unittest.TestCase):
    """The arm at rest; a red battery terminal in the robot's side, as the detector had it on 2026-12-31."""

    REST = np.array([-3.1402, -1.5698, -1.5703, -4.7300, -1.5667, -3.0655])

    def frame(self, depth_mm):
        labels, depth = np.zeros((96, 128), np.uint8), np.full((96, 128), 900, np.uint16)
        labels[25:28, 21:26], depth[25:28, 21:26] = serve.MASK_TARGET, depth_mm
        return labels, depth

    def test_the_battery_terminal_is_on_the_robot(self):
        labels, depth = self.frame(570)
        self.assertTrue(serve.on_the_robot(labels, depth, self.REST))
        self.assertFalse(serve.on_the_robot(np.zeros_like(labels), depth, self.REST))
        self.assertFalse(serve.on_the_robot(labels, np.zeros_like(depth), self.REST))  # no depth: not known

    def test_the_cabinet_handle_is_not(self):
        q = np.array([-2.7, -2.1, -1.9, -2.4, -1.2, -3.13])  # the hand in front of the door
        labels, depth = self.frame(300)
        x = serve.handle_seen_at(labels, depth, q)
        self.assertGreater(x[1], serve.BODY[1])
        self.assertFalse(serve.on_the_robot(labels, depth, q))


class TestHoldBack(unittest.TestCase):
    def test_along_tool(self):
        from steve_il.planning import arm_ik

        q = np.array([[-3.1402, -1.5698, -1.5703, -4.73, -1.5667, -3.0655], [-2.8501, -2.3768, -1.8208, -2.0831, -0.9519, -3.1406]])
        far = arm_ik.along_tool(q, 0.006)
        for a, b in zip(q, far):
            A, B = arm_ik.fk(a), arm_ik.fk(b)
            np.testing.assert_allclose(B[:3, 3] - A[:3, 3], 0.006 * A[:3, 2], atol=1e-5)
            np.testing.assert_allclose(A[:3, :3], B[:3, :3], atol=1e-5)
        np.testing.assert_allclose(arm_ik.along_tool(far, -0.006), q, atol=1e-4)
        self.assertLess(np.abs(far - q).max(), 0.02)


class TestDoorGap(unittest.TestCase):
    STOPPED = np.array([-3.257, -2.4425, -1.6355, -2.1866, -1.3737, -3.139])  # the sixth real run: 15 mm past the door's face, beside it

    def distance(self, q, point, heading):
        from steve_il.planning import arm_ik

        T = arm_ik.fk(q)
        return np.array([-np.sin(heading), np.cos(heading)]) @ (np.array(point) - T[:2, 3] - serve.TIP * T[:2, 2])

    def test_the_real_run(self):
        from steve_il.planning import arm_ik

        point, heading = (0.424, 0.795), np.radians(0.8)
        self.assertLess(self.distance(self.STOPPED, point, heading), -0.01)
        back = arm_ik.keep_off(self.STOPPED[None], point, heading, 0.012, serve.TIP)[0]
        self.assertAlmostEqual(self.distance(back, point, heading), 0.012, places=4)
        A, B = arm_ik.fk(self.STOPPED), arm_ik.fk(back)
        np.testing.assert_allclose(A[:3, :3], B[:3, :3], atol=1e-4)
        self.assertAlmostEqual(A[2, 3], B[2, 3], places=4)
        rest = np.array([[-3.1402, -1.5698, -1.5703, -4.73, -1.5667, -3.0655]])  # far away: untouched
        np.testing.assert_array_equal(arm_ik.keep_off(rest, point, heading, 0.012, serve.TIP), rest)

    def test_the_heading_is_the_measured_one(self):
        """The door's line as ``cabinet_front`` gives it for a turned robot: every point of it is on the face."""
        from test_cabinet_drive import seen

        for yaw in (-0.04, 0.05):
            handle, front = seen(np.array([0.1, -0.8, yaw]))
            c, s = np.cos(yaw), np.sin(yaw)
            n = np.array([-np.sin(front[1]), np.cos(front[1])])
            for wx in (0.2, 0.9):  # points on the face, world y = 0
                p = np.array([c * (wx - 0.1) + s * 0.8, -s * (wx - 0.1) + c * 0.8])
                self.assertAlmostEqual(float(n @ (p - [handle[0], front[0]])), 0.0, places=6)


class TestNearBox(unittest.TestCase):
    """The box right in front of the wrist camera (robot, 2026-12-31)."""

    def frame(self, near=0.83, far=0.15):
        mask = torch.zeros(1, 20, 20, dtype=torch.int32)
        mask[:, :, 10:] = 2
        depth = torch.full((1, 20, 20), 180, dtype=torch.int32)
        depth[:, :, :10] = 450  # the cabinet's back beside it
        box = depth[0, :, 10:].reshape(-1)
        box[: int(near * 200)] = 0
        box[int(near * 200): int((near + far) * 200)] = 420
        depth[0, :, 10:] = box.reshape(20, 10)
        return mask, depth

    def test_readings_behind_the_box_go(self):
        from steve_il.policy import data as pdata

        mask, depth = self.frame()
        self.assertTrue((pdata.fill_depth_holes(mask, depth, labels=(2, 3))[mask == 2] > 400).float().mean() > 0.5)  # as it was
        clean = pdata.drop_far_readings(mask, depth)
        self.assertFalse(((clean > 300) & (mask == 2)).any())
        self.assertTrue((clean[mask == 0] == 450).all())
        self.assertTrue((clean[(mask == 2) & (depth == 180)] == 180).all())
        self.assertFalse((pdata.fill_depth_holes(mask, clean, labels=(2, 3))[mask == 2] > 300).any())

    def test_a_box_further_away_stays(self):
        from steve_il.policy import data as pdata

        mask, depth = self.frame(near=0.0, far=0.95)
        depth[mask == 2] = 420
        torch.testing.assert_close(pdata.drop_far_readings(mask, depth), depth)

    def test_noise_only_on_a_near_box(self):
        from steve_il.policy import data as pdata

        mask, depth = self.frame(near=0.8, far=0.0)
        yes, no = torch.tensor([[0.0, 0.0]]), torch.tensor([[0.99, 0.0]])
        out = pdata.near_box_noise(mask, depth, yes)
        self.assertFalse((out[mask == 2] > 0).any())
        self.assertTrue((out[mask == 0] == 450).all())
        torch.testing.assert_close(pdata.near_box_noise(mask, depth, no), depth)
        mask, depth = self.frame(near=0.1, far=0.0)
        torch.testing.assert_close(pdata.near_box_noise(mask, depth, yes), depth)


class TestBoxStop(unittest.TestCase):
    """The first real box run: the hand beyond the box's middle, the gripper planned to close only later."""

    BOX, HEADING, PAST = (0.204, 0.943), np.radians(0.4), 0.005
    Q = np.array([-2.9424, -2.8733, -1.0867, -2.3272, -1.32, -3.1409])  # where it stopped: 11 mm past the measured middle

    def depth(self, q):
        from steve_il.planning import arm_ik
        from steve_il.policy import rollout

        T = arm_ik.fk(q)
        return np.array([-np.sin(self.HEADING), np.cos(self.HEADING)]) @ (T[:2, 3] + rollout.GRIPPER_TCP * T[:2, 2] - self.BOX)

    def chunk(self, y, closes):
        from steve_il.planning import arm_ik

        out, q = np.zeros((16, 10)), self.Q
        for k in range(16):
            T = arm_ik.fk(self.Q)
            T[1, 3] += y[k] - self.depth(self.Q)
            q, err = arm_ik.ik(T, q)
            assert err < 1e-3
            out[k, 3:9], out[k, 9] = q, k >= closes
        return out

    def test_on_and_on(self):
        from steve_il.policy import rollout

        plan = self.chunk(np.linspace(0.015, 0.045, 16), 9)
        at = rollout.stop_at_box(plan, self.Q, self.BOX, self.HEADING, self.PAST, 8, True)
        self.assertTrue((at[:, 9] > 0.5).all())  # closes at once
        self.assertLess(max(self.depth(q) for q in at[:, 3:9]), self.PAST + 1e-3)
        held = rollout.stop_at_box(plan, self.Q, self.BOX, self.HEADING, self.PAST, 8, False)  # closed already: only kept back
        np.testing.assert_array_equal(held[:, 9], plan[:, 9])

    def test_not_there_yet_and_on_the_way_out(self):
        from steve_il.policy import rollout

        plan = self.chunk(np.linspace(-0.10, -0.02, 16), 12)
        q = plan[0, 3:9]
        np.testing.assert_array_equal(rollout.stop_at_box(plan, q, self.BOX, self.HEADING, self.PAST, 8, True), plan)
        plan = self.chunk(np.linspace(0.0, -0.1, 16), 12)  # backs off: nothing is forced
        np.testing.assert_array_equal(rollout.stop_at_box(plan, self.Q, self.BOX, self.HEADING, self.PAST, 8, True), plan)

    def test_no_closing_planned(self):
        from steve_il.policy import rollout

        plan = self.chunk(np.linspace(0.015, 0.045, 16), 99)
        self.assertFalse((rollout.stop_at_box(plan, self.Q, self.BOX, self.HEADING, self.PAST, 8, True)[:, 9] > 0.5).any())


class TestCabinetBounds(TestBoxStop):
    """cabinet_full: the door's boundary first, the box's after the gripper has let go of the door."""

    def bounds(self):
        from steve_il.envs.cabinet_scene import ARM_REST
        from steve_il.policy import rollout

        return rollout.CabinetBounds(0.012, self.PAST, serve.TIP, serve.OPEN_TIP, ARM_REST), np.array(ARM_REST)

    def test_the_order(self):
        b, rest = self.bounds()
        nan, door, box = np.full(2, np.nan), (0.42, 0.795), np.array(self.BOX)
        plan = self.chunk(np.linspace(0.015, 0.045, 16), 9)
        np.testing.assert_array_equal(b.apply(plan, rest, True, 8), plan)  # nothing measured yet
        b.seen(rest, True, door, self.HEADING, nan)
        away = rest + 0.3
        b.seen(away, False, (0.1, 0.6), 0.2, box)  # closed for the door; the arm is out: the door's place stays
        self.assertEqual(b.door, (door, self.HEADING))
        self.assertFalse(b.door_done)
        self.assertEqual(b.boxes, [])
        kept = b.apply(plan, self.Q, False, 8)  # the hand would be far inside: kept before the door
        self.assertLess(max(self.depth(q) for q in kept[:, 3:9]), -0.1)
        b.seen(away, True, door, self.HEADING, box + [0, 0.004])  # open again
        self.assertTrue(b.door_done)
        for d in (0.0, 0.002, -0.05):  # the last: half hidden
            b.seen(rest, True, door, self.HEADING, box + [0, d])
        np.testing.assert_allclose(b.box, box + [0, 0.001])
        b.boxes = [box]
        self.assertTrue((b.apply(plan, self.Q, True, 8)[:, 9] > 0.5).all())  # closes at the box
        b.seen(self.Q, False, door, self.HEADING, box)
        self.assertTrue(b.picked)
        b.seen(rest, True, door, self.HEADING, box + [0, 0.3])  # let go on top: not measured again
        self.assertEqual(len(b.boxes), 1)


class TestOpenHandBounds(unittest.TestCase):
    """cabinet_full from v3 on: the open hand pushes the door, the gripper first closes at the box."""

    def test_on_a_demonstration(self):
        from steve_il.envs import cabinet as cab
        from steve_il.envs import cabinet_scene as cs
        from steve_il.planning import cabinet_expert as ce
        from steve_il.planning import whole_body_control as wbc
        from steve_il.policy import rollout

        self.assertAlmostEqual(serve.OPEN_TIP, ce.OPEN_TIP, delta=2e-4)
        sc = cs.sample_cabinet_full(np.random.default_rng(3))
        x, y, yaw = sc.stop
        to_base = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        qs, phases, _ = ce.plan(ce.cabinet_full_moves(0.0, sc.box_pose(), 2.0), sc.stop, sc.arm_start)
        closes = phases.index(wbc.CLOSING)
        for opens in (True, False):  # False: the hand slips past, the door stays shut
            b, done, door = rollout.CabinetBounds(0.012, 0.005, serve.TIP, serve.OPEN_TIP, cs.ARM_REST), None, 0.0
            for k in range(0, closes, 5):
                tip = ce.tcp_in_world(sc.stop, qs[k])
                tip = tip[:3, 3] + tip[:3, 2] * ce.OPEN_TIP
                if opens and tip[1] > -0.02 and done is None:  # behind the handle: it goes along
                    door = min(door, max(-cab.TRAVEL, tip[0] - ce.contact_x(0.0)))
                b.seen(qs[k], True, to_base @ ([cab.handle_x(True) + door, 0.0] - np.array([x, y])), -yaw, to_base @ (sc.box_pose()[:2] - [x, y]))
                if b.door_done and done is None:
                    done = k
                    self.assertEqual(phases[k], wbc.RETREAT)
            self.assertEqual(done is not None, opens)
            if opens:
                self.assertEqual(len(b.boxes), b.BOXES)
                self.assertFalse(b.picked)


class TestViewWarp(unittest.TestCase):
    def test_small_and_the_same_for_labels_and_depth(self):
        from steve_il.policy import data as pdata

        mask = torch.zeros(3, 96, 128, dtype=torch.int32)
        mask[:, 20:80, 50:90] = 2
        depth = torch.where(mask == 2, 300, 0)
        half = torch.full((3, 7), 0.5)
        half[1, 0] = 0.95  # not this one, whatever the others are
        half[1, 1:] = 1.0
        half[2, 0], half[2, 1:] = 0.0, 1.0
        m, d = pdata.view_warp(mask, depth, half)
        for i in (0, 1):
            torch.testing.assert_close(m[i], mask[i])
            torch.testing.assert_close(d[i], depth[i])
        self.assertTrue(((m == 2) == (d == 300)).all())
        rows = (m[2] == 2).any(1).nonzero()
        self.assertGreater(((m[2] == 2) != (mask[2] == 2)).sum(), 100)
        self.assertLess(abs(int(rows.min()) - 20), 14)
        m, d = pdata.view_warp(mask, depth, half, 0.0)  # none
        torch.testing.assert_close(m, mask)
        torch.testing.assert_close(d, depth)
        few = ((pdata.view_warp(mask, depth, half, 0.2)[0][2] == 2) != (mask[2] == 2)).sum()
        self.assertGreater(few, 0)
        self.assertLess(few, ((pdata.view_warp(mask, depth, half)[0][2] == 2) != (mask[2] == 2)).sum() / 2)


class TestColours(unittest.TestCase):
    def test_the_box_is_yellow(self):
        labels = np.zeros((96, 128), np.uint8)
        labels[40:60, 40:70] = serve.MASK_CUBE
        for rgb, yes in (((230, 190, 30), True), ((90, 70, 20), True), ((235, 230, 225), False), ((25, 28, 24), False),
                         ((205, 195, 180), False)):  # lit, in the shelf, the robot, the gripper, the cabinet
            self.assertEqual(serve.is_yellow(labels, np.full((480, 640, 3), rgb, np.uint8)), yes, rgb)
        self.assertTrue(serve.is_yellow(np.zeros_like(labels), np.zeros((480, 640, 3), np.uint8)))

    def test_the_handle_hint(self):
        q = np.array([-3.0852, -2.3032, -1.8824, -2.4124, -1.2444, -3.1339])  # where the first real run stopped
        rgb = np.full((480, 640, 3), (205, 195, 180), np.uint8)
        depth = np.full((96, 128), 230, np.uint16)
        self.assertIsNone(serve.red_handle_box(rgb, depth, q))
        rgb[0:200, 480:520] = (150, 30, 40)
        self.assertEqual(serve.red_handle_box(rgb, depth, q), [480.0, 0.0, 520.0, 200.0])
        rest = TestHandleOnTheRobot.REST
        self.assertIsNone(serve.red_handle_box(rgb, np.full((96, 128), 570, np.uint16), rest))  # red on the robot


if __name__ == "__main__":
    unittest.main()
