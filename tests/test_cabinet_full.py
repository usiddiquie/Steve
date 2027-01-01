"""cabinet_full without a simulator: the drive, the whole plan, the gripper, the outcome, the camera's view, the depth range.

    python -m unittest tests.test_cabinet_full -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.planning import cabinet_expert as ce  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy import rollout  # noqa: E402
from steve_il.policy.model import PolicyConfig  # noqa: E402
from steve_il.robots import tower_camera as tcam  # noqa: E402
from steve_il.robots.gripper import GRIP_OPEN, GRIP_TARGET  # noqa: E402

DT = ce.DT


def moved(base, twist):
    c, s = np.cos(base[2]), np.sin(base[2])
    return base + DT * np.array([c * twist[0] - s * twist[1], s * twist[0] + c * twist[1], twist[2]])


class TestDrive(unittest.TestCase):
    def test_reaches_the_stop_slowly_enough(self):
        for seed in range(20):
            sc = cs.sample_cabinet_full(np.random.default_rng(seed), near=seed % 2 == 1)
            base, drive, k = np.array(sc.base_start), ce.BaseDrive(sc.stop), 0
            while not drive.done:
                twist = drive(base)
                self.assertTrue((np.abs(twist) <= np.array(cs.DRIVE_SPEED) + 1e-9).all())
                self.assertTrue(k < 3 or not twist.any() or np.hypot(*twist[:2]) >= 0.02 or abs(twist[2]) >= 0.02)  # above BASE_REST (but for the soft start)
                base, k = moved(base, twist), k + 1
                self.assertLess(k, 600)
            self.assertLess(np.hypot(*(base - sc.stop)[:2]), 0.01)
            self.assertLess(abs(base[2]), np.radians(0.6))

    def test_gap(self):
        self.assertAlmostEqual(cs.gap((0.1, cs.base_y(0.6, 0.1), 0.1)), 0.6)
        self.assertAlmostEqual(cs.gap(cs.CabinetScenario((0, 0, 0), (), 0, (0, 0, 0)).stop), cs.STOP_GAP)


class TestEpisode(unittest.TestCase):
    def run_expert(self, sc):
        task = tasks.get("cabinet_full")
        pool, grip = task.pool(1, 1), task.schedule(None)
        grip.start(sc)
        base, arm = np.array(sc.base_start), np.array(sc.arm_start)
        pool.reset({0: (sc, sc.box_pose(), base, arm, grip.close_time)})
        self.assertEqual(pool.failed, [])
        out = []
        while not out or out[-1][0] != wbc.DONE:
            cmd = pool.act({0: (base, arm, sc.box_pose())})[0]
            self.assertTrue(cmd.phase == wbc.DRIVE or not cmd.base_twist.any())
            base = moved(base, cmd.base_twist)
            arm = np.asarray(cmd.arm_target)
            out.append((cmd.phase, grip.command(cmd.phase, DT), cmd.goal, np.abs(cmd.arm_offset).max() if cmd.arm_offset is not None else 0.0))
            self.assertLess(len(out), 3000)
        return out

    def test_the_whole_thing(self):
        sc = cs.sample_cabinet_full(np.random.default_rng(3))
        out = self.run_expert(sc)
        phases = [p for k, (p, *_) in enumerate(out) if k == 0 or p != out[k - 1][0]]
        self.assertEqual(phases, [wbc.DRIVE, wbc.APPROACH, wbc.CARRY, wbc.RETREAT, wbc.APPROACH, wbc.CLOSING, wbc.LIFT,
                                  wbc.CARRY, wbc.PLACE, wbc.OPENING, wbc.RETREAT, wbc.DONE])
        k_close = next(k for k, o in enumerate(out) if o[0] == wbc.CLOSING)
        self.assertTrue(all(g == GRIP_OPEN for _, g, *_ in out[:k_close]))  # open for the door too
        k_go = next(k for k, o in enumerate(out) if k > k_close and o[0] == wbc.OPENING)
        self.assertTrue(all(g == GRIP_TARGET for p, g, *_ in out[k_close:k_go] if p != wbc.CLOSING))
        self.assertTrue(all(g == GRIP_OPEN for _, g, *_ in out[k_go:]))
        tcp = out[k_go][2]
        box = sc.box_pose()
        box[1], box[2] = tcp[1] - ce.GRASP_DEPTH + cs.BOX_SIZE[1] / 2, tcp[2] - ce.GRASP_Z
        self.assertTrue(tasks.cabinet_full_outcome(sc, [box[0], box[1], box[2], 1, 0, 0, 0], wbc.DONE, -0.486)["success"])
        # on the way up the held box stays clear of the top board
        for p, _, g, _ in out[k_close:k_go]:
            low, far = g[2] - ce.GRASP_Z - cs.BOX_SIZE[2] / 2, g[1] + cs.BOX_SIZE[1] - ce.GRASP_DEPTH
            if cab.SHELF_TOP + 0.2 < low < cab.TOP:
                self.assertLess(far, -cab.TOP_OVERHANG - 0.025)

    def test_the_starts(self):
        task, seen = tasks.get("cabinet_full"), set()
        for seed in range(60):
            sc = task.sample(np.random.default_rng(seed))
            key = (sc.drive, sc.at_handle, sc.door < -0.45)
            if key in seen:
                continue
            seen.add(key)
            out = self.run_expert(sc)
            self.assertEqual(out[0][1], GRIP_OPEN)
            if ce.picking(sc):
                self.assertNotIn(wbc.OPENING, [o[0] for o in out[: len(out) // 2]])
            self.assertIn(out[0][0], (wbc.DRIVE,) if sc.drive else (wbc.APPROACH, wbc.CARRY, wbc.RETREAT))
        self.assertGreaterEqual(len(seen), 4)

    def test_no_disturbance_around_the_box(self):
        size = ce._loud([wbc.APPROACH] * 60 + [wbc.CLOSING] * 5 + [wbc.LIFT] * 5 + [wbc.CARRY] * 60)
        self.assertEqual((size[0], size[60], size[69], size[-1]), (1.0, 0.0, 0.0, 1.0))
        self.assertTrue((np.diff(size[:60]) <= 0).all() and (np.diff(size[69:]) >= 0).all())


class TestJudge(unittest.TestCase):
    def test_must_let_go(self):
        task = tasks.get("cabinet_full")
        sc = cs.sample_cabinet_full(np.random.default_rng(0))
        top = np.array([0.3, 0.1, cab.TOP + cs.BOX_SIZE[2] / 2, 1, 0, 0, 0.0])
        for closed, want in ((True, None), (False, "done")):
            j = rollout.CabinetJudge(task, sc, 100.0)
            for _ in range(25):
                j.update(top, closed, np.array([-0.486]))
            self.assertEqual(j.over, want)
            self.assertEqual(j.result(top, closed, np.array([-0.486]))["success"], not closed)
        self.assertFalse(task.outcome(sc, top, wbc.DONE, np.array([-0.2]))["success"])
        self.assertFalse(task.outcome(sc, sc.box_pose(), wbc.DONE, np.array([-0.486]))["success"])


class TestInput(unittest.TestCase):
    def test_the_view_holds_everything(self):
        cam = tcam.cabinet_camera("cabinet_full")
        self.assertEqual((cam.width, cam.height), (256, 144))
        self.assertIs(tcam.cabinet_camera("open_door"), tcam.ZED_CABINET)
        foot = np.array([-0.115, 0.0, tcam.FOOT_Z])
        top_box = [(x, y, cab.TOP + cs.BOX_SIZE[2]) for x in (0.18, 0.43) for y in (0.03, 0.18)]
        door = [(cab.handle_x(True), 0.0, z) for z in (cab.HANDLE_BOTTOM, cab.HANDLE_TOP)] + [(cab.INNER - cab.TRAVEL, 0.0, 0.3)]
        for seed in range(300):
            sc = cs.sample_cabinet_full(np.random.default_rng(seed), near=seed % 3 == 0)
            for base, points in ((sc.base_start, door), (sc.stop, door + top_box)):
                c, s = np.cos(base[2]), np.sin(base[2])
                for p in points:
                    d = np.array(p) - [base[0], base[1], 0]
                    u, v, z = cam.project(np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]]) - foot)
                    self.assertTrue(10 <= u < 246 and 2 <= v < 142, (seed, p, u, v))
                    self.assertTrue(pdata.FULL_DEPTH[0] < z < pdata.FULL_DEPTH[1], z)

    def test_the_wrist_camera_sees_the_whole_box_before_the_way_to_it(self):
        from steve_il.robots import wrist_camera as wcam

        look = ce.look_move().goal
        for seed in range(60):
            b = cs.sample_cabinet_full(np.random.default_rng(seed), stage="door").box_pose()
            yaw = 2 * np.arctan2(b[6], b[3])
            turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            for k in np.ndindex(2, 2, 2):
                corner = b[:3] + turn @ ((np.array(k) - 0.5) * cs.BOX_SIZE)
                u, v, _ = wcam.D435I.project((corner - look[:3, 3]) @ look[:3, :3] + [0, 0, 0.148324])
                self.assertTrue(6 + 8 < u < 122 - 8 and 4 + 8 < v < 92 - 8, (seed, k, u, v))  # 8 px inside the policy's crop

    def test_depth_range(self):
        mask = torch.full((1, 4, 4), ds.MASK_TABLE, dtype=torch.uint8)
        im = pdata.tower_image_tensor(mask, torch.full((1, 4, 4), 1500, dtype=torch.int32), "masks_cabinet", pdata.FULL_DEPTH)
        self.assertAlmostEqual(float(im[0, 2, 0, 0]), 1.0 / 1.9, places=5)
        cfg = PolicyConfig.from_dict({**PolicyConfig().to_dict(), "cabinet_depth": list(pdata.FULL_DEPTH)})
        self.assertEqual(cfg.cabinet_depth, pdata.FULL_DEPTH)


if __name__ == "__main__":
    unittest.main()
