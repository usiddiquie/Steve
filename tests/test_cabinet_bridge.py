"""The cabinet tasks' robot program: its checks before and during a run (no ROS, no robot)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real"), str(ROOT / "tests")]

import cabinet_bridge as cb  # noqa: E402
import cabinet_drive as cd  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.planning import arm_ik  # noqa: E402
from steve_il.planning import cabinet_expert as ce  # noqa: E402
from steve_il.policy import smooth_chunk  # noqa: E402
from test_cabinet_drive import seen  # noqa: E402


class SimChain:
    """The simulated arm's TCP moved to the robot's ``gripper_tcp`` (0.163 m from tool0)."""

    def fk(self, q):
        t = arm_ik.fk([q[n] for n in cb.NAMES])
        t[:3, 3] = t[:3, 3] + t[:3, 2] * (0.163 - 0.148324)
        return t


def in_base(sc, p):
    x, y, a = sc.base_start
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ (np.asarray(p, float) - [x, y, 0])


def demonstration(name, seed):
    task = tasks.get(name)
    sc = task.eval_sample(np.random.default_rng(seed))
    qs, _, _ = ce.plan(*task.expert_reset_args(sc, sc.cube_prim(), sc.base_start, sc.arm_start, 1.0)[:3])
    ref = ([cab.handle_x(True) + sc.door, -0.028, (cab.HANDLE_BOTTOM + cab.HANDLE_TOP) / 2] if name != "shelf_pick"
           else sc.box_pose()[:3])
    return sc, np.array(qs)[2::3], in_base(sc, ref)


class TestLimits(unittest.TestCase):
    def test_demonstrations_pass_smoothed_too(self):
        for name in ("shelf_pick", "close_door"):  # open_door_v4's demonstrations are not made any more (the closed gripper)
            for seed in range(100, 112):
                sc, q, ref = demonstration(name, seed)
                if name == "shelf_pick" and cs.gap(sc.base_start) < cb.BOX_GAP:
                    continue  # placement_problem refuses it
                lim = cb.Limits(cb.TASKS[name], SimChain(), ref)
                now = np.array(sc.arm_start)
                for k in range(0, len(q) - 8, 8):
                    self.assertIsNone(lim.check(q[k:k + 8], now), (name, seed, k))
                    path = smooth_chunk.SmoothChunk(now, q[k:k + 8], cb.DT, 0.5, 1.0)
                    self.assertIsNone(lim.problem(path.at(np.linspace(0.05, path.duration, 20))[0]), (name, seed, k))
                    now = q[k + 7]

    def test_full_demonstrations_pass(self):
        for seed in range(100, 110):
            sc = cs.sample_cabinet_full(np.random.default_rng(seed))
            (x, y, a), c, s = sc.stop, np.cos(sc.stop[2]), np.sin(sc.stop[2])
            handle = np.array([cab.handle_x(True), -0.028, (cab.HANDLE_BOTTOM + cab.HANDLE_TOP) / 2])
            ref = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ (handle - [x, y, 0])
            q = np.array(ce.plan(ce.cabinet_full_moves(0.0, sc.box_pose(), 2.0), sc.stop, sc.arm_start)[0])[2::3]
            lim, now = cb.Limits(cb.TASKS["cabinet_full"], SimChain(), ref), np.array(sc.arm_start)
            for k in range(0, len(q) - 8, 8):
                self.assertIsNone(lim.check(q[k:k + 8], now), (seed, k))
                now = q[k + 7]

    def test_refuses(self):
        sc, q, ref = demonstration("open_door", 3)
        lim = cb.Limits(cb.TASKS["open_door"], SimChain(), ref)
        jump = q[:8].copy()
        jump[3:, 0] += 0.3
        self.assertIn("jumps", lim.check(jump, np.array(sc.arm_start)))
        # where the third real run stopped (2026-12-31): the first target 0.16 rad ahead of the resting arm
        now = np.array([-3.2925, -1.8603, -1.9763, -2.9546, -1.4856, -3.1297])
        ahead = now + np.outer([0.16, 0.24, 0.33, 0.42], [0, -0.35, 0, 1, 0, 0])
        self.assertNotIn("jumps", lim.check(ahead, now) or "")
        self.assertIn("step 0", lim.check(now + np.outer([0.25, 0.3], [0, 0, 0, 1, 0, 0]), now))
        self.assertIn("step 1", lim.check(now + np.outer([0.1, 0.28], [0, 0, 0, 1, 0, 0]), now))
        deep = arm_ik.fk(q[len(q) // 2])
        deep[1, 3] += 0.12  # through the door
        q_deep = arm_ik.ik(deep, q[len(q) // 2])[0]
        self.assertIsNotNone(lim.problem([q_deep]))
        wide = cb.Limits(cb.TASKS["open_door"], SimChain(), ref)
        wide.joint_lo, wide.joint_hi = wide.joint_lo - 1, wide.joint_hi + 1
        self.assertIn("TCP y", wide.problem([q_deep]))  # also without the joint limits
        far = np.array(cb.ARM_REST)
        far[0] += 1.5
        self.assertIn("joint 0", lim.problem([far]))

    def test_placement(self):
        t = cb.TASKS["open_door"]
        self.assertIn("not found", cb.placement_problem(t, np.full(3, np.nan), np.zeros(2)))
        why = cb.placement_problem(t, np.array([-0.147, 1.056, 0.787]), np.array([1.082, -0.007]))  # where the robot stood on 2026-12-27
        self.assertIn("backwards", why)
        self.assertIn("towards the cabinet", why)
        self.assertIn("close the door", why)  # it was open
        ok = np.array([0.45, 0.78, 0.78])
        self.assertIn("front was not found", cb.placement_problem(t, ok, np.full(2, np.nan)))
        self.assertIn("to the left", cb.placement_problem(t, ok, np.array([0.8, np.radians(3)])))
        self.assertIsNone(cb.placement_problem(t, ok, np.array([0.8, np.radians(-2)])))
        box, reach = cb.TASKS["shelf_pick"], cd.REACH
        for gap, good in ((0.45, False), (0.48, False), (0.50, True), (0.53, True)):  # closer the arm nearly touches the robot
            why = cb.placement_problem(box, np.array([0.2, reach + gap + 0.17, 0.642]), np.array([reach + gap, 0.0]))
            self.assertIsNone(why) if good else self.assertIn("away from the cabinet", why)
        for x, way in ((0.35, "backwards"), (0.56, "forwards")):  # at the ends of the demonstrations' range
            self.assertIn(way, cb.placement_problem(t, np.array([x, 0.78, 0.78]), np.array([0.8, 0.0])))

    def test_close_door_starts(self):
        t = cb.TASKS["close_door"]
        for seed in range(100, 130):
            sc, _, ref = demonstration("close_door", seed)
            face = cs.reference("open_door", sc.base_start, sc.box_xy_yaw)
            self.assertIsNone(cb.start_problem("close_door", np.array(sc.arm_start), 0.0), seed)
            if abs(sc.base_start[2]) < cb.YAW_MAX:
                self.assertIsNone(cb.placement_problem(t, ref, np.array([face[1], -sc.base_start[2]])), seed)
        after = np.array(cs.sample_close_door(np.random.default_rng(1), after_full=True).arm_start)
        self.assertIsNone(cb.start_problem("close_door", after, 0.0))
        self.assertIn("start pose", cb.start_problem("close_door", after, 0.5))
        self.assertIn("start pose", cb.start_problem("open_door", after, 0.0))
        self.assertIn("start pose", cb.start_problem("close_door", after + 0.5, 0.0))
        self.assertIn("not fully open", cb.placement_problem(t, np.array([0.45, 0.80, 0.78]), np.array([0.82, 0.0])))

    def test_the_policy_is_told_what_it_was_trained_with(self):
        for name in ("open_door", "shelf_pick"):
            sc, _, ref = demonstration(name, 4)
            want = cs.reference(name, sc.base_start, sc.box_xy_yaw)
            face = cs.reference("open_door", sc.base_start, sc.box_xy_yaw)
            got = cb.reference(cb.TASKS[name], ref, np.array([face[1], -sc.base_start[2]]))
            np.testing.assert_allclose(got, want, atol=0.012)  # the door starts up to 1 cm open


class TestFull(unittest.TestCase):
    def test_where_the_arm_may_start(self):
        sc = cs.sample_cabinet_full(np.random.default_rng(1), stage="door")
        for dx, dy, yaw, ok in ((0, 0, 0, True), (0.05, 0.02, 0.04, True), (-0.05, -0.02, -0.04, True), (0.12, 0, 0, False),
                                (0, 0.1, 0, False), (0, -0.1, 0, False), (0, 0, 0.09, False)):
            w = np.array(sc.stop) + [dx, dy, yaw]
            why = cb.stop_problem(cd.to_base([cab.handle_x(True), -0.028], w), np.array([0.8, -yaw]))
            self.assertEqual(why is None, ok, (dx, dy, yaw, why))

    def test_where_the_run_may_start(self):
        for seed in range(300):
            w = np.array(cs.sample_cabinet_full(np.random.default_rng(seed), stage="door" if seed % 3 == 0 else "drive").base_start)
            self.assertIsNone(cb.full_start_problem(*seen(w)), (seed, w))
        stop = np.array(cs.sample_cabinet_full(np.random.default_rng(0)).stop)
        for d, word in (([0, -0.8, 0], "from the cabinet"), ([0, 0.1, 0], "from the cabinet"), ([0.4, -0.3, 0], "backwards"),
                        ([-0.4, -0.3, 0.05], "forwards"), ([0, -0.3, 0.25], "right"), ([0, -0.3, -0.25], "left")):
            self.assertIn(word, cb.full_start_problem(*seen(stop + d)), d)
        self.assertIn("not found", cb.full_start_problem(np.full(3, np.nan), np.zeros(2)))

    def test_gripper_step(self):
        self.assertIsNone(cb.change_at([1, 1, 1], True))
        self.assertEqual(cb.change_at([1, 1, 0, 0], True), 2)
        self.assertEqual(cb.change_at([1, 1, 0, 0], False), 0)


class TestNoBase(unittest.TestCase):
    def test_only_the_full_task_sends_to_the_base(self):
        text = (ROOT / "real" / "cabinet_bridge.py").read_text()
        self.assertEqual(text.count("create_publisher"), 1)
        self.assertIn("base = node.create_publisher(Twist, '/cmd_vel', 10) if full and not (args.dry or args.where) else None", text)


if __name__ == "__main__":
    unittest.main()
