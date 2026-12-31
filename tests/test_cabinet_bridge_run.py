"""real/cabinet_bridge.py's whole cabinet_full run without ROS, robot or policy: stand-ins for rclpy, a robot that does what it is
told, and a server that answers with the scripted demonstration. Time runs ``SPEEDUP`` times faster."""

import contextlib
import io
import socket
import sys
import threading
import time as real_time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real"), str(ROOT / "tests")]

import cabinet_bridge as cb  # noqa: E402
import wire  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.planning import cabinet_expert as ce  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.robots.gripper import GRIP_OPEN  # noqa: E402
from test_cabinet_bridge import SimChain, in_base  # noqa: E402
from test_cabinet_drive import odom, seen  # noqa: E402

SPEEDUP = 4.0


class Clock:
    @staticmethod
    def monotonic():
        return real_time.monotonic() * SPEEDUP

    @staticmethod
    def sleep(s):
        real_time.sleep(s / SPEEDUP)


class Any:
    """A message or anything else: every attribute exists and can be set."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = Any()
        self.__dict__[name] = v
        return v

    def __call__(self, *a, **k):
        return Any()


class Done:
    def __init__(self, value=None, ready=lambda: True):
        self.value, self.done = value, ready

    def result(self):
        return self.value


class Robot:
    """Base, arm, gripper and box, moved along in real (sped up) time."""

    def __init__(self, sc, moves=True, holds=True):
        self.sc, self.moves, self.holds = sc, moves, holds
        self.world, self.twist, self.q, self.g = np.array(sc.base_start), np.zeros(3), np.array(sc.arm_start), 0.0
        self.goal_g, self.path, self.twists = 0.0, None, []
        self.lock, self.t = threading.Lock(), Clock.monotonic()

    def update(self):
        with self.lock:
            now = Clock.monotonic()
            dt, self.t = now - self.t, now
            if self.moves:
                c, s = np.cos(self.world[2]), np.sin(self.world[2])
                t = self.twist
                self.world = self.world + dt * np.array([c * t[0] - s * t[1], s * t[0] + c * t[1], t[2]])
            if self.path is not None:
                t0, ts, qs = self.path
                self.q = np.array([np.interp(now - t0, ts, qs[:, j]) for j in range(6)])
            self.g += np.clip(self.goal_g - self.g, -dt, dt)


class Message(tuple):
    """A raw message: something with a length and the message in it."""

    def __new__(cls, m):
        return super().__new__(cls, (m,))


class Handle(contextlib.nullcontext):
    def __init__(self, box):
        super().__init__()
        self.box = box

    def take_message(self, _type, _raw):
        return (self.box.pop(0), None) if self.box else None


class Node:
    def __init__(self, robot):
        self.robot, self.subs, self.timers, self.boxes = robot, {}, [], {}
        self.colour = lambda q: True  # whether the wrist camera sends colour images now

    def create_subscription(self, _type, topic, cb_, _qos, raw=False):
        if not raw:
            self.subs[topic] = cb_
            return None
        box = self.boxes[topic] = []  # polled: the messages wait
        self.subs[topic] = lambda m: box.append(Message(m))
        return types.SimpleNamespace(handle=Handle(box))

    def create_publisher(self, *_):
        return self

    def get_subscription_count(self):
        return 1

    def publish(self, m):
        self.robot.update()
        self.robot.twist = np.array([m.linear.x, m.linear.y, m.angular.z])
        self.robot.twists.append((self.robot.twist, self.robot.q.copy(), self.robot.world.copy()))

    def create_timer(self, dt, f):
        self.timers.append([dt, 0.0, f])

    def destroy_node(self):
        pass

    def spin(self):
        r, now = self.robot, Clock.monotonic()
        r.update()
        o, stamp = odom(r.world), types.SimpleNamespace
        self.subs["/robot_description"](stamp(data="urdf"))
        self.subs["/joint_states"](stamp(name=[*cb.NAMES, cb.GRIPPER_JOINT], position=[*r.q, r.g]))
        m = Any()
        m.pose.pose.position.x, m.pose.pose.position.y = o[0], o[1]
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = np.sin(o[2] / 2), np.cos(o[2] / 2)
        t = r.twist if r.moves else np.zeros(3)
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z = t
        self.subs["/odom"](m)
        f = Any()
        f.wrench.force.x, f.wrench.force.y, f.wrench.force.z = 0.0, 0.0, 1.0
        self.subs["/force_torque_sensor_broadcaster/wrench"](f)
        for n in cb.SCANNERS:
            if f"/{n}/scan" in self.subs:
                self.subs[f"/{n}/scan"](stamp(ranges=[2.0], angle_min=np.pi / 2, angle_increment=0.1, range_min=0.05, range_max=20.0))
        rgb = stamp(encoding="rgb8", data=np.zeros((480, 640, 3), np.uint8).tobytes(), height=480, width=640, step=1920)
        if self.colour(r.q):
            self.subs[f"{cb.CAM}/color/image_raw"](rgb)
        self.subs[f"{cb.CAM}/aligned_depth_to_color/image_raw"](
            stamp(encoding="16UC1", data=np.zeros((480, 640), np.uint16).tobytes(), height=480, width=640, step=1280))
        for t in self.timers:
            if now - t[1] >= t[0]:
                t[1] = now
                t[2]()


class Client:
    def __init__(self, node, _type, topic):
        self.robot, self.arm = node.robot, "trajectory" in topic

    def wait_for_server(self, timeout_sec=0):
        return True

    def send_goal_async(self, goal):
        r = self.robot
        if not self.arm:
            at_box = SimChain().fk(dict(zip(cb.NAMES, r.q)))[2, 3] < 0.70
            r.goal_g = min(goal.command.position, 0.5) if r.holds and at_box else goal.command.position
            return Done()
        ts = np.array([0.0] + [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in goal.trajectory.points])
        qs = np.array([r.q, *[p.positions for p in goal.trajectory.points]])
        t0 = Clock.monotonic()
        r.path = (t0, ts, qs)
        result = Any()
        result.result.error_code = 0
        handle = Any(accepted=True)
        handle.get_result_async = lambda: Done(result, lambda: Clock.monotonic() - t0 > ts[-1])
        return Done(handle)


class Expert:
    """The server: the scripted demonstration from wherever the robot is."""

    def __init__(self, robot, conn, bad_measure=False):
        self.robot, self.conn, self.bad = robot, conn, bad_measure
        sc = robot.sc  # planned before the clock runs: it takes a while
        qs, ph, _ = ce.plan(ce.cabinet_full_moves(0.0, sc.box_pose(), 2.0), sc.stop, sc.arm_start)
        g = tasks.get("cabinet_full").schedule(None)
        g.start(sc)
        self.plan = np.array(qs), np.array([g.command(p, 1 / 30) != GRIP_OPEN for p in ph])
        self.working, self.k, self.frame = False, 0, 0

    def measure(self):
        self.robot.update()
        handle, front = seen(self.robot.world)
        return handle + ([0, 0.2, 0] if self.bad and self.frame > 20 else 0), front

    def act(self):
        r = self.robot
        r.update()
        drive, base = ce.BaseDrive(r.sc.stop), r.world.copy()
        closed = np.ones(8, bool)
        if not self.working:
            twists = []
            for _ in range(24):
                t = drive(base)
                c, s = np.cos(base[2]), np.sin(base[2])
                base = base + np.array([c * t[0] - s * t[1], s * t[0] + c * t[1], t[2]]) / 30
                twists.append(t)
            twists = np.array(twists)[2::3]
            if twists.any():
                return dict(arm=np.tile(r.q, (8, 1)), twist=twists, closed=closed)
            self.working = True
        qs, shut = self.plan
        ahead = np.abs(qs[min(self.k, len(qs) - 1):self.k + 40] - r.q).max(1)
        if self.k == 0 or ahead.min() < 0.02 and np.abs(qs[min(self.k + 23, len(qs) - 1)] - r.q).max() < 0.02:
            self.k += 0 if self.k == 0 and np.abs(qs[23] - r.q).max() > 0.02 else 24
        i = np.clip(self.k + np.arange(2, 24, 3), 0, len(qs) - 1)
        return dict(arm=qs[i], twist=np.zeros((8, 3)), closed=shut[i])

    def look(self, m):
        self.frame = int(m.get("index", 0))

    def serve(self):
        with contextlib.suppress(ConnectionError, OSError):
            while True:
                m = wire.recv(self.conn)
                kind = str(m["kind"])
                if kind == "reset":
                    wire.send(self.conn, kind="ready")
                elif kind == "frame":
                    self.look(m)
                elif kind == "where":
                    self.look(m)
                    handle, front = self.measure()
                    wire.send(self.conn, kind="where", handle=handle, box=in_base(self.robot.sc, self.robot.sc.box_pose()[:3]), front=front)
                else:
                    handle, front = self.measure()
                    n = np.int64(1)
                    wire.send(self.conn, kind="chunk", frames=np.array([self.frame]), handle=handle, front=front, ms=np.float64(1), skipped=n,
                              labels=n, tower_labels=n, tower_depth_mm=n, cube_state=n, target_state=n, tower_cube_state=n,
                              tower_target_state=n, **self.act())


class DoorExpert(Expert):
    """open_door: the scripted demonstration, eight targets on from where the arm is."""

    def __init__(self, robot, conn):
        self.robot, self.conn, self.bad, self.frame, self.asked = robot, conn, False, 0, []
        sc, task = robot.sc, tasks.get("open_door")
        qs, _, _ = ce.plan(*task.expert_reset_args(sc, sc.cube_prim(), sc.base_start, robot.q, 1.0)[:3])
        self.qs, self.k = np.array(qs)[2::3], 0

    def act(self):
        self.robot.update()
        self.asked.append((self.frame, self.robot.q.copy()))
        i = np.clip(np.arange(self.k, self.k + 8), 0, len(self.qs) - 1)
        self.k += 8
        return dict(arm=self.qs[i], twist=np.zeros((8, 3)), closed=np.ones(8, bool))


def rehearse(seed, *extra, stage="drive", task="cabinet_full", colour=None, **kw):
    """The run -> what it printed, and the robot."""
    sc = (cs.sample_cabinet_full(np.random.default_rng(seed), stage=stage) if task == "cabinet_full"
          else tasks.get(task).eval_sample(np.random.default_rng(seed)))
    r = Robot(sc, **{k: v for k, v in kw.items() if k in ("moves", "holds")})
    node, (a, b) = Node(r), socket.socketpair()
    node.colour = colour or node.colour
    if task == "open_door":
        r.q = np.array(cb.ARM_REST)
    expert = r.expert = DoorExpert(r, b) if task == "open_door" else Expert(r, b, kw.get("bad_measure", False))
    threading.Thread(target=expert.serve, daemon=True).start()
    ros = {n: Any() for n in ("builtin_interfaces", "builtin_interfaces.msg", "control_msgs", "control_msgs.action", "geometry_msgs",
                              "geometry_msgs.msg", "nav_msgs", "nav_msgs.msg", "rclpy", "rclpy.action", "rclpy.executors", "rclpy.qos",
                              "rclpy.serialization",
                              "rclpy.signals", "sensor_msgs", "sensor_msgs.msg", "std_msgs", "std_msgs.msg", "trajectory_msgs",
                              "trajectory_msgs.msg", "zed_view")}
    ros["rclpy"].create_node = lambda *_: node
    ros["rclpy.serialization"].deserialize_message = lambda raw, _type: raw[0]
    ros["rclpy.action"].ActionClient = Client

    class Executor:
        def add_node(self, _):
            pass

        def spin_once(self, timeout_sec=0):
            real_time.sleep(0.002)
            node.spin()

        def shutdown(self):
            pass

    class Goal:
        class Goal(Any):
            def __init__(self):
                super().__init__()
                self.trajectory.points = []

    class Tower:
        def __init__(self, *_):
            pass

        def get(self):
            return np.array([real_time.monotonic_ns()])

        def shot(self):
            return self.get(), Clock.monotonic()

        def close(self):
            pass

    ros["rclpy.executors"].SingleThreadedExecutor = Executor
    ros["control_msgs.action"].FollowJointTrajectory, ros["control_msgs.action"].GripperCommand = Goal, Goal
    ros["builtin_interfaces.msg"].Duration = ros["trajectory_msgs.msg"].JointTrajectoryPoint = Any
    ros["zed_view"].Tower = Tower

    def chain(_urdf, _root, tip):
        return SimChain() if tip == "gripper_tcp" else types.SimpleNamespace(fk=lambda q: np.eye(4))

    out = io.StringIO()
    with mock.patch.dict(sys.modules, ros), mock.patch.object(cb, "time", Clock), mock.patch.object(cb, "Chain", chain), \
            mock.patch.object(cb.socket, "create_connection", lambda *_a, **_k: mock.Mock(wraps=a, setsockopt=lambda *_: None)), \
            mock.patch.object(cb.signal, "signal", lambda *_: None), mock.patch.object(cb.atexit, "register", lambda f: f), \
            mock.patch.object(sys, "argv", ["cabinet_bridge.py", task, *extra]), contextlib.redirect_stdout(out):
        try:
            cb.main()
        except SystemExit as e:
            print("EXIT:", e)
    b.close()
    return out.getvalue(), r


class Dropout:
    """The wrist camera without colour images for ``length`` s from ``start`` s after the arm first moved."""

    def __init__(self, start, length):
        self.start, self.length, self.t0 = start, length, None

    def __call__(self, q):
        now = Clock.monotonic()
        if self.t0 is None and np.abs(q - cb.ARM_REST).max() > 0.02:
            self.t0 = now
        return self.t0 is None or not self.start <= now - self.t0 < self.start + self.length


class TestWristCamera(unittest.TestCase):
    """Its colour images stop for up to 2.7 s on the robot (USB 2, 2026-12-31)."""

    def test_short_dropouts(self):
        for start in (0.2, 1.5, 3.0):
            out, r = rehearse(3, "--max-time", "14", task="open_door", colour=Dropout(start, 2.7))
            self.assertIn("STOP: time limit", out, out[-1500:])
            frames = [f for f, _ in r.expert.asked]
            self.assertGreater(len(frames), 3)
            self.assertTrue((np.diff(frames) > 0).all(), frames)  # never asked again on old images

    def test_it_waits_at_rest(self):
        out, r = rehearse(3, "--max-time", "14", task="open_door", colour=Dropout(0.2, 3.5))
        self.assertIn("for the wrist camera", out, out[-1500:])

    def test_gone_for_good(self):
        out, _ = rehearse(3, "--max-time", "30", task="open_door", colour=Dropout(0.5, 1e9))
        self.assertRegex(out, "STOP: (wrist camera images stopped|no new wrist camera image)")

    def test_strict_while_the_base_may_drive(self):
        out, r = rehearse(3, colour=lambda q: Clock.monotonic() % 6 > 1.5)
        self.assertIn("STOP: wrist camera images stopped", out, out[-1500:])
        self.assertFalse(r.twists[-1][0].any())


class TestRun(unittest.TestCase):
    def test_the_whole_run(self):
        out, r = rehearse(3)
        self.assertIn("done: the box is on top", out, out[-1500:])
        np.testing.assert_allclose(r.world[:2], r.sc.stop[:2], atol=0.02)
        self.assertEqual([w for w in out.split() if w in ("close", "open")], ["close", "open", "close", "open"])
        for twist, q, _ in r.twists:  # the base never moves with the arm at work
            self.assertTrue(np.abs(q - cb.ARM_REST).max() < cb.ARM_AWAY or not twist.any())
        self.assertFalse(r.twists[-1][0].any())

    def test_from_the_cabinet(self):
        out, r = rehearse(5, "--max-drive", "0.2", stage="door")
        self.assertIn("done: the box is on top", out, out[-1500:])


class TestStops(unittest.TestCase):
    def test_the_base_does_not_follow(self):
        out, _ = rehearse(3, moves=False)
        self.assertIn("STOP: the base does not follow", out, out[-1500:])

    def test_the_camera_disagrees(self):
        out, r = rehearse(3, bad_measure=True)
        self.assertIn("STOP: the camera has the handle", out, out[-1500:])
        self.assertFalse(r.twists[-1][0].any())

    def test_too_far_for_the_near_start(self):
        out, _ = rehearse(3, "--max-drive", "0.2")
        self.assertIn("STOP: drove", out, out[-1500:])

    def test_nothing_in_the_gripper(self):
        out, _ = rehearse(5, stage="door", holds=False)
        self.assertIn("STOP: nothing in the gripper", out, out[-1500:])

    def test_dry_sends_nothing(self):
        out, r = rehearse(3, "--dry", "--max-time", "4")
        self.assertIn("STOP: time limit", out, out[-1500:])
        self.assertEqual((r.twists, r.path, r.goal_g), ([], None, 0.0))


if __name__ == "__main__":
    unittest.main()
