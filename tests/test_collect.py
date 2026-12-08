"""Checks of the collection code that need neither Isaac Sim nor cuRobo nor a GPU: the episode logic, the planner
server's protocol (with a fake controller, in a thread) and how ``ExpertPool`` spreads envs over servers.

    python -m unittest discover -s tests -v
"""

import secrets
import sys
import tempfile
import threading
import unittest
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.collect import episode as epi  # noqa: E402
from steve_il.envs import pick_place_scene as pps  # noqa: E402
from steve_il.planning import client as planner_client  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.planning import server  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.robots.gripper import GRIP_OPEN, GRIP_TARGET  # noqa: E402

DT = 1.0 / 30.0


def cube_at(x, y, yaw, z=None) -> np.ndarray:
    z = pps.PickPlaceScenario.place_prim().pose[2] if z is None else z
    return np.array([x, y, z, *geo.quat_from_yaw(yaw)])


class TestEpisode(unittest.TestCase):
    def setUp(self):
        sc = pps.sample_scenario(np.random.default_rng(3))
        self.schedule = epi.GripperSchedule(epi.cube_prim(sc.cube_prim().pose))

    def test_gripper_closes_fast_then_slowly_to_the_holding_angle(self):
        s = self.schedule
        grips = [s.command(wbc.CLOSING, DT) for _ in range(round(s.close_time / DT))]
        fast = round(epi.FAST_CLOSE / DT)
        self.assertAlmostEqual(grips[fast], s.pre, places=6)  # quickly to just before contact
        self.assertTrue(np.all(np.diff(grips) >= 0))
        self.assertLess(max(np.diff(grips[fast + 1 :])), max(np.diff(grips[:fast])))  # then slower
        held = round(epi.CLOSED_HOLD / DT)
        self.assertTrue(np.allclose(grips[-held + 1 :], GRIP_TARGET))  # at the target for the hold before the lift

    def test_gripper_by_phase(self):
        s = self.schedule
        for phase in (wbc.LIFT, wbc.CARRY, wbc.PLACE):
            self.assertEqual(s.command(phase, DT), GRIP_TARGET)
        for phase in (wbc.APPROACH, wbc.OPENING, wbc.RETREAT, wbc.DONE):
            self.assertEqual(s.command(phase, DT), GRIP_OPEN)

    def test_expert_reset_args(self):
        cube = epi.cube_prim(cube_at(0.1, 1.9, 0.3, z=0.5))
        prims, c, *_rest, close_time = epi.expert_reset_args(cube, (0, 0, 0), np.zeros(6), 2.5)
        self.assertIs(c, cube)
        self.assertIn(cube, prims)
        self.assertEqual(len(prims), len(pps.STATIC_PRIMS) + 1)
        self.assertEqual(close_time, 2.5)

    def test_outcome(self):
        x, y, yaw = pps.PLACE_XY_YAW
        self.assertTrue(epi.outcome(cube_at(x, y, yaw), wbc.DONE)["success"])
        self.assertTrue(epi.outcome(cube_at(x + 0.02, y, yaw + np.pi / 2 + 0.1), wbc.DONE)["success"])  # 90 deg symmetric
        self.assertFalse(epi.outcome(cube_at(x, y, yaw), wbc.PLACE)["success"])  # the expert did not finish
        self.assertFalse(epi.outcome(cube_at(x + 0.04, y, yaw), wbc.DONE)["success"])
        self.assertFalse(epi.outcome(cube_at(x, y, yaw + np.radians(20)), wbc.DONE)["success"])
        r = epi.outcome(cube_at(x, y, yaw, z=pps.PickPlaceScenario.place_prim().pose[2] + 0.1), wbc.DONE)
        self.assertFalse(r["success"])  # still in the hand / not on the table
        self.assertAlmostEqual(r["height_err"], 0.1)


class _Echo:
    """Fake controller: remembers its reset value, answers act with it."""

    built = 0

    def __init__(self):
        _Echo.built += 1
        self.value = None

    def reset(self, value):
        self.value = value
        return "reset"

    def act(self, x):
        if x == "boom":
            raise RuntimeError("boom")
        return (self.value, x)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.KINDS["test_echo"] = (_Echo, frozenset({"reset", "act"}))
        cls.dir = tempfile.mkdtemp()
        sock, key = str(Path(cls.dir) / "sock"), secrets.token_bytes(8)
        cls.thread = threading.Thread(target=server.serve, args=(sock, key, "test_echo", 3), daemon=True)
        cls.thread.start()
        for _ in range(100):
            try:
                cls.conn = Client(sock, family="AF_UNIX", authkey=key)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                threading.Event().wait(0.05)
        assert cls.conn.recv() == ("ready", None)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.thread.join(timeout=5)
        del server.KINDS["test_echo"]

    def request(self, kind, payload):
        self.conn.send((kind, payload))
        return self.conn.recv()

    def test_controllers_are_independent_and_batches_keep_order(self):
        for i in range(3):
            self.assertEqual(self.request("call", (i, "reset", (f"env{i}",), {})), ("ok", "reset"))
        status, results = self.request("batch", [(2, "act", (1,), {}), (0, "act", (2,), {}), (1, "act", (3,), {})])
        self.assertEqual(status, "ok")
        self.assertEqual(results, [("env2", 1), ("env0", 2), ("env1", 3)])
        self.assertEqual(self.request("call", (0, "ping", (), {})), ("ok", "pong"))

    def test_errors_are_reported_and_the_server_keeps_running(self):
        for bad in [("call", (0, "act", ("boom",), {})), ("call", (0, "__init__", (), {})),
                    ("call", (3, "act", (1,), {})), ("batch", [(0, "act", (1,), {}), (1, "act", ("boom",), {})])]:
            status, text = self.request(*bad)
            self.assertEqual(status, "error", bad)
            self.assertIsInstance(text, str)
        self.assertEqual(self.request("call", (1, "ping", (), {})), ("ok", "pong"))


class _FakeServer:
    def __init__(self, k):
        self.k, self.sent = k, None

    def send_batch(self, calls):
        self.sent = calls

    def receive_batch(self):
        return [(self.k, i, method, args) for i, method, args, _ in self.sent]

    def close(self):
        pass


class TestExpertPool(unittest.TestCase):
    def test_envs_are_spread_over_the_servers(self):
        pool = planner_client.ExpertPool.__new__(planner_client.ExpertPool)
        pool.n_envs, pool.n_servers, pool._mps = 7, 3, None
        pool._servers = [_FakeServer(k) for k in range(3)]
        out = pool._batch("act", {i: (f"a{i}",) for i in (6, 0, 4, 1)})
        # env i -> controller i // 3 of server i % 3
        self.assertEqual(out, {0: (0, 0, "act", ("a0",)), 1: (1, 0, "act", ("a1",)), 4: (1, 1, "act", ("a4",)),
                               6: (0, 2, "act", ("a6",))})
        self.assertIsNone(pool._servers[2].sent)  # no call, no batch
        with self.assertRaises(IndexError):
            pool._batch("act", {7: ()})


class _EchoClient(planner_client.WholeBodyPickPlaceClient):
    KIND = "echo"  # server.py's test controller, in a real server process (no cuRobo)


class TestExpertPoolRestart(unittest.TestCase):
    """Real server processes running the echo controller; a negative first argument kills one."""

    def make_pool(self, **kw):
        self.logs = Path(tempfile.mkdtemp())
        pool = planner_client.ExpertPool(5, 2, mps=False, client_cls=_EchoClient, log_dir=self.logs, **kw)
        self.addCleanup(pool.close)
        return pool

    @staticmethod
    def act_args(x):
        return (np.array([x, 0.0, 0.0]), np.zeros(6), np.zeros(7))

    def test_a_crashed_server_is_restarted_and_its_envs_reported(self):
        pool = self.make_pool()
        reset = {i: (i, None, (0, 0, 0), np.zeros(6), 0.0, (0, 0, 0), (0, 0, 0), None) for i in range(5)}
        self.assertEqual(pool.reset(reset), {i: "reset" for i in range(5)})
        out = pool.act({i: self.act_args(1.0) for i in range(5)})
        self.assertEqual(sorted(out), list(range(5)))
        self.assertEqual(out[3][0][0], 3)  # each env has its own controller
        self.assertEqual(pool.failed, [])

        out = pool.act({i: self.act_args(-1.0 if i == 1 else 1.0) for i in range(5)})  # env 1: server 1 dies
        self.assertEqual(sorted(out), [0, 2, 4])
        self.assertEqual(pool.failed, [1, 3])  # all envs of server 1
        self.assertEqual(pool.restarts, 1)
        self.assertTrue((self.logs / "planner_server_1.crash1.log").exists())

        out = pool.act({i: self.act_args(1.0) for i in range(5)})
        self.assertEqual(sorted(out), list(range(5)))
        self.assertIsNone(out[1][0])  # fresh controller: no episode
        self.assertEqual(out[2][0][0], 2)  # the other server kept its episodes
        self.assertEqual(pool.failed, [])

    def test_too_many_restarts_raise(self):
        pool = self.make_pool(max_restarts=0)
        with self.assertRaises(RuntimeError):
            pool.act({0: self.act_args(-1.0)})


def fake_result(seed, status, steps=5):
    sc = pps.sample_scenario(np.random.default_rng(seed))
    r = dict(seed=seed, status=status, success=status == "success", phase=wbc.DONE, time=steps / 30, place_err=0.002,
             yaw_err=0.01, height_err=0.0, tilt=0.0, stall_resets=0, lifted=None, scenario=sc,
             phase_start={wbc.APPROACH: 0.0, wbc.CLOSING: 0.1})
    r["frames"] = {"t": np.arange(steps, dtype=np.float32) / 30, "state/joint_pos": np.ones((steps, 27), np.float32),
                   "obs/policy/arm_joint_pos": np.zeros((steps, 6), np.float32),
                   "expert/phase": np.zeros(steps, np.int8)}
    r["final"] = {"state/cube_pose": np.arange(7, dtype=np.float32)}
    return r


class TestDataset(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_index_survives_a_restart(self):
        index = ds.Index(self.root)
        index.add(fake_result(0, "success"), Path("episodes/seed_000000.h5"))
        index.add(fake_result(1, "fail"), None)
        index.add(fake_result(2, "aborted"), None)
        again = ds.Index(self.root)
        self.assertEqual(again.successes, 1)
        self.assertTrue(again.done(0) and again.done(1))
        self.assertFalse(again.done(2))  # aborted: to be run again
        again.add(fake_result(2, "success"), Path("episodes/seed_000002.h5"))
        self.assertEqual(ds.Index(self.root).successes, 2)

    def test_seed_source(self):
        index = ds.Index(self.root)
        index.add(fake_result(1, "success"), None)
        index.add(fake_result(3, "fail"), None)
        seeds = ds.SeedSource(index, first=0, target=4)
        self.assertEqual([seeds(), seeds(), seeds()], [0, 2, 4])  # 1 and 3 are done; 1 success + 3 in flight = 4
        self.assertIsNone(seeds())
        r = fake_result(2, "aborted")
        index.add(r, None)
        seeds.finished(r)
        self.assertEqual(seeds(), 2)  # aborted seeds come back first
        r = fake_result(0, "fail")
        index.add(r, None)
        seeds.finished(r)
        self.assertEqual(seeds(), 5)

    def test_episode_round_trip(self):
        try:
            import h5py  # noqa: F401
        except ImportError:
            self.skipTest("h5py not installed")
        r = fake_result(7, "success")
        path = ds.episode_path(self.root, 7)
        ds.write_episode(path, r)
        self.assertEqual(path.name, "seed_000007.h5")
        e = ds.read_episode(path)
        self.assertEqual(e["attrs"]["seed"], 7)
        self.assertTrue(e["attrs"]["success"])
        self.assertTrue(np.isnan(e["attrs"]["lifted"]))
        self.assertEqual(e["attrs"]["phase_start"], {wbc.APPROACH: 0.0, wbc.CLOSING: 0.1})
        np.testing.assert_allclose(e["attrs"]["scenario/base_start"], r["scenario"].base_start)
        for k, v in r["frames"].items():
            np.testing.assert_array_equal(e[k], v)
        np.testing.assert_array_equal(e["final/state/cube_pose"], r["final"]["state/cube_pose"])

    def test_depth_mm(self):
        d = np.array([0.5, 1.2345, np.inf, np.nan, 0.0, 100.0])
        mm = ds.depth_to_mm(d)
        np.testing.assert_array_equal(mm, [500, 1234, 0, 0, 0, 65534])
        back = ds.depth_from_mm(mm, no_hit=2.0)
        np.testing.assert_allclose(back[:2], [0.5, 1.234])
        self.assertEqual(back[2], 2.0)

    def test_render_rows(self):
        np.testing.assert_array_equal(ds.render_rows(7), [0, 3, 6])

    def test_render_group(self):
        try:
            import h5py  # noqa: F401
        except ImportError:
            self.skipTest("h5py not installed")
        r = fake_result(3, "success", steps=7)
        path = ds.episode_path(self.root, 3)
        ds.write_episode(path, r)
        self.assertFalse(ds.is_rendered(path))
        rows = ds.render_rows(7)
        rgb = np.random.default_rng(0).integers(0, 255, (len(rows), 8, 8, 3), dtype=np.uint8)
        depth = np.full((len(rows), 8, 8), 700, np.uint16)
        ds.write_render(path, rows, rgb, depth)
        ds.write_render(path, rows, rgb, depth)  # again: replaces
        self.assertTrue(ds.is_rendered(path))
        e = ds.read_episode(path)
        np.testing.assert_array_equal(e["render/wrist_rgb"], rgb)
        np.testing.assert_array_equal(e["render/wrist_depth_mm"], depth)
        np.testing.assert_array_equal(e["render/rows"], rows)
        np.testing.assert_array_equal(e["t"], r["frames"]["t"])  # the recorded data is untouched
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), [path.name])

    def test_render_arrays(self):
        try:
            import h5py  # noqa: F401
        except ImportError:
            self.skipTest("h5py not installed")
        r = fake_result(4, "success", steps=7)
        path = ds.episode_path(self.root, 4)
        ds.write_episode(path, r)
        rows = ds.render_rows(7)
        rgb = np.zeros((len(rows), 8, 8, 3), np.uint8)
        ds.write_render(path, rows, rgb, np.zeros((len(rows), 8, 8), np.uint16))
        self.assertFalse(ds.has_render_array(path, "wrist_mask"))
        mask = np.random.default_rng(0).integers(0, 2, (len(rows), 8, 8), dtype=np.uint8)
        state = np.arange(len(rows), dtype=np.int8)
        ds.add_render_arrays(path, {"wrist_mask": 1 - mask, "wrist_mask_state": state}, attrs={"note": "first"})
        ds.add_render_arrays(path, {"wrist_mask": mask}, attrs={"note": "again"})  # replaces; the rest stays
        self.assertTrue(ds.has_render_array(path, "wrist_mask"))
        e = ds.read_episode(path)
        np.testing.assert_array_equal(e["render/wrist_mask"], mask)
        np.testing.assert_array_equal(e["render/wrist_mask_state"], state)
        np.testing.assert_array_equal(e["render/wrist_rgb"], rgb)
        with h5py.File(path, "r") as f:
            self.assertEqual(f["render/wrist_mask"].attrs["note"], "again")
        with self.assertRaises(ValueError):  # one entry per rendered frame
            ds.add_render_arrays(path, {"wrist_mask": mask[:-1]})
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), [path.name])


if __name__ == "__main__":
    unittest.main()
