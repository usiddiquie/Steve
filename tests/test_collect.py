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
        server.KINDS["echo"] = (_Echo, frozenset({"reset", "act"}))
        cls.dir = tempfile.mkdtemp()
        sock, key = str(Path(cls.dir) / "sock"), secrets.token_bytes(8)
        cls.thread = threading.Thread(target=server.serve, args=(sock, key, "echo", 3), daemon=True)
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
        del server.KINDS["echo"]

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


if __name__ == "__main__":
    unittest.main()
