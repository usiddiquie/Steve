"""Clients of the cuRobo server processes (no cuRobo / warp in this process):

    with WholeBodyPickClient() as expert:                    # same API as WholeBodyPickController; starts the server
                                                             # (WholeBodyPickPlaceClient: WholeBodyPickPlaceController)
        grasp = expert.reset(prims, cube, base_xy_yaw, arm_q, support_z)
        cmd = expert.act(base_xy_yaw, arm_q)                 # every control step

    with ExpertPool(n_envs=32, n_servers=4) as pool:         # one pick-place controller per env, 4 processes (MPS)
        pool.reset({i: (prims, cube, base, arm, support_z, place_xy_yaw, carry_waypoint, close_time), ...})
        cmds = pool.act({i: (base, arm, cube_pose), ...})    # {i: PickCommand}; the servers work in parallel

A server runs the *same python interpreter* in a clean environment (the Kit app changes
``LD_LIBRARY_PATH`` and friends, which would break cuRobo's torch / CUDA libraries). Its output goes
to ``logs/planner_server.log`` (pool: ``planner_server_<k>.log``). Always ``close()`` a client (or use ``with``)
before ``os._exit``.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from steve_il import PROJECT_ROOT
from steve_il.planning.mps import MpsDaemon
from steve_il.planning.world import Prim

LOG_PATH = PROJECT_ROOT / "logs" / "planner_server.log"
# environment variables set by Isaac Sim / Kit / conda activation that must not leak into the server
_STRIP_PREFIXES = ("CARB", "ISAAC", "OMNI", "EXP_PATH", "KIT", "RESOURCE_NAME", "LD_", "PYTHON")


def _server_env(authkey: bytes, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(_STRIP_PREFIXES)}
    env["PYTHONPATH"] = str(PROJECT_ROOT / "source")
    env["STEVE_PLANNER_AUTHKEY"] = authkey.hex()
    env.update(extra or {})
    return env


class _ServerClient:
    """Starts ``planning.server`` of the given kind with ``n`` controllers and forwards calls to it.

    ``wait=False`` returns as soon as the process is started; ``wait_ready()`` then blocks until it has built its
    controllers (so several servers can be built at the same time)."""

    KIND = ""

    def __init__(self, n: int = 1, startup_timeout: float = 600.0, request_timeout: float = 120.0,
                 log_path: Path = LOG_PATH, extra_env: dict[str, str] | None = None, wait: bool = True):
        self.n = n
        self.request_timeout = request_timeout
        self.log_path = Path(log_path)
        self._authkey = secrets.token_bytes(16)
        self._dir = tempfile.mkdtemp(prefix="steve_planner_")
        self._socket = os.path.join(self._dir, "sock")
        self._conn = None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w")
        self._deadline = time.time() + startup_timeout
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "steve_il.planning.server", self._socket, self.KIND, str(n)],
            env=_server_env(self._authkey, extra_env),
            stdout=self._log,
            stderr=subprocess.STDOUT,
            cwd=str(PROJECT_ROOT),
        )
        if wait:
            self.wait_ready()

    def wait_ready(self) -> None:
        conn = None
        while conn is None:
            if self._proc.poll() is not None:
                raise RuntimeError(f"planner server exited with code {self._proc.returncode}; see {self.log_path}")
            if time.time() > self._deadline:
                self.close()
                raise TimeoutError(f"planner server did not start in time; see {self.log_path}")
            try:
                conn = Client(self._socket, family="AF_UNIX", authkey=self._authkey)
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.2)
        # the server builds and warms up the planners (kernel compile on the first run) before it says ready
        while not conn.poll(1.0):
            if self._proc.poll() is not None:
                raise RuntimeError(f"planner server died during warm-up; see {self.log_path}")
            if time.time() > self._deadline:
                self.close()
                raise TimeoutError(f"planner warm-up took too long; see {self.log_path}")
        kind, _ = conn.recv()
        assert kind == "ready", kind
        self._conn = conn

    # -- RPC ---------------------------------------------------------------------------------
    def _receive(self, what: str):
        if not self._conn.poll(self.request_timeout):
            raise TimeoutError(f"planner server did not answer {what} within {self.request_timeout:.0f}s")
        kind, payload = self._conn.recv()
        if kind == "error":
            raise RuntimeError(f"planner server error in {what}:\n{payload}")
        return payload

    def _call(self, method: str, *args, index: int = 0, **kwargs):
        self._conn.send(("call", (index, method, args, kwargs)))
        return self._receive(repr(method))

    def send_batch(self, calls: list[tuple[int, str, tuple, dict]]) -> None:
        """Send ``(index, method, args, kwargs)`` calls without waiting; collect the results with ``receive_batch``."""
        self._conn.send(("batch", calls))

    def receive_batch(self) -> list:
        return self._receive("a batch")

    def ping(self) -> str:
        return self._call("ping")

    # -- lifecycle ---------------------------------------------------------------------------
    def close(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
            self._conn = None
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        log = getattr(self, "_log", None)
        if log is not None:
            log.close()
            self._log = None
        try:
            for f in Path(self._dir).glob("*"):
                f.unlink()
            os.rmdir(self._dir)
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class WholeBodyPickClient(_ServerClient):
    """``WholeBodyPickController`` (whole-body cuRobo MPC + pick task logic) in the server process."""

    KIND = "whole_body_pick"

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, close_time: float | None = None) -> np.ndarray:
        return self._call(
            "reset", prims, cube, tuple(float(v) for v in base_xy_yaw), np.asarray(arm_q, dtype=float), float(support_z), close_time
        )

    def act(self, base_xy_yaw, arm_q):
        """One control step; returns a ``whole_body_pick.PickCommand``."""
        return self._call("act", np.asarray(base_xy_yaw, dtype=float), np.asarray(arm_q, dtype=float))

    def tcp_pose(self, q9) -> np.ndarray:
        return self._call("tcp_pose", np.asarray(q9, dtype=float))


def _pick_place_reset_args(prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, place_xy_yaw,
                           carry_waypoint, close_time: float | None = None) -> tuple:
    return (prims, cube, tuple(float(v) for v in base_xy_yaw), np.asarray(arm_q, dtype=float), float(support_z),
            tuple(float(v) for v in place_xy_yaw), tuple(float(v) for v in carry_waypoint), close_time)


def _pick_place_act_args(base_xy_yaw, arm_q, cube_pose) -> tuple:
    return (np.asarray(base_xy_yaw, dtype=float), np.asarray(arm_q, dtype=float), np.asarray(cube_pose, dtype=float))


class WholeBodyPickPlaceClient(_ServerClient):
    """``WholeBodyPickPlaceController`` (pick, carry, place) in the server process."""

    KIND = "whole_body_pick_place"

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, place_xy_yaw, carry_waypoint,
              close_time: float | None = None) -> np.ndarray:
        return self._call("reset", *_pick_place_reset_args(prims, cube, base_xy_yaw, arm_q, support_z, place_xy_yaw,
                                                           carry_waypoint, close_time))

    def act(self, base_xy_yaw, arm_q, cube_pose):
        """One control step with the measured cube pose [7] (world frame); returns a ``whole_body_pick.PickCommand``."""
        return self._call("act", *_pick_place_act_args(base_xy_yaw, arm_q, cube_pose))

    def tcp_pose(self, q9) -> np.ndarray:
        return self._call("tcp_pose", np.asarray(q9, dtype=float))


class ExpertPool:
    """One ``WholeBodyPickPlaceController`` per env, spread over ``n_servers`` server processes (env ``i`` is
    controller ``i // n_servers`` of server ``i % n_servers``). A call for several envs sends one batch to every
    server involved before waiting for any, so the servers work in parallel; within a server the controllers take
    turns. ``mps``: run the servers under a private CUDA MPS daemon (``planning.mps``), without it their solves do not
    overlap on the GPU."""

    def __init__(self, n_envs: int, n_servers: int = 4, mps: bool = True, startup_timeout: float = 900.0,
                 request_timeout: float = 120.0):
        self.n_envs = n_envs
        self.n_servers = max(1, min(n_servers, n_envs))
        self._mps = MpsDaemon().start() if mps else None
        self._servers: list[WholeBodyPickPlaceClient] = []
        try:
            for k in range(self.n_servers):
                count = len(range(k, n_envs, self.n_servers))
                self._servers.append(WholeBodyPickPlaceClient(
                    count, startup_timeout, request_timeout, PROJECT_ROOT / "logs" / f"planner_server_{k}.log",
                    self._mps.client_env if self._mps else None, wait=False))
            for s in self._servers:
                s.wait_ready()
        except BaseException:
            self.close()
            raise

    def _batch(self, method: str, calls: dict[int, tuple]) -> dict:
        per_server: dict[int, list[int]] = {}
        for i in sorted(calls):
            if not 0 <= i < self.n_envs:
                raise IndexError(f"env {i} of {self.n_envs}")
            per_server.setdefault(i % self.n_servers, []).append(i)
        for k, envs in per_server.items():
            self._servers[k].send_batch([(i // self.n_servers, method, calls[i], {}) for i in envs])
        out = {}
        for k, envs in per_server.items():
            out.update(zip(envs, self._servers[k].receive_batch()))
        return out

    def reset(self, requests: dict[int, tuple]) -> dict[int, np.ndarray]:
        """New episodes: ``{env: (prims, cube, base_xy_yaw, arm_q, support_z, place_xy_yaw, carry_waypoint,
        close_time)}`` as ``WholeBodyPickPlaceClient.reset``; returns ``{env: grasp pose}``."""
        return self._batch("reset", {i: _pick_place_reset_args(*a) for i, a in requests.items()})

    def act(self, requests: dict[int, tuple]) -> dict:
        """One control step: ``{env: (base_xy_yaw, arm_q, cube_pose)}`` -> ``{env: PickCommand}``."""
        return self._batch("act", {i: _pick_place_act_args(*a) for i, a in requests.items()})

    def close(self) -> None:
        for s in getattr(self, "_servers", []):
            s.close()
        self._servers = []
        mps = getattr(self, "_mps", None)
        if mps is not None:
            mps.stop()
            self._mps = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
