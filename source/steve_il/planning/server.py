"""Process that owns the cuRobo expert and answers requests from its client in the Isaac Sim process:
``whole_body_pick`` -> ``WholeBodyPickController`` on a ``WholeBodyMpc`` (client ``WholeBodyPickClient``),
``whole_body_pick_place`` -> ``WholeBodyPickPlaceController`` (client ``WholeBodyPickPlaceClient``).

Started by the client (never by hand); one client per server. Protocol over a
``multiprocessing.connection`` Unix socket: the client sends ``(method, args, kwargs)`` and gets
``("ok", result)`` or ``("error", traceback_text)`` back. After the planner has been built and
warmed up the server sends ``("ready", None)``. It exits when the client disconnects.

    python -m steve_il.planning.server SOCKET_PATH whole_body_pick   # authkey in env STEVE_PLANNER_AUTHKEY (hex)
"""

from __future__ import annotations

import os
import sys
import traceback
from multiprocessing.connection import Listener

# methods a client may call, per kind of server (everything else is refused)
METHODS = {
    "whole_body_pick": frozenset({"reset", "act", "tcp_pose", "ping"}),
    "whole_body_pick_place": frozenset({"reset", "act", "tcp_pose", "ping"}),
}


def _build(kind: str):
    if kind == "whole_body_pick":
        from steve_il.planning.whole_body_mpc import WholeBodyMpc
        from steve_il.planning.whole_body_pick import WholeBodyPickController

        ctrl = WholeBodyPickController(WholeBodyMpc())
        ctrl.tcp_pose = ctrl.mpc.tcp_pose
        return ctrl
    if kind == "whole_body_pick_place":
        from steve_il.planning.whole_body_mpc import WholeBodyMpc
        from steve_il.planning.whole_body_pick_place import WholeBodyPickPlaceController

        ctrl = WholeBodyPickPlaceController(WholeBodyMpc())
        ctrl.tcp_pose = ctrl.mpc.tcp_pose
        return ctrl
    raise ValueError(f"unknown server kind {kind!r}")


def serve(socket_path: str, authkey: bytes, kind: str = "whole_body_pick") -> None:
    planner = _build(kind)
    methods = METHODS[kind]
    with Listener(socket_path, family="AF_UNIX", authkey=authkey) as listener:
        conn = listener.accept()
        conn.send(("ready", None))
        while True:
            try:
                method, args, kwargs = conn.recv()
            except (EOFError, ConnectionError):
                return
            try:
                if method not in methods:
                    raise ValueError(f"unknown method {method!r}")
                result = "pong" if method == "ping" else getattr(planner, method)(*args, **kwargs)
                conn.send(("ok", result))
            except Exception:  # noqa: BLE001 - reported to the client, the server keeps running
                conn.send(("error", traceback.format_exc()))


if __name__ == "__main__":
    serve(sys.argv[1], bytes.fromhex(os.environ["STEVE_PLANNER_AUTHKEY"]), sys.argv[2] if len(sys.argv) > 2 else "whole_body_pick")
