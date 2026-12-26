"""Process that owns cuRobo experts and answers requests from its client in the Isaac Sim process:
``whole_body_pick`` -> ``WholeBodyPickController`` on a ``WholeBodyMpc`` (client ``WholeBodyPickClient``),
``whole_body_pick_place`` -> ``WholeBodyPickPlaceController`` (clients ``WholeBodyPickPlaceClient``, ``ExpertPool``),
``pick_lift`` -> ``WholeBodyPickController`` with the base held still and the lift of ``envs.pick_lift_scene``
(``PickLiftClient``, ``ExpertPool(client_cls=PickLiftClient)``), ``approach_pick`` -> ``ApproachPickController``
(drive up to the table, then the pick-and-lift expert; ``ApproachPickClient``), ``approach_pick_side`` -> the same with
the robot's right side to the table (``ApproachPickSideClient``), ``approach_stack`` ->
``ApproachStackController`` (drive up, pick the green cube, put it on the red one; ``ApproachStackClient``).

Started by the client (never by hand); one client per server. The server builds ``n`` independent controllers of
its kind (one per simulated env it serves). Protocol over a ``multiprocessing.connection`` Unix socket; the client
sends

* ``("call", (i, method, args, kwargs))``: ``method`` of controller ``i``, answered ``("ok", result)``
* ``("batch", [(i, method, args, kwargs), ...])``: the calls in order, answered ``("ok", [result, ...])``

or gets ``("error", traceback_text)`` back. After the controllers have been built and warmed up the server sends
``("ready", None)``. It exits when the client disconnects.

    python -m steve_il.planning.server SOCKET_PATH whole_body_pick_place 8   # authkey in env STEVE_PLANNER_AUTHKEY (hex)
"""

from __future__ import annotations

import os
import sys
import traceback
from multiprocessing.connection import Listener


def _whole_body_pick():
    from steve_il.planning.whole_body_mpc import WholeBodyMpc
    from steve_il.planning.whole_body_pick import WholeBodyPickController

    ctrl = WholeBodyPickController(WholeBodyMpc())
    ctrl.tcp_pose = ctrl.mpc.tcp_pose
    return ctrl


def _whole_body_pick_place():
    from steve_il.planning.whole_body_mpc import WholeBodyMpc
    from steve_il.planning.whole_body_pick_place import WholeBodyPickPlaceController

    ctrl = WholeBodyPickPlaceController(WholeBodyMpc())
    ctrl.tcp_pose = ctrl.mpc.tcp_pose
    return ctrl


def _pick_lift():
    from steve_il.envs import pick_lift_scene as pls
    from steve_il.planning.whole_body_control import FIXED_BASE_SCHEDULE
    from steve_il.planning.whole_body_mpc import WholeBodyMpc
    from steve_il.planning.whole_body_pick import WholeBodyPickController

    ctrl = WholeBodyPickController(WholeBodyMpc(), schedule=FIXED_BASE_SCHEDULE, lift_height=pls.LIFT_HEIGHT,
                                   nearest_grasp=True)
    ctrl.tcp_pose = ctrl.mpc.tcp_pose
    return ctrl


def _approach_pick():
    from steve_il.envs import approach_pick_scene as aps
    from steve_il.envs import pick_lift_scene as pls
    from steve_il.planning.approach_pick import ApproachPickController
    from steve_il.planning.whole_body_mpc import WholeBodyMpc
    from steve_il.robots import base_limits as lim

    ctrl = ApproachPickController(WholeBodyMpc(base_velocity_scale=lim.plan_velocity_scale(aps.APPROACH_SPEED)),
                                  lift_height=pls.LIFT_HEIGHT)
    ctrl.tcp_pose = ctrl.mpc.tcp_pose
    return ctrl


def _approach_pick_side():
    from steve_il.envs import approach_pick_side_scene as ss
    from steve_il.envs import pick_lift_scene as pls
    from steve_il.planning.approach_pick import ApproachPickController
    from steve_il.planning.whole_body_mpc import WholeBodyMpc
    from steve_il.robots import base_limits as lim

    ctrl = ApproachPickController(WholeBodyMpc(base_velocity_scale=lim.plan_velocity_scale(ss.APPROACH_SPEED)),
                                  lift_height=pls.LIFT_HEIGHT, look_goal=ss.look_goal)
    ctrl.tcp_pose = ctrl.mpc.tcp_pose
    return ctrl


def _approach_stack():
    from steve_il.envs import approach_pick_scene as aps
    from steve_il.planning.approach_stack import ApproachStackController
    from steve_il.planning.whole_body_mpc import WholeBodyMpc
    from steve_il.robots import base_limits as lim

    ctrl = ApproachStackController(WholeBodyMpc(base_velocity_scale=lim.plan_velocity_scale(aps.APPROACH_SPEED)))
    ctrl.tcp_pose = ctrl.mpc.tcp_pose
    return ctrl


class _Echo:
    """For tests (no cuRobo): ``reset`` remembers its arguments, ``act`` returns them with its own; an ``act`` whose
    first argument starts with a negative number kills the process, as a crashed CUDA context would."""

    def __init__(self):
        self.reset_args = None

    def reset(self, *args):
        self.reset_args = args
        return "reset"

    def act(self, *args):
        if len(args) and float(args[0][0]) < 0:
            os._exit(3)
        return (self.reset_args, args)


# kind -> (builder of one controller, methods a client may call; everything else is refused)
KINDS = {
    "whole_body_pick": (_whole_body_pick, frozenset({"reset", "act", "tcp_pose"})),
    "whole_body_pick_place": (_whole_body_pick_place, frozenset({"reset", "act", "tcp_pose"})),
    "pick_lift": (_pick_lift, frozenset({"reset", "act", "tcp_pose"})),
    "approach_pick": (_approach_pick, frozenset({"reset", "act", "tcp_pose"})),
    "approach_pick_side": (_approach_pick_side, frozenset({"reset", "act", "tcp_pose"})),
    "approach_stack": (_approach_stack, frozenset({"reset", "act", "tcp_pose"})),
    "echo": (_Echo, frozenset({"reset", "act"})),
}


def _dispatch(controllers: list, methods: frozenset, call) -> object:
    i, method, args, kwargs = call
    if method == "ping":
        return "pong"
    if method not in methods:
        raise ValueError(f"unknown method {method!r}")
    if not 0 <= i < len(controllers):
        raise IndexError(f"controller {i} of {len(controllers)}")
    return getattr(controllers[i], method)(*args, **kwargs)


def serve(socket_path: str, authkey: bytes, kind: str = "whole_body_pick", n: int = 1) -> None:
    build, methods = KINDS[kind]
    controllers = [build() for _ in range(n)]
    with Listener(socket_path, family="AF_UNIX", authkey=authkey) as listener:
        conn = listener.accept()
        conn.send(("ready", None))
        while True:
            try:
                request, payload = conn.recv()
            except (EOFError, ConnectionError):
                return
            try:
                if request == "call":
                    result = _dispatch(controllers, methods, payload)
                elif request == "batch":
                    result = [_dispatch(controllers, methods, call) for call in payload]
                else:
                    raise ValueError(f"unknown request {request!r}")
                conn.send(("ok", result))
            except Exception:  # noqa: BLE001 - reported to the client, the server keeps running
                conn.send(("error", traceback.format_exc()))


if __name__ == "__main__":
    serve(sys.argv[1], bytes.fromhex(os.environ["STEVE_PLANNER_AUTHKEY"]),
          sys.argv[2] if len(sys.argv) > 2 else "whole_body_pick", int(sys.argv[3]) if len(sys.argv) > 3 else 1)
