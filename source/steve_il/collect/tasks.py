"""The tasks the expert collects: what differs between them for ``collect.parallel`` and ``scripts/collect_expert.py``.

* ``pick_place``: the room, drive to the cube, pick it, carry it to the other table, place it (``envs.pick_place_*``,
  the ``whole_body_pick_place`` expert).
* ``pick_lift``: stand at a table, pick the cube, lift it 30 cm; the base does not move (``envs.pick_lift_*``, the
  ``pick_lift`` expert).
* ``approach_pick``: start about a metre from that table, drive up to it, stop short of it, then pick and lift as in
  ``pick_lift`` (``envs.approach_pick_*``, the ``approach_pick`` expert).
* ``approach_pick_side``: approach_pick with the robot's right side to the table, where the tower's ZED 2i looks
  (``envs.approach_pick_side_*``; the policy sees both cameras).
* ``open_door``, ``shelf_pick``: the cabinet on the robot's left, the base standing still (``envs.cabinet_*``, the
  ``cabinet_expert``); ``cabinet_full``: drive up to it, open its door, take the box out and put it on top; ``close_door``: then
  push the door shut.
* ``approach_stack``: as approach_pick, with a second (red-top) cube on the table, the target: pick the green cube
  and put it on the red one (``envs.approach_stack_*``, the ``approach_stack`` expert).

numpy only, apart from ``Task.env_cfg`` and ``Task.place_scene`` (Isaac Lab, imported when called).
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from dataclasses import dataclass

import numpy as np

from steve_il.collect import episode as epi
from steve_il.planning import geometry as geo
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.world import Prim


@dataclass(frozen=True)
class Task:
    name: str
    sample: Callable[[np.random.Generator], object]  # rng -> scenario (base_start, arm_start, cube_prim(), ...)
    cube_prim: Callable[[np.ndarray], Prim]  # measured cube pose [7] -> the cube as the expert sees it
    expert_reset_args: Callable[..., tuple]  # (scenario, cube prim, base_xy_yaw, arm_q, close_time) -> pool.reset args
    outcome: Callable[..., dict]  # (scenario, final cube pose [7], expert phase[, target pose]) -> dict with "success"
    client: str  # planning.client class name
    env_cfg_name: str  # "module:class" of the env config
    success_info: dict  # what success means, for meta.json
    place_scene: Callable | None = None  # (env, env_ids tensor, scenarios) -> None: scene state besides robot and cube
    fixed_base: bool = False  # the env always gets a zero base twist (the expert's plan may still move the base a little)
    max_base_speed: tuple[float, float, float] | None = None  # the env's body-frame twist is scaled down to this
    detector_prompt: str = "a red cube."  # the object detector's text prompt (perception.tracker)
    has_target: bool = False  # a second object, the scene entity "target": its pose goes to the expert and the outcome
    drives: bool = False  # the expert starts by driving up to the table (phase "drive")
    schedule: Callable = epi.GripperSchedule  # cube prim -> the gripper's schedule (``command``, ``close_time``)
    eval_sample: Callable | None = None  # the evaluation's scenarios (default: ``sample``)
    max_time: float = epi.MAX_TIME  # [s] of expert time per episode
    lets_go: bool = False  # a policy has succeeded only with the gripper open (rollout.CabinetJudge)
    outcome_obs: str | None = None  # a privileged observation term given to ``outcome`` as its last argument

    def client_cls(self):
        from steve_il.planning import client

        return getattr(client, self.client)

    def pool(self, envs: int, servers: int, mps: bool = True):
        """The experts of ``envs`` sub-envs: cuRobo servers, or this process for the scripted cabinet experts."""
        if self.client in ("CabinetPool", "CabinetFullPool"):
            from steve_il.planning import cabinet_expert

            return getattr(cabinet_expert, self.client)()
        from steve_il.planning.client import ExpertPool

        return ExpertPool(envs, servers, mps=mps, client_cls=self.client_cls())

    def env_cfg(self):
        import importlib

        module, cls = self.env_cfg_name.split(":")
        return getattr(importlib.import_module(module), cls)()


# -- pick and place ---------------------------------------------------------------------------------------------
def _pick_place() -> Task:
    from steve_il.envs import pick_place_scene as pps

    return Task(
        name="pick_place",
        sample=pps.sample_scenario,
        cube_prim=epi.cube_prim,
        expert_reset_args=lambda sc, cube, base, arm, close_time: epi.expert_reset_args(cube, base, arm, close_time),
        outcome=lambda sc, cube_pose, phase: epi.outcome(cube_pose, phase),
        client="WholeBodyPickPlaceClient",
        env_cfg_name="steve_il.envs.pick_place_env_cfg:PickPlaceEnvCfg",
        success_info={"place_tol": epi.PLACE_TOL, "place_yaw_tol": epi.PLACE_YAW_TOL, "rest_tol": epi.REST_TOL},
    )


# -- pick and lift ----------------------------------------------------------------------------------------------
def pick_lift_outcome(scenario, cube_pose, phase: str) -> dict:
    """``lifted``: the cube's centre above where it rested; ``success``: the expert finished and the cube is at least
    ``LIFT_SUCCESS`` up (it is still in the gripper: the final settle holds the last command for a second)."""
    from steve_il.envs import pick_lift_scene as pls

    c = np.asarray(cube_pose, dtype=float)
    lifted = float(c[2] - scenario.cube_prim().pose[2])
    return dict(lifted=lifted, tilt=float(geo.cube_tilt(c[3:])),
                success=bool(phase == wbc.DONE and lifted >= pls.LIFT_SUCCESS))


def _pick_lift_place_scene(env, env_ids, scenarios) -> None:
    from steve_il.envs.pick_lift_env_cfg import place_table

    place_table(env, env_ids, [sc.table_top_z for sc in scenarios])


def _pick_lift() -> Task:
    from steve_il.envs import pick_lift_scene as pls

    return Task(
        name="pick_lift",
        sample=pls.sample_scenario,
        cube_prim=pls.cube_prim_at,
        expert_reset_args=lambda sc, cube, base, arm, close_time: ([sc.table_prim(), cube], cube, base, arm,
                                                                   sc.table_top_z, close_time),
        outcome=pick_lift_outcome,
        client="PickLiftClient",
        env_cfg_name="steve_il.envs.pick_lift_env_cfg:PickLiftEnvCfg",
        success_info={"lift_success": pls.LIFT_SUCCESS, "lift_height": pls.LIFT_HEIGHT},
        place_scene=_pick_lift_place_scene,
        fixed_base=True,
        detector_prompt=pls.DETECTOR_PROMPT,
    )


def _approach_pick() -> Task:
    from steve_il.envs import approach_pick_scene as aps
    from steve_il.envs import pick_lift_scene as pls

    return Task(
        name="approach_pick",
        sample=aps.sample_scenario,
        cube_prim=pls.cube_prim_at,
        expert_reset_args=lambda sc, cube, base, arm, close_time: ([sc.table_prim(), cube], cube, base, arm,
                                                                   sc.table_top_z, sc.stop, close_time),
        outcome=pick_lift_outcome,
        client="ApproachPickClient",
        env_cfg_name="steve_il.envs.approach_pick_env_cfg:ApproachPickEnvCfg",
        success_info={"lift_success": pls.LIFT_SUCCESS, "lift_height": pls.LIFT_HEIGHT, "stop_gap": aps.STOP_GAP,
                      "approach_speed": list(aps.APPROACH_SPEED)},
        place_scene=_pick_lift_place_scene,
        max_base_speed=aps.APPROACH_SPEED,
        detector_prompt=pls.DETECTOR_PROMPT,
        drives=True,
    )


def _side_place_scene(env, env_ids, scenarios) -> None:
    from steve_il.envs.approach_pick_side_env_cfg import place_desk

    place_desk(env, env_ids, [sc.table_top_z for sc in scenarios])


def _approach_pick_side() -> Task:
    from dataclasses import replace

    from steve_il.envs import approach_pick_side_scene as ss

    base = _approach_pick()
    return replace(base, name="approach_pick_side", sample=ss.sample_scenario, client="ApproachPickSideClient",
                   env_cfg_name="steve_il.envs.approach_pick_side_env_cfg:ApproachPickSideEnvCfg",
                   place_scene=_side_place_scene,
                   success_info={**base.success_info, "stop_gap": ss.STOP_GAP, "side": "right"})


def approach_stack_outcome(scenario, cube_pose, phase: str, target_pose=None) -> dict:
    """``success``: the expert finished (let go, retreated) and the green cube rests squarely on the red one
    (``approach_stack_scene.stacked``)."""
    from steve_il.envs import approach_stack_scene as ass

    t = scenario.target_prim().pose if target_pose is None else target_pose
    r = ass.stack_errors(cube_pose, t)
    r["target_moved"] = float(np.hypot(*(np.asarray(t[:2]) - np.asarray(scenario.target_xy_yaw[:2]))))
    r["success"] = bool(phase == wbc.DONE and ass.stacked(r))
    return r


def _approach_stack_place_scene(env, env_ids, scenarios) -> None:
    from steve_il.envs.approach_stack_env_cfg import place_target

    _pick_lift_place_scene(env, env_ids, scenarios)
    place_target(env, env_ids, np.array([sc.target_prim().pose for sc in scenarios]))


def _approach_stack() -> Task:
    from steve_il.envs import approach_pick_scene as aps
    from steve_il.envs import approach_stack_scene as ass
    from steve_il.envs import pick_lift_scene as pls

    return Task(
        name="approach_stack",
        sample=ass.sample_scenario,
        cube_prim=pls.cube_prim_at,
        expert_reset_args=lambda sc, cube, base, arm, close_time: (
            [sc.table_prim(), cube, sc.target_prim()], cube, base, arm, sc.table_top_z, sc.stop, sc.target_prim(),
            close_time),
        outcome=approach_stack_outcome,
        client="ApproachStackClient",
        env_cfg_name="steve_il.envs.approach_stack_env_cfg:ApproachStackEnvCfg",
        success_info={"stack_tol": ass.STACK_TOL, "stack_yaw_tol": float(ass.STACK_YAW_TOL),
                      "stack_rest_tol": ass.STACK_REST_TOL, "cube_gap": list(ass.CUBE_GAP), "stop_gap": aps.STOP_GAP,
                      "approach_speed": list(aps.APPROACH_SPEED)},
        place_scene=_approach_stack_place_scene,
        max_base_speed=aps.APPROACH_SPEED,
        detector_prompt=pls.DETECTOR_PROMPT,
        has_target=True,
        drives=True,
    )


# -- the cabinet (the robot's left side, the base stands still) --------------------------------------------------


class ClosedGripper:
    """open_door: the fingers stay closed."""

    close_time = 0.0

    def __init__(self, _prim):
        pass

    def command(self, phase: str, dt: float) -> float:
        from steve_il.robots.gripper import GRIP_TARGET

        return GRIP_TARGET


class BoxGripper(epi.GripperSchedule):
    """shelf_pick: as ``GripperSchedule`` for the box's thin side, and held to the end."""

    def __init__(self, _prim):
        from steve_il.envs import cabinet_scene as cs
        from steve_il.robots import gripper

        self.pre = gripper.finger_angle_for_width(cs.BOX_SIZE[0]) - gripper.GRIP_PRE_CLOSE
        self.close_time = epi.FAST_CLOSE + (gripper.GRIP_TARGET - self.pre) / gripper.GRIP_CLOSE_RATE + epi.CLOSED_HOLD
        self._t_closing = None

    def command(self, phase: str, dt: float) -> float:
        from steve_il.robots.gripper import GRIP_TARGET

        return GRIP_TARGET if phase == wbc.DONE else super().command(phase, dt)


def _box_prim(pose) -> Prim:
    from steve_il.envs import cabinet_scene as cs

    return Prim("corny_box", "box", cs.BOX_SIZE, np.asarray(pose, dtype=float))


def _cabinet_place_scene(env, env_ids, scenarios) -> None:
    from steve_il.envs.cabinet_env_cfg import place_doors

    place_doors(env, env_ids, [sc.door for sc in scenarios])


def open_door_outcome(scenario, box_pose, phase: str, door) -> dict:
    from steve_il.envs import cabinet_scene as cs

    b = np.asarray(box_pose, dtype=float)
    moved = float(np.linalg.norm(b[:3] - scenario.box_pose()[:3]))
    door = float(np.asarray(door).reshape(-1)[0])
    return dict(door=door, box_moved=moved,
                success=bool(phase == wbc.DONE and door <= cs.DOOR_SUCCESS and moved < 0.01))


def close_door_outcome(scenario, box_pose, phase: str, door) -> dict:
    from steve_il.envs import cabinet_scene as cs

    r = open_door_outcome(scenario, box_pose, phase, door)
    return {**r, "success": bool(phase == wbc.DONE and r["door"] >= cs.DOOR_SHUT and r["box_moved"] < 0.01)}


def shelf_pick_outcome(scenario, box_pose, phase: str, door) -> dict:
    """``success``: the box is out of the cabinet, in the gripper and upright, and the door has not been pushed."""
    from steve_il.envs import cabinet_scene as cs

    b = np.asarray(box_pose, dtype=float)
    lifted = float(b[2] - scenario.box_pose()[2])
    door_moved = abs(float(np.asarray(door).reshape(-1)[0]) - scenario.door)
    tilt = float(geo.quat_tilt(b[3:]))
    return dict(lifted=lifted, out=float(-b[1]), tilt=tilt, door_moved=door_moved,
                success=bool(phase == wbc.DONE and lifted > cs.LIFT_SUCCESS and b[1] < cs.OUT_SUCCESS
                             and tilt < cs.TILT_SUCCESS and door_moved < 0.01))


DISTURB_P = 0.6  # of the demonstrations have the arm disturbed on the way (``cabinet_expert.Disturbance``)
# where the open_door demonstrations start: at rest; on the way (``mid_start``); at rest, the door half open; at the
# half-open door, the fingers beside the handle / slipped off it; the door open, the fingers still beside the handle
DOOR_STARTS = {"rest": 0.35, "way": 0.20, "ajar": 0.10, "push": 0.22, "slipped": 0.08, "end": 0.05}
# ... the shelf_pick ones: at rest; on the way; in front of the box or already around it, off the line (``box_start``)
BOX_STARTS = {"rest": 0.35, "way": 0.30, "near": 0.35}


def _shelf_pick_starts(rng):
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    sc = cs.sample_shelf_pick(rng)
    kind, arm = rng.choice(list(BOX_STARTS), p=list(BOX_STARTS.values())), None
    if kind == "way":
        arm = ce.mid_start(ce.shelf_pick_moves(sc.box_pose(), 1.0), sc.base_start, sc.arm_start, rng)
    elif kind == "near":
        arm = ce.box_start(sc.box_pose(), sc.base_start, sc.arm_start, rng)
    seed = int(rng.integers(1, 2**31)) if rng.random() < DISTURB_P else 0
    return dataclasses.replace(sc, disturb_seed=seed, arm_start=sc.arm_start if arm is None else tuple(arm))


def _open_door_starts(rng):
    from steve_il.envs import cabinet as cab
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    sc = cs.sample_open_door(rng)
    kind = rng.choice(list(DOOR_STARTS), p=list(DOOR_STARTS.values()))
    door, arm = sc.door, None
    if kind in ("ajar", "push", "slipped"):
        door = float(rng.uniform(-cab.TRAVEL + 0.03, 0.0))
    elif kind == "end":
        door = float(rng.uniform(-cab.TRAVEL, ce.DOOR_END + ce.AT_END - 0.002))
    if kind == "way":
        arm = ce.mid_start(ce.open_door_moves(door), sc.base_start, sc.arm_start, rng)
    elif kind in ("push", "slipped", "end"):
        arm = ce.door_start(kind, door, sc.base_start, sc.arm_start, rng)
    seed = int(rng.integers(1, 2**31)) if rng.random() < DISTURB_P else 0
    return dataclasses.replace(sc, door=door, disturb_seed=seed, start_closed=arm is not None and kind != "way", arm_start=sc.arm_start if arm is None else tuple(arm))


# ... the close_door ones: as cabinet_full leaves the arm; at rest; on the way; at rest, the door half closed; as ``DOOR_STARTS``
CLOSE_STARTS = {"full": 0.28, "rest": 0.20, "way": 0.15, "ajar": 0.08, "push": 0.18, "slipped": 0.07, "end": 0.04}


def _close_door_starts(rng):
    from steve_il.envs import cabinet as cab
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    kind = str(rng.choice(list(CLOSE_STARTS), p=list(CLOSE_STARTS.values())))
    sc = cs.sample_close_door(rng, after_full=kind == "full")
    door, arm = sc.door, None
    if kind in ("ajar", "push", "slipped"):
        door = float(rng.uniform(-cab.TRAVEL, -0.03))
    elif kind == "end":
        door = float(rng.uniform(ce.CLOSE_END - ce.AT_END + 0.002, 0.0))
    if kind == "way":
        arm = ce.mid_start(ce.close_door_moves(door), sc.base_start, sc.arm_start, rng)
    elif kind in ("push", "slipped", "end"):
        arm = ce.door_start(kind, door, sc.base_start, sc.arm_start, rng, close=True)
    seed = int(rng.integers(1, 2**31)) if rng.random() < DISTURB_P else 0
    return dataclasses.replace(sc, door=door, disturb_seed=seed, start_closed=arm is not None and kind != "way",
                               arm_start=sc.arm_start if arm is None else tuple(float(q) for q in arm))


def _cabinet_task(name: str, sample: Callable, eval_sample: str, args, outcome, schedule, info: dict, prompt: str) -> Task:
    from steve_il.envs import cabinet_scene as cs

    return Task(name=name, sample=sample, eval_sample=getattr(cs, eval_sample), cube_prim=_box_prim, expert_reset_args=args,
                outcome=outcome, client="CabinetPool", env_cfg_name="steve_il.envs.cabinet_env_cfg:CabinetEnvCfg",
                success_info=info, place_scene=_cabinet_place_scene, fixed_base=True, detector_prompt=prompt,
                schedule=schedule, outcome_obs="door_pos")


def _open_door() -> Task:
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    return _cabinet_task("open_door", _open_door_starts, "sample_open_door",
                         lambda sc, box, base, arm, close: (ce.open_door_moves(sc.door, ce.tcp_in_world(base, arm)), base, arm,
                                                            sc.disturb_seed),
                         open_door_outcome, ClosedGripper, {"door": cs.DOOR_SUCCESS}, "a red handle.")


def _close_door() -> Task:
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    return _cabinet_task("close_door", _close_door_starts, "sample_close_door",
                         lambda sc, box, base, arm, close: (ce.close_door_moves(sc.door, ce.tcp_in_world(base, arm)), base, arm,
                                                            sc.disturb_seed),
                         close_door_outcome, ClosedGripper, {"door": cs.DOOR_SHUT}, "a red handle.")


def _shelf_pick() -> Task:
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    return _cabinet_task("shelf_pick", _shelf_pick_starts, "sample_shelf_pick",
                         lambda sc, box, base, arm, close: (
                             ce.shelf_pick_moves(box.pose, close, ce.tcp_in_world(base, arm)), base, arm, sc.disturb_seed),
                         shelf_pick_outcome, BoxGripper, {"lifted": cs.LIFT_SUCCESS, "y": cs.OUT_SUCCESS},
                         "a small yellow box.")


class FullGripper(BoxGripper):
    """cabinet_full: closed to open the door, open to take the box, closed around it, open to let go."""

    closed = True

    def start(self, scenario) -> None:
        from steve_il.planning import cabinet_expert as ce

        self.closed = not ce.picking(scenario)

    def command(self, phase: str, dt: float) -> float:
        from steve_il.robots.gripper import GRIP_OPEN, GRIP_TARGET

        if phase == wbc.CLOSING:
            self.closed = True
            return super().command(phase, dt)
        if phase == wbc.OPENING:
            self.closed = False
        return GRIP_TARGET if self.closed else GRIP_OPEN


def cabinet_full_outcome(scenario, box_pose, phase: str, door) -> dict:
    """``success``: the box stands on the cabinet's top near its front edge, the door is open."""
    from steve_il.envs import cabinet as cab
    from steve_il.envs import cabinet_scene as cs

    b = np.asarray(box_pose, dtype=float)
    door = float(np.asarray(door).reshape(-1)[0])
    high, tilt = float(b[2] - cab.TOP - cs.BOX_SIZE[2] / 2), float(geo.quat_tilt(b[3:]))
    on_top = (abs(high) < cs.TOP_REST and tilt < cs.TOP_TILT and cs.TOP_Y[0] < b[1] < cs.TOP_Y[1]
              and abs(b[0]) < cab.WIDTH / 2 - cs.TOP_X_MARGIN)
    return dict(door=door, above_top=high, tilt=tilt, box_x=float(b[0]), box_y=float(b[1]), lifted=float(b[2] - scenario.box_pose()[2]),
                success=bool(phase == wbc.DONE and on_top and door <= cs.DOOR_SUCCESS))


# where the cabinet_full demonstrations start: away from the cabinet / at the end of the drive; with the door ajar at the stop;
# with the arm at work (as ``DOOR_STARTS``, ``BOX_STARTS``) and the base a little off the stop
FULL_STARTS = {"drive": 0.34, "near": 0.14, "ajar": 0.05, "way": 0.07, "push": 0.10, "slipped": 0.05, "end": 0.04,
               "pick_rest": 0.05, "pick_way": 0.08, "pick_near": 0.08}


def _cabinet_full_starts(rng):
    from steve_il.envs import cabinet as cab
    from steve_il.envs import cabinet_scene as cs
    from steve_il.planning import cabinet_expert as ce

    kind = str(rng.choice(list(FULL_STARTS), p=list(FULL_STARTS.values())))
    stage = "drive" if kind in ("drive", "near") else "pick" if kind.startswith("pick") else "door"
    sc = cs.sample_cabinet_full(rng, near=kind == "near", stage=stage)
    door, arm = sc.door, None
    if kind in ("ajar", "push", "slipped"):
        door = float(rng.uniform(-cab.TRAVEL + 0.03, 0.0))
    elif kind == "end":
        door = float(rng.uniform(-cab.TRAVEL, ce.DOOR_END + ce.AT_END - 0.002))
    if kind == "way":
        arm = ce.mid_start(ce.open_door_moves(door), sc.base_start, sc.arm_start, rng)
    elif kind in ("push", "slipped", "end"):
        arm = ce.door_start(kind, door, sc.base_start, sc.arm_start, rng)
    elif kind == "pick_way":
        arm = ce.mid_start(ce.shelf_pick_moves(sc.box_pose(), 1.0), sc.base_start, sc.arm_start, rng)
    elif kind == "pick_near":
        arm = ce.box_start(sc.box_pose(), sc.base_start, sc.arm_start, rng)
    seed = int(rng.integers(1, 2**31)) if rng.random() < DISTURB_P else 0
    return dataclasses.replace(
        sc, door=door, disturb_seed=seed, arm_start=sc.arm_start if arm is None else tuple(arm),
        drive=stage == "drive" or stage == "door" and arm is None,  # the arm at rest and the door not open: to the stop first
        start_closed=arm is not None and kind in ("push", "slipped", "end"))


def _cabinet_full() -> Task:
    from steve_il.envs import cabinet_scene as cs

    base = _cabinet_task("cabinet_full", _cabinet_full_starts, "sample_cabinet_full",
                         lambda sc, box, base, arm, close: (sc, box.pose, base, arm, close), cabinet_full_outcome, FullGripper,
                         {"door": cs.DOOR_SUCCESS, "box_y": list(cs.TOP_Y), "above_top": cs.TOP_REST, "stop_gap": cs.STOP_GAP},
                         "a small yellow box.")
    return dataclasses.replace(base, client="CabinetFullPool", env_cfg_name="steve_il.envs.cabinet_env_cfg:CabinetFullEnvCfg",
                               fixed_base=False, drives=True, max_base_speed=cs.DRIVE_SPEED, max_time=100.0, lets_go=True)


TASKS = {"pick_place": _pick_place, "pick_lift": _pick_lift, "approach_pick": _approach_pick,
         "approach_pick_side": _approach_pick_side,
         "approach_stack": _approach_stack, "open_door": _open_door, "shelf_pick": _shelf_pick,
         "close_door": _close_door, "cabinet_full": _cabinet_full}


def get(name: str) -> Task:
    return TASKS[name]()
