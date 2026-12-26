"""The tasks the expert collects: what differs between them for ``collect.parallel`` and ``scripts/collect_expert.py``.

* ``pick_place``: the room, drive to the cube, pick it, carry it to the other table, place it (``envs.pick_place_*``,
  the ``whole_body_pick_place`` expert).
* ``pick_lift``: stand at a table, pick the cube, lift it 30 cm; the base does not move (``envs.pick_lift_*``, the
  ``pick_lift`` expert).
* ``approach_pick``: start about a metre from that table, drive up to it, stop short of it, then pick and lift as in
  ``pick_lift`` (``envs.approach_pick_*``, the ``approach_pick`` expert).
* ``approach_pick_side``: approach_pick with the robot's right side to the table, where the tower's ZED 2i looks
  (``envs.approach_pick_side_*``; the policy sees both cameras).
* ``approach_stack``: as approach_pick, with a second (red-top) cube on the table, the target: pick the green cube
  and put it on the red one (``envs.approach_stack_*``, the ``approach_stack`` expert).

numpy only, apart from ``Task.env_cfg`` and ``Task.place_scene`` (Isaac Lab, imported when called).
"""

from __future__ import annotations

from collections.abc import Callable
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

    def client_cls(self):
        from steve_il.planning import client

        return getattr(client, self.client)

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


TASKS = {"pick_place": _pick_place, "pick_lift": _pick_lift, "approach_pick": _approach_pick,
         "approach_pick_side": _approach_pick_side,
         "approach_stack": _approach_stack}


def get(name: str) -> Task:
    return TASKS[name]()
