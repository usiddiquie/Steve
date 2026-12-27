"""The whole-body pick expert: task logic + MPC, one call per control step. Runs where cuRobo runs.

    ctrl = WholeBodyPickController(WholeBodyMpc())
    ctrl.reset(prims, cube, base_xy_yaw, arm_q)           # world frame; picks and latches the grasp
    while True:
        cmd = ctrl.act(base_xy_yaw_measured, arm_q_measured)
        # cmd.arm_target: joint targets one control step ahead; cmd.base_twist: body-frame (vx, vy, wz)
        # cmd.phase: approach / closing / lift / done; the gripper should close from "closing" on

Every ``steps_per_solve`` control steps one MPC solve from the measured state (velocity / acceleration from the
plan being executed); in between the latest plan is followed. Task events, funnel goal and cost weights:
``whole_body_control``. Inside Isaac Sim use ``planning.client.WholeBodyPickClient`` (same ``reset`` / ``act``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from steve_il.planning import geometry as geo
from steve_il.planning import grasps
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.whole_body_mpc import MpcPlan, WholeBodyMpc
from steve_il.planning.world import Prim


@dataclass
class PickCommand:
    arm_target: np.ndarray  # [6] joint positions for the next control step
    base_twist: np.ndarray  # [3] body frame (vx, vy, wz) for the next control step
    phase: str
    goal: np.ndarray  # [7] TCP goal of this step (world)
    tcp: np.ndarray  # [7] TCP pose of the measured state (world)
    solve_time: float | None = None  # [s] when this step solved
    feasible: bool | None = None
    stall_reset: bool = False
    weights: dict = field(default_factory=dict)
    arm_offset: np.ndarray | None = None  # [6] added to what the env gets, not to the recorded action (cabinet_expert.Disturbance)


class WholeBodyPickController:
    def __init__(self, mpc: WholeBodyMpc, schedule: wbc.WeightSchedule | None = None, close_time: float = 0.6,
                 lift_height: float = 0.20, nearest_grasp: bool = False):
        self.mpc = mpc
        self.nearest_grasp = nearest_grasp  # the grasp with the least wrist turn, not the one along the line to the base
        self.schedule = schedule or wbc.WeightSchedule()
        self.close_time = close_time
        self.lift_height = lift_height  # [m] the TCP goes this far up from the grasp
        self.dt = mpc.control_dt

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, close_time: float | None = None) -> np.ndarray:
        """New episode. ``prims``: the collision world including ``cube``; ``close_time``: how long the arm holds still
        at the grasp while the gripper closes (default: the constructor's). Returns the latched grasp pose [7]."""
        cands = grasps.topdown_grasps(cube, support_z)
        if self.nearest_grasp:
            world_tcp = geo.base_to_world(self.mpc.tcp_pose(np.array([0.0, 0.0, 0.0, *arm_q])), base_xy_yaw)
            self.grasp = cands[wbc.nearest_grasp(cands, world_tcp[3:])]
        else:
            self.grasp = cands[wbc.choose_grasp(cands, base_xy_yaw)]
        self.task = wbc.PickTask(self.grasp, close_time=self.close_time if close_time is None else close_time,
                                 lift_height=self.lift_height)
        self.stall = wbc.StallDetector()
        self.cube_name = cube.name
        self.mpc.set_world(prims)  # the cube is an obstacle again
        self.mpc.enable_finger_collision(True)
        self._contact_on = True
        self.mpc.reset(np.array([*base_xy_yaw, *arm_q]))
        self.v_ref, self.a_ref = np.zeros(9), np.zeros(9)
        self.plan: MpcPlan | None = None
        self.t_plan = 0.0
        self.k = 0
        return self.grasp

    def act(self, base_xy_yaw, arm_q) -> PickCommand:
        q, tcp, speed = self._measure(base_xy_yaw, arm_q)
        task = self.task
        goal = task.step(tcp, speed, self.dt)
        self._set_contact(task.contact_collision)
        # the weights follow how far the gripper is off the grasp sideways (the funnel offset: hovering right above
        # the cube counts as near); once the gripper closes they stay at their "near" values
        d = task.funnel.offset(tcp, self.grasp) if task.phase == wbc.APPROACH else 0.0
        return self._track(q, tcp, speed, goal, d, task.phase)

    # -- shared with the pick-and-place controller --------------------------------------------
    def _measure(self, base_xy_yaw, arm_q) -> tuple[np.ndarray, np.ndarray, float]:
        """Configuration [9], TCP pose [7] and commanded TCP speed [m/s] of the measured state."""
        q = np.array([*base_xy_yaw, *arm_q], dtype=float)
        tcp, tcp_ahead = self.mpc.tcp_poses(np.stack([q, q + self.v_ref * self.dt]))
        return q, tcp, float(np.linalg.norm(tcp_ahead[:3] - tcp[:3]) / self.dt)

    def _set_contact(self, on: bool) -> None:
        """Contact collision: the cube as an obstacle and the fingers' collision spheres."""
        if on != self._contact_on:
            self._contact_on = on
            self.mpc.enable_obstacle(self.cube_name, on)
            self.mpc.enable_finger_collision(on)

    def _track(self, q, tcp, speed: float, goal: np.ndarray, d: float, phase: str, base_target=None,
               base_weight: float | None = None, schedule: wbc.WeightSchedule | None = None) -> PickCommand:
        """Solve (every ``steps_per_solve`` steps) towards ``goal`` with the weights for distance ``d`` and follow the
        latest plan one control step. ``base_target`` (x, y, yaw) with ``base_weight``: pull the base there instead of
        holding it (``WholeBodyMpc.set_base_target``). ``schedule``: other weights than the controller's."""
        dt = self.dt
        cmd_extra = {}
        if self.k % self.mpc.steps_per_solve == 0 or self.plan is None:
            w = (schedule or self.schedule)(d)
            if base_target is not None:
                w["base_hold"] = base_weight
            self.mpc.set_base_target(base_target)
            self.mpc.set_target_weights(w["comfort"], w["base_hold"])
            self.mpc.set_pose_weight(w["position"], w["orientation"], w["non_terminal"])
            self.mpc.set_goal(goal)
            self.plan, self.t_plan = self.mpc.step(q, self.v_ref, self.a_ref), 0.0
            plan_end = self.mpc.tcp_pose(self.plan.position[-1])
            reset = self.stall.update(
                float(np.linalg.norm(tcp[:3] - goal[:3])), float(np.linalg.norm(plan_end[:3] - goal[:3])), speed
            )
            if reset:
                self.mpc.reset_warm_start(q)
            cmd_extra = dict(solve_time=self.plan.solve_time, feasible=self.plan.feasible, stall_reset=reset, weights=w)
        q_next, self.v_ref, self.a_ref = self.plan.at(self.t_plan + dt)
        _, v_mid, _ = self.plan.at(self.t_plan + 0.5 * dt)
        self.t_plan += dt
        self.k += 1
        return PickCommand(
            arm_target=q_next[3:].copy(),
            base_twist=wbc.body_twist(v_mid[:3], q[2]),
            phase=phase,
            goal=goal,
            tcp=tcp,
            **cmd_extra,
        )
