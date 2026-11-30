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


class WholeBodyPickController:
    def __init__(self, mpc: WholeBodyMpc, schedule: wbc.WeightSchedule | None = None, close_time: float = 0.6):
        self.mpc = mpc
        self.schedule = schedule or wbc.WeightSchedule()
        self.close_time = close_time
        self.dt = mpc.control_dt

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, close_time: float | None = None) -> np.ndarray:
        """New episode. ``prims``: the collision world including ``cube``; ``close_time``: how long the arm holds still
        at the grasp while the gripper closes (default: the constructor's). Returns the latched grasp pose [7]."""
        cands = grasps.topdown_grasps(cube, support_z)
        self.grasp = cands[wbc.choose_grasp(cands, base_xy_yaw)]
        self.task = wbc.PickTask(self.grasp, close_time=self.close_time if close_time is None else close_time)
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
        dt = self.dt
        q = np.array([*base_xy_yaw, *arm_q], dtype=float)
        tcp, tcp_ahead = self.mpc.tcp_poses(np.stack([q, q + self.v_ref * dt]))
        speed = float(np.linalg.norm(tcp_ahead[:3] - tcp[:3]) / dt)  # commanded TCP speed
        task = self.task
        goal = task.step(tcp, speed, dt)
        if task.contact_collision != self._contact_on:
            self._contact_on = task.contact_collision
            self.mpc.enable_obstacle(self.cube_name, self._contact_on)
            self.mpc.enable_finger_collision(self._contact_on)

        cmd_extra = {}
        if self.k % self.mpc.steps_per_solve == 0 or self.plan is None:
            # the weights follow how far the gripper is off the grasp sideways (the funnel offset: hovering right
            # above the cube counts as near); once the gripper closes they stay at their "near" values
            d = task.funnel.offset(tcp, self.grasp) if task.phase == wbc.APPROACH else 0.0
            w = self.schedule(d)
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
            phase=task.phase,
            goal=goal,
            tcp=tcp,
            **cmd_extra,
        )
