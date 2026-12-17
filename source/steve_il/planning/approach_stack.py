"""The approach-and-stack expert: drive up to the table, pick the green cube, put it on the red one. Runs where cuRobo
runs (``planning.server`` kind ``approach_stack``, client ``planning.client.ApproachStackClient``).

    ctrl = ApproachStackController(WholeBodyMpc(base_velocity_scale=...))
    ctrl.reset(prims, cube, base_xy_yaw, arm_q, support_z, stop, target)   # world frame; target: the red cube
    while True:
        cmd = ctrl.act(base_xy_yaw_measured, arm_q_measured, cube_pose_measured, target_pose_measured)
        # cmd.phase: drive -> approach / closing / lift -> place / opening / retreat -> done

* drive and pick: ``ApproachPickController`` (the look pose aims between the two cubes), lifting ``STACK_LIFT``; its
  grasp (the least wrist turn) does not depend on the red cube: the camera mostly does not see it by then, so a policy
  could not know (v1 kept the fingers off the red cube's side: its policy often hovered instead of grasping).
* carry (phase ``carry``, the base held still from the stop on): to the look pose ``approach_stack_scene.carry_look``,
  fixed relative to the base, the red cube in view; there, where the cube sits in the hand is measured
  (``held_offset``, true cube pose) and the TCP pose that puts it on the red cube (measured then), edges lined up, is
  latched: of the four (a cube looks the same every 90 degrees) the one with the least wrist turn. Then to
  ``align_pose``: turned, above it and a little back, the red cube still in view.
* place: ``PlaceTask`` without a carry: the place pose through a funnel ``PLACE_FUNNEL_HEIGHT`` high (the held cube stays
  above the red one until it is over it), open when there and still, retreat ``RETREAT_HEIGHT`` up. Contact collision
  is off from the grasp on (the green cube is in the hand); the red cube stays an obstacle until the held cube is over
  it (the held cube is not in cuRobo's model: the heights keep it clear).
"""

from __future__ import annotations

import numpy as np

from steve_il.envs import approach_stack_scene as ass
from steve_il.planning import geometry as geo
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.approach_pick import ApproachPickController
from steve_il.planning.whole_body_mpc import WholeBodyMpc
from steve_il.planning.whole_body_pick import PickCommand
from steve_il.planning.whole_body_pick_place import RELEASE_CLEARANCE
from steve_il.planning.world import Prim

# placing with the base held still: the pick-and-place's place weights (pose term along the plan) and the fixed base
STACK_SCHEDULE = wbc.WeightSchedule(comfort_far=0.0, comfort_near=0.0, base_hold_far=1000.0, base_hold_near=1000.0,
                                    non_terminal_far=0.1)
LOOK_TOL, LOOK_YAW_TOL = 0.02, np.radians(5.0)  # [m], [rad] at the look pose
ALIGN_TOL, ALIGN_YAW_TOL = 0.01, np.radians(3.0)  # [m], [rad] lined up: come down from here


def _at(tcp, goal, tol: float, yaw_tol: float) -> bool:
    return bool(np.linalg.norm(tcp[:3] - goal[:3]) < tol and wbc.yaw_error(tcp[3:], goal[3:]) < yaw_tol)


class ApproachStackController(ApproachPickController):
    def __init__(self, mpc: WholeBodyMpc, close_time: float = 0.6):
        super().__init__(mpc, lift_height=ass.STACK_LIFT, close_time=close_time)
        self.place_task: wbc.PlaceTask | None = None
        self.look: np.ndarray | None = None
        self.align: np.ndarray | None = None

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, stop, target: Prim,
              close_time: float | None = None) -> np.ndarray:
        """New episode: drive to ``stop``, pick ``cube``, put it on ``target`` (its pose at the reset; the one measured
        at the look pose is used). ``prims`` include both cubes."""
        self.target = target
        self.place_task = self.look = self.align = None
        self._target_on = True
        grasp = super().reset(prims, cube, base_xy_yaw, arm_q, support_z, stop, close_time)
        mid = ass.look_point(cube.pose, target.pose)
        self.cube_top = np.array([*mid, cube.pose[2] + cube.height / 2])  # the look pose aims between the cubes
        return grasp

    def _latch_place(self, tcp, cube_pose, target_pose) -> None:
        t = np.asarray(target_pose, dtype=float)
        xyz = np.array([t[0], t[1], t[2] + self.target.height + RELEASE_CLEARANCE])  # the held cube's centre
        cands = wbc.place_tcp_poses(xyz, geo.quat_to_yaw(t[3:]), *wbc.held_offset(tcp, np.asarray(cube_pose, float)))
        place = cands[wbc.nearest_grasp(cands, tcp[3:])]
        funnel = wbc.Funnel(height=ass.PLACE_FUNNEL_HEIGHT, inner=0.02, outer=0.06)
        self.align = ass.align_pose(place)
        self.place_task = wbc.PlaceTask(place, carry=None, funnel=funnel, retreat_height=ass.RETREAT_HEIGHT)
        self.stall = wbc.StallDetector()

    def act(self, base_xy_yaw, arm_q, cube_pose=None, target_pose=None) -> PickCommand:
        """One control step. ``cube_pose`` and ``target_pose`` [7] (world, measured) are needed once the cube is
        lifted."""
        if self.look is None:
            cmd = super().act(base_xy_yaw, arm_q)
            if cmd.phase != wbc.DONE:
                return cmd
            self.look = ass.carry_look(base_xy_yaw, self.support_z)
            self.stall = wbc.StallDetector()
        q, tcp, speed = self._measure(base_xy_yaw, arm_q)
        self._set_contact(False)
        if self.place_task is None:
            if not _at(tcp, self.look, LOOK_TOL, LOOK_YAW_TOL):
                return self._still(q, tcp, speed, self.look, wbc.CARRY)
            if cube_pose is None or target_pose is None:
                raise ValueError("act() needs the measured cube and target poses once the cube is lifted")
            self._latch_place(tcp, cube_pose, target_pose)
        if self.align is not None:
            if not _at(tcp, self.align, ALIGN_TOL, ALIGN_YAW_TOL):
                return self._still(q, tcp, speed, self.align, wbc.CARRY)
            self.align = None
        task = self.place_task
        goal = task.step(base_xy_yaw, tcp, speed, self.dt)
        d = task.funnel.offset(tcp, task.place) if task.phase == wbc.PLACE else 0.0
        if self._target_on and (task.phase != wbc.PLACE or d < task.funnel.inner):
            self._target_on = False  # the held cube is over the red one (or placed): nothing else can touch it
            self.mpc.enable_obstacle(self.target.name, False)
        return self._still(q, tcp, speed, goal, task.phase, d)

    def _still(self, q, tcp, speed: float, goal, phase: str, d: float | None = None) -> PickCommand:
        """Track ``goal`` with the base standing still; ``d``: the weights' distance (default: how far off it is)."""
        d = wbc.Funnel().offset(tcp, goal) if d is None else d
        cmd = self._track(q, tcp, speed, goal, d, phase, schedule=STACK_SCHEDULE)
        cmd.base_twist = np.zeros(3)
        return cmd
