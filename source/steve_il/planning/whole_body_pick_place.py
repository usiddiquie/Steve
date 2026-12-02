"""The whole-body pick-and-place expert: the pick expert, then carry the cube to a target pose and put it down.

    ctrl = WholeBodyPickPlaceController(WholeBodyMpc())
    ctrl.reset(prims, cube, base_xy_yaw, arm_q, support_z, place_xy_yaw, carry_waypoint)   # world frame
    while True:
        cmd = ctrl.act(base_xy_yaw_measured, arm_q_measured, cube_pose_measured)
        # cmd.phase: approach / closing / lift (the pick) -> carry / place / opening / retreat -> done
        # the gripper closes from "closing" on and opens from "opening" on

Pick: ``WholeBodyPickController`` unchanged (approach through the funnel, close, lift 20 cm). Once the cube is up,
the controller measures where it sits in the hand (``whole_body_control.held_offset``; the expert may use the true
cube pose) and latches the TCP pose that puts it at the target (measured again when the carry ends: the cube creeps a
few millimetres in the pads while carried, enough to land it on the table short of the pose), of the four (the cube looks the same every 90
degrees) the one whose finger-closing line points most nearly away from the base, like the grasp
(``place_tcp_poses``, ``choose_grasp``). From there ``PlaceTask``:

* carry (``Carry``): a carrot pose runs ahead of the base (at most 0.4 m, 0.5 rad) towards ``carry_waypoint`` (in
  front of the place table, facing it); the base is pulled to it by the MPC's joint-target term on the base joints,
  and the TCP goal is ``CARRY_TCP`` relative to it (0.6 m ahead of the base, 0.75 m high, tool down, the wrist
  turned as the place pose needs it once the base is at the waypoint), so the arm keeps one pose while the base
  drives; the pose term counts along the whole plan (``CARRY_SCHEDULE``), so the tool stays level and high
* place: the goal is the place pose seen through a funnel (15 cm above it while the gripper is off to the side,
  coming down as it gets over it); as in the pick, the base holds near the end and the arm puts the cube down
  (``PLACE_SCHEDULE``)
* opening (the arm holds still), then retreat 10 cm up

Collision: from the grasp on, the cube's obstacle and the fingers' spheres stay off (the cube is in the hand, then
right under it); the held cube itself is not in cuRobo's model, the funnel keeps it above the table until it is over
the target.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from steve_il.planning import grasps
from steve_il.planning import geometry as geo
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.whole_body_mpc import WholeBodyMpc
from steve_il.planning.whole_body_pick import PickCommand, WholeBodyPickController
from steve_il.planning.world import Prim
from steve_il.planning.whole_body_mpc import COMFORT_REACH
from steve_il.robots import steve_names as n

RELEASE_CLEARANCE = 0.003  # [m] the cube is let go of this far above the table, not pressed into it
CARRY_HEIGHT = 0.75  # [m] TCP height while carrying (the cube's bottom ~27 cm above the tables)
CARRY_TCP = np.array([COMFORT_REACH, 0.0, CARRY_HEIGHT, *n.READY_TCP_QUAT])  # base frame (base_link is at z = 0)
# placing: the pose term counts more along the plan than in the pick's approach (0.02), so the plan gets there early
# instead of at the end of every horizon; the base is already in front of the table, its path needs no shaping
PLACE_SCHEDULE = wbc.WeightSchedule(non_terminal_far=0.1)
# carrying: the goal is the carrot, which moves with the base; with the pick's "far" weights (pose term at the end of
# the plan only, weak orientation) the plan let the tool tip 35 deg and ride 20 cm low, and the cube clipped the edge
# of the place table. Track the pose along the whole plan, orientation as near the grasp
CARRY_SCHEDULE = wbc.WeightSchedule(orientation_far=2000.0, non_terminal_far=0.3)
# joint-target weight pulling the base to the carrot (base_hold near the grasp: 1000). Pulling it to the waypoint
# itself instead, metres away, overrides cuRobo's (soft) velocity limits: 2.4 m/s, 3.3 rad/s, the cube flies off.
CARRY_BASE_WEIGHT = 50.0


class WholeBodyPickPlaceController(WholeBodyPickController):
    def __init__(self, mpc: WholeBodyMpc, schedule: wbc.WeightSchedule | None = None, close_time: float = 0.6):
        super().__init__(mpc, schedule, close_time)
        self.place_task: wbc.PlaceTask | None = None

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, place_xy_yaw, carry_waypoint,
              close_time: float | None = None, place_support_z: float | None = None) -> np.ndarray:
        """New episode: pick ``cube`` (as ``WholeBodyPickController.reset``), carry it to the base pose
        ``carry_waypoint`` (x, y, yaw), then put it down at ``place_xy_yaw`` (x, y, heading of the cube) on a support at
        ``place_support_z`` (default: ``support_z``). Returns the grasp pose [7]."""
        grasp = super().reset(prims, cube, base_xy_yaw, arm_q, support_z, close_time)
        self.carry = wbc.Carry(tuple(float(v) for v in carry_waypoint), CARRY_TCP)
        z = (support_z if place_support_z is None else place_support_z) + cube.height / 2 + RELEASE_CLEARANCE
        self.place_xyz = np.array([place_xy_yaw[0], place_xy_yaw[1], z], dtype=float)
        self.place_yaw = float(place_xy_yaw[2])
        self.place_task = None
        self.held = None
        return grasp

    def _place_candidates(self, tcp, cube_pose) -> np.ndarray:
        """The four TCP place poses [4, 7] for the cube where it sits in the hand now."""
        self.held = wbc.held_offset(tcp, np.asarray(cube_pose, dtype=float))
        return wbc.place_tcp_poses(self.place_xyz, self.place_yaw, *self.held)

    @property
    def place_pose(self) -> np.ndarray | None:
        """The latched TCP place pose [7] (None until the cube is lifted)."""
        return None if self.place_task is None else self.place_task.place

    def act(self, base_xy_yaw, arm_q, cube_pose=None) -> PickCommand:
        """One control step. ``cube_pose`` [7] (world frame, measured) is needed from the end of the lift on."""
        q, tcp, speed = self._measure(base_xy_yaw, arm_q)
        if self.place_task is None:
            task = self.task
            goal = task.step(tcp, speed, self.dt)
            if task.phase != wbc.DONE:
                self._set_contact(task.contact_collision)
                d = task.funnel.offset(tcp, self.grasp) if task.phase == wbc.APPROACH else 0.0
                return self._track(q, tcp, speed, goal, d, task.phase)
            if cube_pose is None:
                raise ValueError("act() needs the measured cube pose once the cube is lifted")
            cands = self._place_candidates(tcp, cube_pose)
            self._place_index = wbc.choose_grasp(cands, self.carry.waypoint)
            place = cands[self._place_index]
            # carry with the wrist already turned the way the place pose needs it at the waypoint
            turn = geo.wrap_angle(grasps.closing_yaw_of(place[3:]) - self.carry.waypoint[2])
            tcp_offset = np.array([*CARRY_TCP[:3], *grasps.topdown_quat(turn)])
            self.place_task = wbc.PlaceTask(place, dataclasses.replace(self.carry, tcp_offset=tcp_offset))
            self.stall = wbc.StallDetector()
        self._set_contact(False)
        task = self.place_task
        if task.phase == wbc.CARRY and task.carry.arrived(base_xy_yaw):  # measure the cube in the hand again
            if cube_pose is None:
                raise ValueError("act() needs the measured cube pose once the cube is lifted")
            task.place = self._place_candidates(tcp, cube_pose)[self._place_index]
        goal = task.step(base_xy_yaw, tcp, speed, self.dt)
        d = task.funnel.offset(tcp, task.place) if task.phase in (wbc.CARRY, wbc.PLACE) else 0.0
        if task.phase == wbc.CARRY:  # base and TCP both go for the carrot: the base drives, the arm keeps its pose
            return self._track(q, tcp, speed, goal, d, task.phase, task.carry.carrot(base_xy_yaw), CARRY_BASE_WEIGHT,
                               CARRY_SCHEDULE)
        return self._track(q, tcp, speed, goal, d, task.phase, schedule=PLACE_SCHEDULE)
