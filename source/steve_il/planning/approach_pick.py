"""The approach-and-pick expert: drive up to the table, stop short of it, then the pick-and-lift expert. Runs where
cuRobo runs (``planning.server`` kind ``approach_pick``, client ``planning.client.ApproachPickClient``).

    ctrl = ApproachPickController(WholeBodyMpc(base_velocity_scale=...))
    ctrl.reset(prims, cube, base_xy_yaw, arm_q, support_z, stop)   # world frame; stop = (x, y, yaw) of the base
    while True:
        cmd = ctrl.act(base_xy_yaw_measured, arm_q_measured)
        # cmd.phase: drive -> approach / closing / lift (the pick) -> done

* drive: a carrot base pose runs ahead of the measured base towards ``stop`` (``Carry``: at most ``DRIVE_STEP`` ahead,
  ``DRIVE_TURN`` turned) and the MPC's joint-target term on the base joints pulls the base to it; the TCP goal is
  ``approach_pick_scene.look_goal`` (base frame) relative to the carrot, so the arm keeps its pose while the base drives
  and goes over to the pick-and-lift start pose over the last ``BLEND_DIST``, the camera kept on the cube. The drive
  ends when the base is within ``ARRIVE`` / ``ARRIVE_YAW`` of the stop pose; from then on the command's base twist is
  zero (the base stands still).
* the pick: ``WholeBodyPickController`` as in the pick-and-lift task (the base held still, ``FIXED_BASE_SCHEDULE``),
  its grasp latched when the drive ends (the top-down grasp with the least wrist turn from where the TCP is then).
"""

from __future__ import annotations

import numpy as np

from steve_il.envs import approach_pick_scene as aps
from steve_il.planning import geometry as geo
from steve_il.planning import grasps
from steve_il.planning import whole_body_control as wbc
from steve_il.planning.whole_body_mpc import WholeBodyMpc
from steve_il.planning.whole_body_pick import PickCommand, WholeBodyPickController
from steve_il.planning.world import Prim

DRIVE_STEP = 0.25  # [m] the carrot at most this far ahead of the base ...
DRIVE_TURN = 0.35  # [rad] ... and this far turned
ARRIVE = 0.015  # [m] the drive ends this close to the stop pose ...
ARRIVE_YAW = np.radians(1.5)  # [rad] ... and turned this close to its heading
ARRIVE_SPEED = 0.03  # [m/s] ... and the base this slow (planned)
# driving: the pose term along the whole plan (the goal moves with the carrot, as in the pick-and-place carry)
DRIVE_SCHEDULE = wbc.WeightSchedule(orientation_far=2000.0, non_terminal_far=0.3, comfort_far=0.0)
DRIVE_BASE_WEIGHT = 50.0  # joint-target weight pulling the base to the carrot (as the pick-and-place carry)


class ApproachPickController(WholeBodyPickController):
    def __init__(self, mpc: WholeBodyMpc, lift_height: float, close_time: float = 0.6, look_goal=aps.look_goal):
        """``look_goal``: the TCP goal in base_link while driving (``approach_pick_side_scene``'s: the right side)."""
        super().__init__(mpc, schedule=wbc.FIXED_BASE_SCHEDULE, close_time=close_time, lift_height=lift_height,
                         nearest_grasp=True)
        self.look_goal = look_goal

    def reset(self, prims: list[Prim], cube: Prim, base_xy_yaw, arm_q, support_z: float, stop,
              close_time: float | None = None) -> np.ndarray:
        """New episode: drive to ``stop`` (x, y, yaw of the base, world), then pick ``cube`` (as
        ``WholeBodyPickController.reset``). Returns the grasp pose [7] as it would be latched now (the one used is
        latched when the drive ends)."""
        self.cube_prim, self.support_z = cube, float(support_z)
        self.cube_top = np.array([*cube.pose[:2], cube.pose[2] + cube.height / 2])
        self.carry = wbc.Carry(tuple(float(v) for v in stop), np.zeros(7), step=DRIVE_STEP, turn=DRIVE_TURN,
                               arrive=ARRIVE, arrive_yaw=ARRIVE_YAW)
        self.driving = True
        self.v_drive = 0.0
        return super().reset(prims, cube, base_xy_yaw, arm_q, support_z, close_time)

    def _latch_grasp(self, base_xy_yaw, arm_q) -> None:
        """The grasp with the least wrist turn from the TCP as it is now; a fresh pick task."""
        cands = grasps.topdown_grasps(self.cube_prim, self.support_z)
        tcp = self.mpc.tcp_pose(np.array([*base_xy_yaw, *arm_q]))
        self.grasp = cands[wbc.nearest_grasp(cands, tcp[3:])]
        self.task = wbc.PickTask(self.grasp, close_time=self.task.close_time, lift_height=self.lift_height)
        self.stall = wbc.StallDetector()

    def act(self, base_xy_yaw, arm_q) -> PickCommand:
        if self.driving:
            q, tcp, speed = self._measure(base_xy_yaw, arm_q)
            base_speed = float(np.hypot(*self.v_ref[:2]))
            if self.carry.arrived(base_xy_yaw) and base_speed < ARRIVE_SPEED:
                self.driving = False
                self._latch_grasp(base_xy_yaw, arm_q)
            else:
                carrot = self.carry.carrot(base_xy_yaw)
                look = self.look_goal(base_xy_yaw, self.carry.waypoint, self.cube_top, self.support_z)
                goal = geo.base_to_world(look, carrot)
                self._set_contact(True)
                return self._track(q, tcp, speed, goal, 1.0, wbc.DRIVE, carrot, DRIVE_BASE_WEIGHT, DRIVE_SCHEDULE)
        cmd = super().act(base_xy_yaw, arm_q)
        cmd.base_twist = np.zeros(3)  # the base stands still from the stop on
        return cmd
