"""The cabinet tasks on the robot's left side (since 2026-12-27): ``open_door`` (push the right sliding door open by its
handle) and ``shelf_pick`` (take the Corny box from the shelf, door open). Plain python / numpy.

World frame of a sub-env = the cabinet's (``envs.cabinet``): on the floor below the middle of its front, x to the right
and y into the cabinet as the robot sees it, z up. The robot stands with its left side (+y of base_link) to the cabinet,
so at yaw 0 base_link's axes are the world's. The base does not move in these two tasks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.envs import cabinet as cab
from steve_il.planning.world import Prim

SIDE_REACH = 0.29  # [m] base_link to the footprint's left edge (the scanners)
ARM_X = 0.205  # [m] the arm's base in base_link's x
GAP = (0.45, 0.55)  # [m] the footprint's left edge to the right door's face
BASE_YAW = float(np.radians(3.0))  # [rad] +-

# the hand over the base, the fingers down, on the left (the arm rests like this on the robot; ARM_JOINTS order)
ARM_REST = (-3.1402, -1.5698, -1.5703, -4.7300, -1.5667, -3.0655)
ARM_START_NOISE = 0.03  # [rad] +-

# --- the Corny box, measured by the user on 2026-12-27; stiffened with foam, a weight at the bottom ------------------
BOX_SIZE = (0.035, 0.144, 0.144)  # [m] x (its thin side faces the robot), y, z
BOX_SIZE_NOISE = 0.002
BOX_MASS = (0.10, 0.30)  # [kg]
BOX_COLOR = (0.75, 0.55, 0.03)
BOX_BEHIND_EDGE = (0.01, 0.06)  # [m] its front face behind the shelf's front edge
BOX_YAW = float(np.radians(10.0))  # [rad] +-
OPENING_LEFT, OPENING_RIGHT = cab.INNER - cab.TRAVEL, cab.INNER  # [m] x of the opening with the door fully open
BOX_SIDE_CLEARANCE = 0.13  # [m] the box's centre to the open door's edge and to the side panel: room for the hand

DOOR_OPEN = (-cab.TRAVEL, -cab.TRAVEL + 0.03)  # [m] the door's joint in shelf_pick
DOOR_CLOSED = (-0.01, 0.0)  # ... at the start of open_door
DOOR_SUCCESS = -0.45  # [m] open_door has succeeded from here on
LIFT_SUCCESS, OUT_SUCCESS = 0.03, -0.06  # [m] shelf_pick: the box this far up, its centre's y before the cabinet
TILT_SUCCESS = float(np.radians(20.0))


@dataclass(frozen=True)
class CabinetScenario:
    base_start: tuple[float, float, float]  # x, y, yaw in the world
    arm_start: tuple[float, ...]
    door: float  # [m] the right door's joint
    box_xy_yaw: tuple[float, float, float]  # the box's centre and heading
    start_closed: bool = False  # the gripper is closed from the start (beside the handle: opening, it would grab the bar)
    disturb_seed: int = 0  # of the arm's disturbance in a demonstration (cabinet_expert.Disturbance; 0: none)

    def box_pose(self) -> np.ndarray:
        x, y, yaw = self.box_xy_yaw
        return np.array([x, y, cab.SHELF_TOP + BOX_SIZE[2] / 2 + 0.001, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    def cube_prim(self) -> Prim:
        """The box, under the name the pipeline uses for the thing to pick."""
        return Prim("corny_box", "box", BOX_SIZE, self.box_pose())


def reference(task: str, base_start, box_xy) -> np.ndarray:
    """What the policy is told at the start (``policy.data.REFERENCE``), from the true poses: x and y in base_link of the
    point of the closed door's face behind the handle (``open_door``) or of the box's centre (``shelf_pick``), and the
    heading of the cabinet's front in base_link. On the robot ``perception.tower_view.CabinetView.where`` measures them."""
    x, y = (cab.handle_x(True), 0.0) if task == "open_door" else box_xy[:2]
    bx, by, yaw = base_start
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * (x - bx) + s * (y - by), -s * (x - bx) + c * (y - by), -yaw])


def base_y(gap: float, yaw: float = 0.0, half_length: float = 0.35) -> float:
    """base_link's y when the closest point of the footprint is ``gap`` in front of the right door."""
    return -gap - SIDE_REACH * float(np.cos(yaw)) - half_length * abs(float(np.sin(yaw)))


def _box(rng: np.random.Generator) -> tuple[float, float, float]:
    x = rng.uniform(OPENING_LEFT + BOX_SIDE_CLEARANCE, OPENING_RIGHT - BOX_SIDE_CLEARANCE)
    y = cab.SHELF_FRONT + rng.uniform(*BOX_BEHIND_EDGE) + BOX_SIZE[1] / 2
    return float(x), float(y), float(rng.uniform(-BOX_YAW, BOX_YAW))


def _start(rng: np.random.Generator, arm_x: tuple[float, float]) -> tuple[tuple, tuple]:
    """The base with the arm's middle at a random x (world), and the arm's joints."""
    yaw = float(rng.uniform(-BASE_YAW, BASE_YAW))
    base = (float(rng.uniform(*arm_x)) - ARM_X, base_y(float(rng.uniform(*GAP)), yaw), yaw)
    arm = np.asarray(ARM_REST) + rng.uniform(-ARM_START_NOISE, ARM_START_NOISE, 6)
    return base, tuple(float(q) for q in arm)


HANDLE_MID_X = cab.handle_x(True) - cab.TRAVEL / 2  # the middle of the handle's way


def sample_open_door(rng: np.random.Generator) -> CabinetScenario:
    base, arm = _start(rng, (HANDLE_MID_X - 0.08, HANDLE_MID_X + 0.08))
    return CabinetScenario(base, arm, float(rng.uniform(*DOOR_CLOSED)), _box(rng))


def sample_shelf_pick(rng: np.random.Generator) -> CabinetScenario:
    box = _box(rng)
    base, arm = _start(rng, (box[0] - 0.10, box[0] + 0.10))
    return CabinetScenario(base, arm, float(rng.uniform(*DOOR_OPEN)), box)
