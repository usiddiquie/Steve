"""Whole-body pick scene: a table with one cube, and a base that starts some distance away from it.

Plain python / numpy (no Isaac imports), so the sizes are shared by the Isaac Lab scene config, the scenario
sampler and the planner's collision world. Frame: the environment frame (the world); the table is in front of the
origin (top at z = 0.45, its near edge at x = 0.50), no other obstacles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from steve_il.planning import geometry as geo
from steve_il.planning.world import Prim

TABLE_TOP_Z = 0.45
TABLE = Prim("table", "box", (0.80, 1.50, TABLE_TOP_Z), np.array([0.90, 0.0, TABLE_TOP_Z / 2, 1, 0, 0, 0]))


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    kind: str  # "box" | "cylinder"
    size: tuple[float, ...]
    color: tuple[float, float, float]
    mass: float = 0.0  # kg; 0 for non-graspable (kinematic) obstacles

    def prim(self, x: float, y: float, yaw: float = 0.0) -> Prim:
        """Prim resting on the table top at (x, y) with heading ``yaw``."""
        p = Prim(self.name, self.kind, self.size)
        p.pose = np.array([x, y, TABLE_TOP_Z + p.height / 2, *geo.quat_from_yaw(yaw)])
        return p


CUBE = ObjectSpec("cube_red", "box", (0.05, 0.05, 0.05), (0.85, 0.15, 0.15), mass=0.10)  # 5 cm, graspable
# where the cube can be on the table top (x of the near table edge is 0.50)
CUBE_X = (0.65, 0.90)
CUBE_Y = (-0.40, 0.40)
# where the base (base_link origin) starts: its front edge is 0.5 - 1.2 m from the table, facing roughly towards it
START_X = (-1.4, -0.7)
START_Y = (-0.6, 0.6)
START_YAW = (-0.5, 0.5)  # [rad], 0 = facing the table


@dataclass(frozen=True)
class WholeBodyScenario:
    cube_xy_yaw: tuple[float, float, float]
    base_start: tuple[float, float, float]  # x, y, yaw of base_link in the world

    @property
    def cube_name(self) -> str:
        return CUBE.name

    def cube_prim(self) -> Prim:
        return CUBE.prim(*self.cube_xy_yaw)

    def prims(self) -> list[Prim]:
        """Everything the planner has to avoid: the table and the cube."""
        return [TABLE, self.cube_prim()]


def sample_scenario(rng: np.random.Generator) -> WholeBodyScenario:
    cube = (float(rng.uniform(*CUBE_X)), float(rng.uniform(*CUBE_Y)), float(rng.uniform(-np.pi, np.pi)))
    start = (float(rng.uniform(*START_X)), float(rng.uniform(*START_Y)), float(rng.uniform(*START_YAW)))
    return WholeBodyScenario(cube, start)
