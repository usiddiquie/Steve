"""Many expert pick-place episodes at once: one Isaac Lab env with N sub-envs, one cuRobo controller per sub-env
(``planning.client.ExpertPool``). Requires a running Isaac Sim app.

    runner = ParallelExpertRunner(env, pool, seeds=iter(range(100)))
    while runner.active:
        for result in runner.step():          # one control step of every sub-env
            ...                               # the episodes that ended in this step (dicts, see ``_finish``)

Every sub-env runs its own episode (``collect.episode``): reset to the scenario of the next seed, settle, the
expert, settle, check where the cube is; then the next seed. Sub-envs are reset on their own (Isaac Lab's
``_reset_idx``, the path of its auto-reset, then the scenario's joint and cube state is written), so episodes of
different lengths do not wait for each other. When the seeds run out, the sub-envs that finish stay idle.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import torch

from steve_il.collect import episode as epi
from steve_il.envs import pick_place_scene as pps
from steve_il.envs.steve_env_cfg import ACTION_DIM, ARM, BASE, GRIPPER
from steve_il.planning import whole_body_control as wbc
from steve_il.robots import base_limits as lim
from steve_il.robots import steve_names as n
from steve_il.robots.gripper import GRIP_OPEN

BASE_SCALE = np.array(lim.SIM_MAX_SPEED)  # normalised base action 1.0 = this twist (steve_env_cfg.ActionsCfg)
SETTLE, EXPERT, FINAL = "settle", "expert", "final"


@dataclass
class Slot:
    """The episode a sub-env is running."""

    seed: int
    scenario: pps.PickPlaceScenario
    stage: str = SETTLE
    steps_left: int = 0  # of the settle / final stage
    t: float = 0.0  # [s] expert time
    schedule: epi.GripperSchedule | None = None
    twist: np.ndarray = field(default_factory=lambda: np.zeros(3))
    arm_target: np.ndarray | None = None
    grip: float = GRIP_OPEN
    phase: str = wbc.APPROACH
    phase_start: dict = field(default_factory=dict)
    stall_resets: int = 0
    lifted: float | None = None  # [m] the cube's height above its resting height when the carry starts
    wall_start: float = field(default_factory=time.perf_counter)


class ParallelExpertRunner:
    def __init__(self, env, pool, seeds: Iterator[int], max_time: float = epi.MAX_TIME):
        self.env, self.pool, self.seeds, self.max_time = env, pool, seeds, max_time
        self.n = env.num_envs
        self.dt = env.step_dt
        self.device = env.device
        self.robot = env.scene["robot"]
        self.cube = env.scene["cube"]
        self._q_ids = self.robot.find_joints(list(n.BASE_PLANAR_JOINTS) + list(n.ARM_JOINTS), preserve_order=True)[0]
        self.slots: list[Slot | None] = [None] * self.n
        self.timing = dict(env_step=0.0, expert_act=0.0, expert_reset=0.0, env_reset=0.0, steps=0)
        self.obs, _ = env.reset()
        self._start(list(range(self.n)))

    @property
    def active(self) -> bool:
        return any(s is not None for s in self.slots)

    # -- state ---------------------------------------------------------------------------------
    def _measured(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Base pose [n, 3] (yaw wrapped to the planner's +-pi), arm joints [n, 6], cube pose [n, 7]; env frames."""
        base = self.obs["policy"]["base_pose"].cpu().numpy().astype(float)
        base[:, 2] = (base[:, 2] + np.pi) % (2 * np.pi) - np.pi
        arm = self.obs["policy"]["arm_joint_pos"].cpu().numpy().astype(float)
        cube = self.obs["privileged"]["cube_pose"].cpu().numpy().astype(float)
        return base, arm, cube

    def _start(self, ids: list[int]) -> None:
        """Next seed's scenario in the given sub-envs (those that get no seed go idle)."""
        started = []
        for i in ids:
            seed = next(self.seeds, None)
            if seed is None:
                self.slots[i] = None
                continue
            sc = pps.sample_scenario(np.random.default_rng(seed))
            self.slots[i] = Slot(seed, sc, steps_left=round(epi.SETTLE_TIME / self.dt), arm_target=np.array(sc.arm_start))
            started.append(i)
        if not started:
            return
        t0 = time.perf_counter()
        env_ids = torch.tensor(started, dtype=torch.long, device=self.device)
        self.env._reset_idx(env_ids)
        q = torch.tensor([[*self.slots[i].scenario.base_start, *self.slots[i].scenario.arm_start] for i in started],
                         dtype=torch.float32, device=self.device)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self._q_ids, env_ids=env_ids)
        pose = torch.tensor(np.array([self.slots[i].scenario.cube_prim().pose for i in started]), dtype=torch.float32,
                            device=self.device)
        pose[:, :3] += self.env.scene.env_origins[env_ids]
        self.cube.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.cube.write_root_velocity_to_sim(torch.zeros(len(started), 6, device=self.device), env_ids=env_ids)
        self.timing["env_reset"] += time.perf_counter() - t0

    # -- one control step ----------------------------------------------------------------------
    def step(self) -> list[dict]:
        base, arm, cube = self._measured()
        starting = [i for i, s in enumerate(self.slots) if s is not None and s.stage == SETTLE and s.steps_left <= 0]
        if starting:
            requests = {}
            for i in starting:
                s = self.slots[i]
                prim = epi.cube_prim(cube[i])
                s.schedule = epi.GripperSchedule(prim)
                requests[i] = epi.expert_reset_args(prim, base[i], arm[i], s.schedule.close_time)
                s.stage, s.phase_start = EXPERT, {wbc.APPROACH: 0.0}
            t0 = time.perf_counter()
            self.pool.reset(requests)
            self.timing["expert_reset"] += time.perf_counter() - t0
        running = [i for i, s in enumerate(self.slots) if s is not None and s.stage == EXPERT]
        cmds = {}
        if running:
            t0 = time.perf_counter()
            cmds = self.pool.act({i: (base[i], arm[i], cube[i]) for i in running})
            self.timing["expert_act"] += time.perf_counter() - t0
        for i, cmd in cmds.items():
            s = self.slots[i]
            if cmd.phase != s.phase:
                s.phase_start[cmd.phase] = s.t
                if cmd.phase == wbc.CARRY:
                    s.lifted = float(cube[i, 2] - s.scenario.cube_prim().pose[2])
            s.phase = cmd.phase
            s.stall_resets += bool(cmd.stall_reset)
            if cmd.phase == wbc.DONE or s.t >= self.max_time:  # hold the last command while the cube settles
                s.stage, s.steps_left, s.twist = FINAL, round(epi.FINAL_SETTLE_TIME / self.dt), np.zeros(3)
            else:
                s.twist, s.arm_target = np.asarray(cmd.base_twist, dtype=float), np.asarray(cmd.arm_target, dtype=float)
                s.grip = s.schedule.command(cmd.phase, self.dt)

        actions = torch.zeros(self.n, ACTION_DIM, device=self.device)
        twist = np.zeros((self.n, 3))
        arm_target = arm.copy()  # idle sub-envs hold where they are
        grip = np.full(self.n, GRIP_OPEN)
        for i, s in enumerate(self.slots):
            if s is not None:
                twist[i], arm_target[i], grip[i] = s.twist, s.arm_target, s.grip
        actions[:, BASE] = torch.as_tensor(np.clip(twist / BASE_SCALE, -1, 1), dtype=torch.float32, device=self.device)
        actions[:, ARM] = torch.as_tensor(arm_target, dtype=torch.float32, device=self.device)
        actions[:, GRIPPER] = torch.as_tensor(grip, dtype=torch.float32, device=self.device)
        t0 = time.perf_counter()
        self.obs, *_ = self.env.step(actions)
        self.timing["env_step"] += time.perf_counter() - t0
        self.timing["steps"] += 1

        finished = []
        for i, s in enumerate(self.slots):
            if s is None:
                continue
            if s.stage == EXPERT:
                s.t += self.dt
            else:
                s.steps_left -= 1
                if s.stage == FINAL and s.steps_left <= 0:
                    finished.append(i)
        results = [self._finish(i) for i in finished]
        if finished:
            self._start(finished)
        return results

    def _finish(self, i: int) -> dict:
        s = self.slots[i]
        cube = self.obs["privileged"]["cube_pose"][i].cpu().numpy().astype(float)
        return dict(env=i, seed=s.seed, phase=s.phase, time=s.t, phase_start=s.phase_start, stall_resets=s.stall_resets,
                    lifted=s.lifted, wall=time.perf_counter() - s.wall_start, **epi.outcome(cube, s.phase))
