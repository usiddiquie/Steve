"""Many expert pick-place episodes at once: one Isaac Lab env with N sub-envs, one cuRobo controller per sub-env
(``planning.client.ExpertPool``). Requires a running Isaac Sim app.

    runner = ParallelExpertRunner(env, pool, next_seed=itertools.count(0).__next__, record=True)
    # task=tasks.get("pick_lift") for the pick-and-lift task (its env and its ExpertPool client)
    while runner.active:
        for result in runner.step():          # one control step of every sub-env
            ...                               # the episodes that ended in this step (dicts, see ``_finish``)

Every sub-env runs its own episode (``collect.episode``): reset to the scenario of the next seed (``task.sample``;
``task.place_scene`` for the scene state besides the robot and the cube), settle, the expert, settle, check where
the cube is (``task.outcome``); then the next seed. Sub-envs are reset on their own (Isaac Lab's
``_reset_idx``, the path of its auto-reset, then the scenario's joint and cube state is written), so episodes of
different lengths do not wait for each other. ``next_seed()`` returning None leaves a sub-env idle; idle sub-envs
ask again every step.

If a sub-env's planner server fails (``ExpertPool.failed``), its episode is aborted (result ``status`` "aborted",
no frames) and the sub-env starts the next seed.

``record``: every step the expert acts in, the sub-env's state goes into the episode's ``frames`` (``FRAME_KEYS``,
stacked per key in the result): the state needed to replay it (all robot joints, cube pose), every observation term,
the action sent to the env and the expert's command. Frame k holds the state the command of step k was computed
from; the action is applied after it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from steve_il.collect import episode as epi
from steve_il.collect import tasks
from steve_il.envs.steve_env_cfg import ACTION_DIM, ARM, BASE, GRIPPER
from steve_il.planning import whole_body_control as wbc
from steve_il.robots import base_limits as lim
from steve_il.robots import steve_names as n
from steve_il.robots.gripper import CLOSED_JOINTS, GRIP_OPEN, GRIP_TARGET

BASE_SCALE = np.array(lim.SIM_MAX_SPEED)  # normalised base action 1.0 = this twist (steve_env_cfg.ActionsCfg)
SETTLE, EXPERT, FINAL = "settle", "expert", "final"
# expert phases in order; frames store the index
PHASES = (wbc.APPROACH, wbc.CLOSING, wbc.LIFT, wbc.CARRY, wbc.PLACE, wbc.OPENING, wbc.RETREAT, wbc.DONE, wbc.DRIVE)


@dataclass
class Slot:
    """The episode a sub-env is running."""

    seed: int
    scenario: object  # the task's scenario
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
    lifted: float | None = None  # [m] the cube's height above its resting height when the carry / place starts
    frames: list[dict] = field(default_factory=list)
    wall_start: float = field(default_factory=time.perf_counter)


class ParallelExpertRunner:
    def __init__(self, env, pool, next_seed: Callable[[], int | None], max_time: float | None = None,
                 record: bool = False, task: tasks.Task | None = None):
        self.env, self.pool, self.next_seed, self.record = env, pool, next_seed, record
        self.task = task or tasks.get("pick_place")
        self.max_time = max_time or self.task.max_time
        self.n = env.num_envs
        self.dt = env.step_dt
        self.device = env.device
        self.robot = env.scene["robot"]
        self.cube = env.scene["cube"]
        self.joint_names = list(self.robot.joint_names)
        self._q_ids = self.robot.find_joints(list(n.BASE_PLANAR_JOINTS) + list(n.ARM_JOINTS), preserve_order=True)[0]
        self.slots: list[Slot | None] = [None] * self.n
        self.timing = dict(env_step=0.0, expert_act=0.0, expert_reset=0.0, env_reset=0.0, record=0.0, steps=0)
        self.obs, _ = env.reset()
        self._start(list(range(self.n)))

    @property
    def active(self) -> bool:
        return any(s is not None for s in self.slots)

    # -- state ---------------------------------------------------------------------------------
    def _measured(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Base pose [n, 3] (yaw wrapped to the planner's +-pi), arm joints [n, 6], cube pose [n, 7], target pose
        [n, 7] (None without a target); env frames."""
        base = self.obs["privileged"]["base_pose"].cpu().numpy().astype(float)
        base[:, 2] = (base[:, 2] + np.pi) % (2 * np.pi) - np.pi
        arm = self.obs["policy"]["arm_joint_pos"].cpu().numpy().astype(float)
        cube = self.obs["privileged"]["cube_pose"].cpu().numpy().astype(float)
        target = (self.obs["privileged"]["target_pose"].cpu().numpy().astype(float) if self.task.has_target else None)
        return base, arm, cube, target

    def _snapshot(self) -> dict[str, np.ndarray]:
        """Everything recorded per frame, for all sub-envs [n, ...] (float32)."""
        snap = {"state/joint_pos": self.robot.data.joint_pos, "state/joint_vel": self.robot.data.joint_vel,
                "state/cube_pose": self.obs["privileged"]["cube_pose"]}
        if self.task.has_target:
            snap["state/target_pose"] = self.obs["privileged"]["target_pose"]
        for group, terms in self.obs.items():
            for name, value in terms.items():
                snap[f"obs/{group}/{name}"] = value
        return {k: v.cpu().numpy().astype(np.float32) for k, v in snap.items()}

    def _start(self, ids: list[int]) -> None:
        """Next seed's scenario in the given sub-envs (those that get no seed go idle)."""
        started = []
        for i in ids:
            self.slots[i] = None
            seed = self.next_seed()
            if seed is None:
                continue
            sc = self.task.sample(np.random.default_rng(seed))
            self.slots[i] = Slot(seed, sc, steps_left=round(epi.SETTLE_TIME / self.dt), arm_target=np.array(sc.arm_start))
            started.append(i)
        if not started:
            return
        t0 = time.perf_counter()
        env_ids = torch.tensor(started, dtype=torch.long, device=self.device)
        self.env._reset_idx(env_ids)
        if self.task.place_scene is not None:
            self.task.place_scene(self.env, env_ids, [self.slots[i].scenario for i in started])
        q = torch.tensor([[*self.slots[i].scenario.base_start, *self.slots[i].scenario.arm_start] for i in started],
                         dtype=torch.float32, device=self.device)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self._q_ids, env_ids=env_ids)
        closed = [i for i in started if getattr(self.slots[i].scenario, "start_closed", False)]
        if closed:
            for i in closed:
                self.slots[i].grip = GRIP_TARGET
            g = torch.tensor([list(CLOSED_JOINTS.values())] * len(closed), dtype=torch.float32, device=self.device)
            ids = self.robot.find_joints(list(CLOSED_JOINTS), preserve_order=True)[0]
            self.robot.write_joint_state_to_sim(g, torch.zeros_like(g), joint_ids=ids,
                                                env_ids=torch.tensor(closed, dtype=torch.long, device=self.device))
        pose = torch.tensor(np.array([self.slots[i].scenario.cube_prim().pose for i in started]), dtype=torch.float32,
                            device=self.device)
        pose[:, :3] += self.env.scene.env_origins[env_ids]
        self.cube.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.cube.write_root_velocity_to_sim(torch.zeros(len(started), 6, device=self.device), env_ids=env_ids)
        self.timing["env_reset"] += time.perf_counter() - t0

    # -- one control step ----------------------------------------------------------------------
    def step(self) -> list[dict]:
        base, arm, cube, target = self._measured()
        aborted: list[int] = []
        starting = [i for i, s in enumerate(self.slots) if s is not None and s.stage == SETTLE and s.steps_left <= 0]
        if starting:
            requests = {}
            for i in starting:
                s = self.slots[i]
                prim = self.task.cube_prim(cube[i])
                s.schedule = self.task.schedule(prim)
                if hasattr(s.schedule, "start"):
                    s.schedule.start(s.scenario)
                requests[i] = self.task.expert_reset_args(s.scenario, prim, base[i], arm[i], s.schedule.close_time)
                s.stage, s.phase = EXPERT, wbc.DRIVE if self.task.drives else wbc.APPROACH
                s.phase_start = {s.phase: 0.0}
            t0 = time.perf_counter()
            self.pool.reset(requests)
            aborted += self.pool.failed
            self.timing["expert_reset"] += time.perf_counter() - t0
        running = [i for i, s in enumerate(self.slots) if s is not None and s.stage == EXPERT and i not in aborted]
        cmds = {}
        if running:
            t0 = time.perf_counter()
            cmds = self.pool.act({i: (base[i], arm[i], cube[i]) + ((target[i],) if target is not None else ())
                                  for i in running})
            self.timing["expert_act"] += time.perf_counter() - t0
            aborted += [i for i in self.pool.failed if i in running]
        aborted = sorted(i for i in set(aborted) if self.slots[i] is not None and self.slots[i].stage == EXPERT)
        for i in aborted:  # hold still until the reset after this step
            self.slots[i].twist = np.zeros(3)
        acting = []
        for i, cmd in cmds.items():
            s = self.slots[i]
            if cmd.phase != s.phase:
                s.phase_start[cmd.phase] = s.t
                if cmd.phase in (wbc.CARRY, wbc.PLACE) and s.lifted is None:
                    s.lifted = float(cube[i, 2] - s.scenario.cube_prim().pose[2])
            s.phase = cmd.phase
            s.stall_resets += bool(cmd.stall_reset)
            if cmd.phase == wbc.DONE or s.t >= self.max_time:  # hold the last command while the cube settles
                s.stage, s.steps_left, s.twist = FINAL, round(epi.FINAL_SETTLE_TIME / self.dt), np.zeros(3)
            else:
                s.twist = np.zeros(3) if self.task.fixed_base else np.asarray(cmd.base_twist, dtype=float)
                if self.task.max_base_speed is not None:  # scaled down as a whole: the direction is kept
                    over = np.abs(s.twist) / np.asarray(self.task.max_base_speed)
                    s.twist = s.twist / max(1.0, float(over.max()))
                s.arm_target = np.asarray(cmd.arm_target, dtype=float)
                if getattr(cmd, "arm_offset", None) is not None:
                    s.arm_target = s.arm_target + cmd.arm_offset
                s.grip = s.schedule.command(cmd.phase, self.dt)
                acting.append(i)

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
        if self.record and acting:
            t0 = time.perf_counter()
            snap = self._snapshot()
            snap["action"] = actions.cpu().numpy().astype(np.float32)
            for i in acting:
                s, cmd = self.slots[i], cmds[i]
                frame = {k: v[i] for k, v in snap.items()}
                frame.update({
                    "t": np.float32(s.t),
                    "expert/phase": np.int8(PHASES.index(cmd.phase)),
                    "expert/base_twist": np.asarray(cmd.base_twist, dtype=np.float32),
                    "expert/arm_target": np.asarray(cmd.arm_target, dtype=np.float32),
                    "expert/grip": np.float32(s.grip),
                    "expert/tcp": np.asarray(cmd.tcp, dtype=np.float32),
                    "expert/goal": np.asarray(cmd.goal, dtype=np.float32),
                })
                s.frames.append(frame)
            self.timing["record"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        self.obs, *_ = self.env.step(actions)
        self.timing["env_step"] += time.perf_counter() - t0
        self.timing["steps"] += 1

        results = [dict(env=i, seed=self.slots[i].seed, status="aborted", success=False, phase=self.slots[i].phase,
                        time=self.slots[i].t) for i in aborted]
        finished = []
        for i, s in enumerate(self.slots):
            if s is None or i in aborted:
                continue
            if s.stage == EXPERT:
                s.t += self.dt
            else:
                s.steps_left -= 1
                if s.stage == FINAL and s.steps_left <= 0:
                    finished.append(i)
        results += [self._finish(i) for i in finished]
        idle = [i for i, s in enumerate(self.slots) if s is None]
        if finished or aborted or idle:
            self._start(sorted(set(finished) | set(aborted) | set(idle)))
        return results

    def _finish(self, i: int) -> dict:
        s = self.slots[i]
        cube = self.obs["privileged"]["cube_pose"][i].cpu().numpy().astype(float)
        r = dict(env=i, seed=s.seed, phase=s.phase, time=s.t, phase_start=s.phase_start, stall_resets=s.stall_resets,
                 lifted=s.lifted, wall=time.perf_counter() - s.wall_start, scenario=s.scenario,
                 final={"state/joint_pos": self.robot.data.joint_pos[i].cpu().numpy().astype(np.float32),
                        "state/cube_pose": cube.astype(np.float32)})
        if self.task.has_target:
            target = self.obs["privileged"]["target_pose"][i].cpu().numpy().astype(float)
            r["final"]["state/target_pose"] = target.astype(np.float32)
            r.update(self.task.outcome(s.scenario, cube, s.phase, target))
        elif self.task.outcome_obs:
            extra = self.obs["privileged"][self.task.outcome_obs][i].cpu().numpy().astype(np.float32)
            r["final"][f"state/{self.task.outcome_obs}"] = extra
            r.update(self.task.outcome(s.scenario, cube, s.phase, extra))
        else:
            r.update(self.task.outcome(s.scenario, cube, s.phase))
        r["status"] = "success" if r["success"] else "fail"
        if self.record:
            r["frames"] = {k: np.stack([f[k] for f in s.frames]) for k in s.frames[0]} if s.frames else {}
        return r
