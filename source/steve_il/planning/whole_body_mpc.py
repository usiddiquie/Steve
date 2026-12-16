"""Receding-horizon whole-body controller: cuRobo MPC on the 9-joint model (virtual base x, y, yaw + 6 arm joints).

World frame throughout: a configuration is ``[base_x, base_y, base_yaw, arm x 6]``
(``steve_names.WHOLE_BODY_JOINTS``) and goals are TCP poses in the world. Every ``steps_per_solve`` control steps
one solve from the measured state, warm-started from the previous solution; in between the latest plan is followed:

    mpc = WholeBodyMpc()
    mpc.set_world(prims)                               # world frame
    mpc.reset(q9)                                      # robot at rest
    mpc.set_goal(tcp_pose_world)                       # may change every step
    plan = mpc.step(q9_measured, v9_ref, a9_ref)       # plan.position[0] == q9_measured
    q, v, a = plan.at(t)                               # planned state t seconds after the solve

Cost (cuRobo's terms): TCP pose error to the goal; joint limits; collision with the world and itself; smoothness
(acceleration / jerk regularisation); and cuRobo's joint-target term with per-joint weights (``set_target_weights``):
a *comfort* part pulls the six arm joints towards a ready-like pose whose TCP is ``COMFORT_REACH`` in front of the
base at the goal's height, tool pointing down; the trade-off between it and the pose term is what puts the base in
front of the cube, facing it. (``ARM_READY`` itself holds the TCP 0.8 m high; pulling towards it would fight the
pose term at grasp height, so the comfort pose follows the goal height.) A *base hold* part pulls the base joints
towards the measured base pose, i.e. makes moving the base expensive, or towards a base target
(``set_base_target``: the base drives there). The caller sets these weights and the pose
weights every step (``whole_body_control.WeightSchedule``).

Timing: cuRobo shifts its warm start by one B-spline knot per call, so one knot is one solve period:
``steps_per_solve`` control periods (``optimization_dt = knot / 4``, 4 samples per knot); the horizon is
``knots + 4`` knots. Between solves the executor follows the latest plan (``MpcPlan.at``). Knots one control period
apart (a solve every step) do not work: with the base's jerk limit the cost becomes so stiff in the B-spline
control points that the optimiser hardly moves the base and settles at rest far from the goal; 2-3 control periods
per knot do. The first knot interval of a cuRobo MPC plan is fixed by the start state (zero-jerk continuation), so
the measured state is handed over moved one knot back (``whole_body_control.back_extrapolate``) and the returned
plan starts at "now".

Not usable inside the Isaac Sim process: Kit loads its own warp, cuRobo needs a newer one. Isaac Sim scripts talk to it
through ``planning.client.WholeBodyPickClient``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from pathlib import Path

import numpy as np
import torch
import yaml

from steve_il import ASSETS_DIR, CUROBO_WHOLE_BODY_PATH
from steve_il.planning import geometry as geo
from steve_il.planning.whole_body_control import back_extrapolate
from steve_il.planning.world import Prim, prims_to_scene_dict
from steve_il.robots import steve_names as n

DEVICE = "cuda"
CONTROL_DT = 1.0 / 30.0  # env control period
INTERPOLATION_STEPS = 4  # cuRobo's MPC requires 4
COMFORT_REACH = 0.60  # [m] TCP ahead of base_link in the comfort pose (= READY_TCP_POS x)
# per arm joint weight of the comfort term (relative); wrist_3 turns the fingers to the grasp, so it is nearly free
ARM_COMFORT_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0, 0.05)
_COMFORT_HEIGHTS = np.arange(0.30, 1.101, 0.02)  # [m] TCP heights the comfort pose is tabulated for


def load_robot_config(path=CUROBO_WHOLE_BODY_PATH) -> dict:
    """A committed cuRobo robot YAML with its asset paths made absolute."""
    cfg = yaml.safe_load(Path(path).read_text())
    kin = cfg["robot_cfg"]["kinematics"]
    kin["urdf_path"] = str(ASSETS_DIR / kin["urdf_path"])
    kin["asset_root_path"] = str(ASSETS_DIR / kin["asset_root_path"])
    return cfg


@dataclass
class MpcPlan:
    """One solve: the planned 9-joint trajectory from now on, sampled every ``dt`` (= one knot / 4)."""

    position: np.ndarray  # [H, 9]
    velocity: np.ndarray
    acceleration: np.ndarray
    dt: float
    solve_time: float  # [s] wall clock of the solve (GPU synchronised)
    feasible: bool

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, velocity, acceleration ``t`` seconds from now (linear interpolation between samples)."""
        x = min(max(t / self.dt, 0.0), len(self.position) - 1.0)
        i = min(int(x), len(self.position) - 2)
        f = x - i
        return tuple((1 - f) * arr[i] + f * arr[i + 1] for arr in (self.position, self.velocity, self.acceleration))


class WholeBodyMpc:
    def __init__(
        self,
        knots: int = 16,
        steps_per_solve: int = 3,
        control_dt: float = CONTROL_DT,
        warm_iters: int = 100,
        cold_iters: int = 300,
        comfort_weight: float = 0.3,
        non_terminal_pose_weight: float = 0.02,  # cuRobo's MPC default 0.001 leaves no reason to arrive before the horizon ends
        pose_weight: tuple[float, float] = (5000.0, 200.0),
        smoothness: tuple[float, float, float] = (0.01, 10000.0, 10.0),  # velocity, acceleration, jerk (cuRobo's default)
        collision_margin: float = 0.005,
        max_cuboids: int = 8,
        robot_path=CUROBO_WHOLE_BODY_PATH,
        base_velocity_scale: tuple[float, float, float] | None = None,
    ):
        from curobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg

        self.control_dt = control_dt
        self.steps_per_solve = steps_per_solve
        self.knot_dt = steps_per_solve * control_dt
        self.collision_margin = collision_margin
        self.max_cuboids = max_cuboids
        robot = load_robot_config(robot_path)
        if base_velocity_scale is not None:  # slower base: scale the three base joints' velocity limits
            cspace = robot["robot_cfg"]["kinematics"]["cspace"]
            cspace["velocity_scale"] = [*base_velocity_scale, *cspace["velocity_scale"][3:]]
        cfg = ModelPredictiveControlCfg.create(
            robot=robot,
            # a placeholder obstacle far away: the collision checker is built with the scene, set_world replaces it
            scene_model={"cuboid": {"_none": {"dims": [0.01, 0.01, 0.01], "pose": [50.0, 50.0, -5.0, 1, 0, 0, 0]}}},
            collision_cache={"cuboid": max_cuboids},
            optimization_dt=self.knot_dt / INTERPOLATION_STEPS,
            interpolation_steps=INTERPOLATION_STEPS,
            num_control_points=knots,
            warm_start_optimization_num_iters=warm_iters,
            cold_start_optimization_num_iters=cold_iters,
            non_terminal_tool_pose_weight_factor=non_terminal_pose_weight,
            # squared L2 regularisation of [velocity, acceleration, jerk, torque, energy] along the plan
            squared_l2_regularization_weight=[*smoothness, 0.0, 0.0],
        )
        self.mpc = ModelPredictiveControl(cfg)
        assert list(self.mpc.joint_names) == list(n.WHOLE_BODY_JOINTS), self.mpc.joint_names
        self.tool_frame = self.mpc.tool_frames[0]
        self._setup_done = False
        self._prims: dict[str, Prim] = {}
        self._comfort_table = self._tabulate_comfort_poses()
        self.set_target_weights(comfort_weight)
        self._non_terminal = non_terminal_pose_weight
        self.set_pose_weight(*pose_weight)

    # -- helpers ---------------------------------------------------------------------------
    def _js(self, q, v=None, a=None):
        from curobo.types import JointState

        def t(x):
            return torch.as_tensor(np.asarray(x, dtype=np.float32), device=DEVICE).reshape(-1, len(n.WHOLE_BODY_JOINTS))

        s = JointState.from_position(t(q), joint_names=self.mpc.joint_names)
        s.velocity = torch.zeros_like(s.position) if v is None else t(v)
        s.acceleration = torch.zeros_like(s.position) if a is None else t(a)
        s.jerk = torch.zeros_like(s.position)
        return s

    def tcp_poses(self, q: np.ndarray) -> np.ndarray:
        """Forward kinematics: TCP poses [N, 7] (world frame) of configurations [N, 9]."""
        q = np.asarray(q, dtype=np.float32).reshape(-1, len(n.WHOLE_BODY_JOINTS))
        p = self.mpc.compute_kinematics(self._js(q)).tool_poses.get_link_pose(self.tool_frame)
        return torch.cat([p.position.reshape(-1, 3), p.quaternion.reshape(-1, 4)], dim=-1).cpu().numpy()

    def tcp_pose(self, q) -> np.ndarray:
        return self.tcp_poses(q)[0]

    # -- comfort term ----------------------------------------------------------------------
    def arm_ik(self, goals: np.ndarray, arm_q0=None, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
        """Arm configurations [N, 6] whose TCP reaches the poses ``goals`` [N, 7] with the base at the origin (so the
        goals are in the base frame), and the remaining error [N] (max over position [m] and 2 x the rotation's
        vector part). Damped least squares with finite-difference Jacobians from ``arm_q0`` (default ARM_READY)."""
        goals = np.atleast_2d(np.asarray(goals, dtype=float))
        h = len(goals)
        q = np.zeros((h, 9))
        q[:, 3:] = np.asarray(n.ARM_READY if arm_q0 is None else arm_q0, dtype=float)
        eps = 1e-4

        def err(poses):
            e = np.zeros((len(poses), 6))
            for k, p in enumerate(poses):
                dq = geo.quat_mul(goals[k % h, 3:], geo.quat_conj(p[3:]))
                dq = dq if dq[0] >= 0 else -dq
                e[k] = [*(goals[k % h, :3] - p[:3]), *(2 * dq[1:])]
            return e

        for _ in range(iters):
            batch = np.concatenate([q] + [q + eps * np.eye(9)[3 + j] for j in range(6)])
            poses = self.tcp_poses(batch)
            e0 = err(poses[:h])
            J = np.stack([(e0 - err(poses[(j + 1) * h : (j + 2) * h])) / eps for j in range(6)], axis=2)  # de/dq [h,6,6]
            for k in range(h):
                q[k, 3:] += np.linalg.solve(J[k].T @ J[k] + 1e-4 * np.eye(6), J[k].T @ e0[k])
        return q[:, 3:], np.abs(err(self.tcp_poses(q))).max(axis=1)

    def _tabulate_comfort_poses(self, iters: int = 60) -> np.ndarray:
        """Arm configurations [len(_COMFORT_HEIGHTS), 6] with the TCP COMFORT_REACH ahead of the base at each height,
        tool down, fingers closing along the base x axis (``arm_ik`` from ARM_READY)."""
        h = len(_COMFORT_HEIGHTS)
        goals = np.stack([np.full(h, COMFORT_REACH), np.zeros(h), _COMFORT_HEIGHTS], axis=1)
        goals = np.concatenate([goals, np.tile(n.READY_TCP_QUAT, (h, 1))], axis=1)
        q, residual = self.arm_ik(goals, iters=iters)
        self.comfort_residual = residual  # heights the arm cannot reach keep a residual; the table is only a preference
        return q

    def comfort_pose(self, tcp_height: float) -> np.ndarray:
        """Arm configuration [6] of the comfort term for a TCP at ``tcp_height`` (interpolated)."""
        return np.array([np.interp(tcp_height, _COMFORT_HEIGHTS, self._comfort_table[:, j]) for j in range(6)])

    def set_target_weights(self, comfort: float, base_hold: float = 0.0, arm_weights=ARM_COMFORT_WEIGHTS) -> None:
        """Per-joint weights of cuRobo's joint-target term (multiplied by its ``cspace_target_weight``): ``comfort``
        on the arm joints (towards the comfort pose), ``base_hold`` on the base joints (towards the measured base pose,
        i.e. a price on moving the base). Can be changed between steps."""
        w = torch.tensor([base_hold] * 3 + [comfort * float(x) for x in arm_weights], device=DEVICE, dtype=torch.float32)
        for rollout in self.mpc.get_all_rollout_instances(include_optimizer_rollouts=True):
            for cost in rollout.get_cost_component_by_name("cspace"):
                if cost is not None:
                    cost.config.cspace_target_dof_weight.copy_(w)

    def set_pose_weight(self, position: float, orientation: float, non_terminal: float | None = None) -> None:
        """Weights of the TCP pose term (cuRobo's MPC default: 5000, 200) and the factor applied to them at the
        non-terminal steps of the plan (``None``: leave it). With a small factor only the end of the horizon counts and
        every re-solve postpones the motion again; a large one makes the plan get there early. Can be changed
        between steps."""
        w = torch.tensor([position, orientation], device=DEVICE, dtype=torch.float32)
        for rollout in self.mpc.get_all_rollout_instances(include_optimizer_rollouts=True):
            for cost in rollout.get_cost_component_by_name("tool_pose"):
                if cost is not None:
                    cost.config.weight.copy_(w)
                    cost._weight.copy_(w)
        if non_terminal is not None and non_terminal != self._non_terminal:
            from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria

            criteria = ToolPoseCriteria.track_position_and_orientation(non_terminal_scale=non_terminal)
            self.mpc.update_tool_pose_criteria({self.tool_frame: criteria})
            self._non_terminal = non_terminal

    # -- world -----------------------------------------------------------------------------
    def set_world(self, prims: list[Prim]) -> None:
        """Replace the collision world by ``prims`` (world frame)."""
        from curobo.scene import Scene

        if len(prims) > self.max_cuboids:
            raise ValueError(f"{len(prims)} obstacles > max_cuboids={self.max_cuboids}")
        self.mpc.scene_collision_checker.load_collision_model(
            Scene.create(prims_to_scene_dict(prims, (0.0, 0.0, 0.0), margin=self.collision_margin))
        )
        self._prims = {p.name: p for p in prims}

    def enable_obstacle(self, name: str, enable: bool = True) -> None:
        self.mpc.scene_collision_checker.enable_obstacle(name, enable=enable, env_idx=0)

    def enable_finger_collision(self, enable: bool = True) -> None:
        """Switch the collision spheres of the fingers (cuRobo's ``grasp_contact_link_names``) on or off, as cuRobo's
        ``plan_grasp`` does for the final approach: at the grasp the fingertips are within the table's margin."""
        kin = self.mpc.kinematics.config.kinematics_config
        for link in kin.grasp_contact_link_names:
            if link != "attached_object":
                (kin.enable_link_spheres if enable else kin.disable_link_spheres)(link)

    # -- control ---------------------------------------------------------------------------
    def reset(self, q) -> None:
        """Start a new run from configuration ``q`` [9] at rest. The next ``step`` is a cold start."""
        state = self._js(q)
        if not self._setup_done:
            self.mpc.setup(state)
            self._setup_done = True
        else:
            self.mpc.update_current_state(state)
            self.mpc.reset_robot(state)
        self._goal_q = np.asarray(q, dtype=np.float32).copy()
        self._base_target = None

    def set_base_target(self, base_xy_yaw=None) -> None:
        """Base part of the joint-target term: towards ``base_xy_yaw`` (x, y, yaw in [-pi, pi]), or, with None, towards
        the measured base pose (``base_hold``: stay where you are). Weighted by ``set_target_weights``'s
        ``base_hold``. The yaw target is a joint target: the base turns the plain difference, never across +-pi."""
        self._base_target = None if base_xy_yaw is None else np.asarray(base_xy_yaw, dtype=np.float32).copy()

    def reset_warm_start(self, q) -> None:
        """Throw the optimiser's warm start away (the next ``step`` is a cold start from ``q``, at rest); for when it is
        stuck (``whole_body_control.StallDetector``)."""
        self.mpc.reset_robot(self._js(q))

    def set_goal(self, tcp_pose_world: np.ndarray) -> None:
        """TCP goal pose [7] (world frame); also moves the comfort pose to the goal's height. Cheap, call every step."""
        from curobo.types import GoalToolPose

        g = torch.as_tensor(np.asarray(tcp_pose_world, dtype=np.float32), device=DEVICE)
        self.mpc.update_goal_tool_poses(
            GoalToolPose(
                tool_frames=self.mpc.tool_frames,
                position=g[:3].reshape(1, 1, 1, 1, 3),
                quaternion=g[3:].reshape(1, 1, 1, 1, 4),
            ),
            run_ik=False,
        )
        self._goal_q[3:] = self.comfort_pose(float(tcp_pose_world[2]))
        self.mpc.enable_joint_position_tracking()  # update_goal_tool_poses(run_ik=False) switches it off

    def step(self, q, v, a) -> MpcPlan:
        """One solve from the measured configuration ``q`` [9] with the reference velocity / acceleration ``v``, ``a``
        (from the previous plan, at the current time). Returns the plan from now on."""
        T = self.knot_dt
        # base part of the joint target: stay where the base is, or go to the base target (weighted by base_hold)
        self._goal_q[:3] = q[:3] if self._base_target is None else self._base_target
        self.mpc.update_goal_state(self._js(self._goal_q))
        q_in, v_in, a_in = back_extrapolate(np.asarray(q, float), np.asarray(v, float), np.asarray(a, float), T)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = self.mpc.optimize_action_sequence(self._js(q_in, v_in, a_in))
        js = res.robot_state_sequence.joint_state
        torch.cuda.synchronize()
        solve = time.perf_counter() - t0
        k = INTERPOLATION_STEPS  # sample index of "now"

        def arr(x):
            return x[0, k:].detach().cpu().numpy().astype(np.float64)

        return MpcPlan(
            position=arr(js.position),
            velocity=arr(js.velocity),
            acceleration=arr(js.acceleration),
            dt=T / INTERPOLATION_STEPS,
            solve_time=solve,
            feasible=bool(res.success.reshape(-1)[0]) if res.success is not None else False,
        )
