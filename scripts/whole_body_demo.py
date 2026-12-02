"""Whole-body pick in Isaac Sim: the cuRobo MPC expert drives base and arm together; optional MP4 videos.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/whole_body_demo.py --headless --episodes 5            # videos in logs/videos/
    OMNI_KIT_ACCEPT_EULA=YES python scripts/whole_body_demo.py --headless --episodes 30 --no-video  # pass / fail only

Each episode: a random cube on the table and a random base start pose away from it (``envs/whole_body_scene``; the
same seed gives the same scenario and, with ``--base random``, the same base response). Every control step (30 Hz) the measured base
pose and arm joints go to ``WholeBodyPickController`` in the cuRobo process (``WholeBodyPickClient``), which returns arm
joint targets, a body-frame base twist and the task phase; the gripper closes on the cube while the expert holds
still at the grasp, then the cube is lifted 20 cm. Success: the cube ends up at least 10 cm above the table, in the
gripper. Videos (``--enable_cameras`` is switched on automatically): overview | close-up, with time, phase and the
commanded base twist written on the frames.
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=0, help="seed of the first episode (episode i uses seed + i)")
parser.add_argument("--video-dir", type=Path, default=None, help="where to write the MP4s (default logs/videos)")
parser.add_argument("--no-video", action="store_true")
parser.add_argument("--max-time", type=float, default=30.0, help="[s] per episode")
parser.add_argument("--base", choices=("random", "nominal", "ideal"), default="random",
                    help="base response: randomised swerve model (default), one fixed swerve model, or the old ideal base")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.no_video:
    args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il import PROJECT_ROOT  # noqa: E402
from steve_il.envs import whole_body_scene as ws  # noqa: E402
from steve_il.envs.steve_env_cfg import ACTION_DIM, ARM, BASE, GRIPPER  # noqa: E402
from steve_il.envs.whole_body_pick_env_cfg import VIDEO_VIEWS, SteveWholeBodyPickEnvCfg, with_video_cameras  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.planning import grasps  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.planning.client import WholeBodyPickClient  # noqa: E402
from steve_il.planning.world import Prim  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import gripper  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots.base_response import BaseResponseCfg  # noqa: E402
from steve_il.robots.gripper import GRIP_CLOSE_RATE, GRIP_OPEN, GRIP_PRE_CLOSE, GRIP_TARGET  # noqa: E402

BASE_SCALE = np.array(lim.SIM_MAX_SPEED)  # normalised base action 1.0 = this twist (steve_env_cfg.ActionsCfg)
FAST_CLOSE = 0.5  # [s] close quickly to just before contact ...
CLOSED_HOLD = 0.5  # [s] ... ramp slowly to GRIP_TARGET, then hold this long before lifting
LIFTED = 0.10  # [m] the cube must end at least this far above its resting height
HELD_RADIUS = 0.03  # [m] ... and this close to the TCP (sideways)


class Episode:
    def __init__(self, env, expert, seed: int, writer=None):
        self.env, self.expert, self.seed, self.writer = env, expert, seed, writer
        self.dt = env.step_dt
        self.device = env.device
        self.robot = env.scene["robot"]
        self.cube = env.scene["cube"]
        self.origin = env.scene.env_origins[0]
        self.sc = ws.sample_scenario(np.random.default_rng(seed))
        self.obs = None
        self.t = 0.0
        self.prev_target = np.array(n.ARM_READY, dtype=float)  # last arm command
        self.log = dict(seed=seed, solve=[], act=[], track=0.0, sim_wall=0.0)

    # -- sim access --------------------------------------------------------------------------
    @property
    def base_pose(self) -> np.ndarray:
        b = self.obs["policy"]["base_pose"][0].cpu().numpy().astype(float)
        b[2] = geo.wrap_angle(b[2])  # the planning model's yaw is limited to +-pi
        return b

    @property
    def arm_q(self) -> np.ndarray:
        return self.obs["policy"]["arm_joint_pos"][0].cpu().numpy().astype(float)

    def cube_pose(self) -> np.ndarray:
        pos = (self.cube.data.root_pos_w[0] - self.origin).cpu().numpy()
        return np.concatenate([pos, self.cube.data.root_quat_w[0].cpu().numpy()]).astype(float)

    def step(self, twist, arm_target, grip: float, text: list[str] | None = None) -> None:
        act = torch.zeros(1, ACTION_DIM, device=self.device)
        act[0, BASE] = torch.as_tensor(np.clip(np.asarray(twist) / BASE_SCALE, -1, 1), device=self.device)
        act[0, ARM] = torch.as_tensor(np.asarray(arm_target), dtype=torch.float32, device=self.device)
        act[0, GRIPPER] = grip
        t0 = time.perf_counter()
        self.obs, *_ = self.env.step(act)
        self.log["sim_wall"] += time.perf_counter() - t0
        self.t += self.dt
        if self.writer is not None:
            self.writer.append_data(self.frame(text or []))

    def frame(self, text: list[str]) -> np.ndarray:
        import cv2

        views = [self.env.scene[name].data.output["rgb"][0, ..., :3].cpu().numpy() for name in VIDEO_VIEWS]
        img = np.ascontiguousarray(np.concatenate(views, axis=1))
        for i, line in enumerate([f"seed {self.seed}  t={self.t:5.2f}s", *text]):
            cv2.putText(img, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    # -- episode -----------------------------------------------------------------------------
    def reset(self) -> None:
        """Robot at the scenario's start pose with the arm ready, cube on the table, everything settled."""
        self.obs, _ = self.env.reset()
        self.base_model = self.env.action_manager.get_term("base").response
        if self.base_model is not None:
            self.base_model.reseed(self.seed)  # the base of episode `seed` is the same however the run started
        ids = self.robot.find_joints(list(n.BASE_PLANAR_JOINTS) + list(n.ARM_JOINTS), preserve_order=True)[0]
        q = torch.tensor([[*self.sc.base_start, *n.ARM_READY]], dtype=torch.float32, device=self.device)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
        pose = torch.as_tensor(self.sc.cube_prim().pose, dtype=torch.float32, device=self.device).reshape(1, 7).clone()
        pose[:, :3] += self.origin
        self.cube.write_root_pose_to_sim(pose)
        self.cube.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.device))
        for _ in range(round(0.5 / self.dt)):
            self.step(np.zeros(3), n.ARM_READY, GRIP_OPEN, ["settling"])
        self.t = 0.0

    def run(self, max_time: float) -> dict:
        sc, log = self.sc, self.log
        cube = Prim(ws.CUBE.name, "box", ws.CUBE.size, self.cube_pose())
        expected = gripper.finger_angle_for_width(grasps.grasp_width(cube, grasps.topdown_quat(0.0)))
        pre = expected - GRIP_PRE_CLOSE
        close_time = FAST_CLOSE + (GRIP_TARGET - pre) / GRIP_CLOSE_RATE + CLOSED_HOLD
        grasp = self.expert.reset([ws.TABLE, cube], cube, self.base_pose, self.arm_q, ws.TABLE_TOP_Z, close_time)
        log.update(cube=sc.cube_xy_yaw, start=sc.base_start, phase=wbc.APPROACH, t_close=None)
        t_closing = None
        phase = wbc.APPROACH
        while self.t < max_time:
            base, arm = self.base_pose, self.arm_q
            t0 = time.perf_counter()
            cmd = self.expert.act(base, arm)
            log["act"].append(time.perf_counter() - t0)
            if cmd.solve_time is not None:
                log["solve"].append(cmd.solve_time)
            if phase == wbc.APPROACH and cmd.phase == wbc.CLOSING:
                d = cmd.tcp[:3] - grasp[:3]
                log.update(t_close=self.t, lateral=float(np.hypot(d[0], d[1])), vertical=float(abs(d[2])),
                           facing=wbc.heading_error(base, grasp[:2]), stand=float(np.hypot(*(grasp[:2] - base[:2]))))
                t_closing = 0.0
            phase = log["phase"] = cmd.phase
            if phase == wbc.DONE:
                break
            if t_closing is None:
                grip = GRIP_OPEN
            else:
                t_closing += self.dt
                grip = pre * min(t_closing / FAST_CLOSE, 1.0) + max(0.0, t_closing - FAST_CLOSE) * GRIP_CLOSE_RATE
                grip = min(grip, GRIP_TARGET)
            log["track"] = max(log["track"], float(np.abs(arm - self.prev_target).max()))  # last command vs reached
            self.prev_target = cmd.arm_target
            tw = cmd.base_twist
            self.step(cmd.base_twist, cmd.arm_target, grip, [
                f"phase {phase}",
                f"base twist vx {tw[0]:+.2f} vy {tw[1]:+.2f} m/s  wz {tw[2]:+.2f} rad/s",
                f"TCP to goal {np.linalg.norm(cmd.tcp[:3] - cmd.goal[:3]) * 100:5.1f} cm",
            ])
        # hold the cube up for a moment, then check it is in the hand
        for _ in range(round(1.0 / self.dt)):
            grip = GRIP_TARGET if t_closing is not None else GRIP_OPEN
            self.step(np.zeros(3), self.prev_target, grip, [f"phase {phase} (holding)"])
        c = self.cube_pose()
        tcp = self.expert.tcp_pose(np.array([*self.base_pose, *self.arm_q]))
        log["lift"] = float(c[2] - sc.cube_prim().pose[2])
        log["cube_off_tcp"] = float(np.hypot(*(c[:2] - tcp[:2])))
        log["success"] = phase == wbc.DONE and log["lift"] >= LIFTED and log["cube_off_tcp"] <= HELD_RADIUS
        log["time"] = self.t
        return log


def place_cameras(env) -> None:
    origin = env.scene.env_origins[0]
    for name, (eye, target) in VIDEO_VIEWS.items():
        e = torch.tensor([eye], dtype=torch.float32, device=env.device) + origin
        t = torch.tensor([target], dtype=torch.float32, device=env.device) + origin
        env.scene[name].set_world_poses_from_view(e, t)


def main() -> int:
    import imageio

    cfg = SteveWholeBodyPickEnvCfg()
    cfg.seed = args.seed  # env seed; the base response is reseeded per episode (Episode.reset)
    cfg.actions.base.response = {"random": BaseResponseCfg(), "nominal": BaseResponseCfg.nominal(), "ideal": None}[args.base]
    if not args.no_video:
        cfg = with_video_cameras(cfg)
    env = ManagerBasedRLEnv(cfg)
    if not args.no_video:
        place_cameras(env)
    video_dir = args.video_dir or PROJECT_ROOT / "logs" / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    print("starting the cuRobo MPC process (first run compiles CUDA kernels, ~1 min) ...", flush=True)
    results = []
    with WholeBodyPickClient() as expert:
        for i in range(args.episodes):
            seed = args.seed + i
            writer = None
            path = video_dir / f"whole_body_seed{seed:03d}.mp4"
            if not args.no_video:
                writer = imageio.get_writer(path, fps=round(1 / env.step_dt), codec="libx264", quality=7, macro_block_size=8)
            try:
                t_wall = time.perf_counter()
                ep = Episode(env, expert, seed, writer)
                ep.reset()
                r = ep.run(args.max_time)
                r["wall"] = time.perf_counter() - t_wall
            finally:
                if writer is not None:
                    writer.close()
            results.append(r)
            solve = np.array(r["solve"][1:]) * 1000  # the first solve after a reset is a cold start (~46 ms)
            act = np.array(r["act"]) * 1000
            close = (f"closed at {r['t_close']:.1f}s: TCP off {r['lateral'] * 1000:.1f} mm sideways, {r['vertical'] * 1000:.1f} mm vertical, "
                     f"base facing {np.degrees(r['facing']):.0f} deg, {r['stand']:.2f} m from the cube") if r["t_close"] is not None else "never closed"
            print(f"[{'PASS' if r['success'] else 'FAIL'}] seed {seed}: {close}; cube lifted {r['lift'] * 100:.1f} cm, "
                  f"{r['cube_off_tcp'] * 1000:.0f} mm off the TCP; warm solves median {np.median(solve):.1f}, max {solve.max():.1f} ms, "
                  f"act round trip median {np.median(act):.1f} ms; arm tracking error max {r['track']:.3f} rad"
                  f"\n       timing: {r['time']:.1f} s sim in {r['wall']:.1f} s wall (incl. 0.5 s settle; x{r['time'] / r['wall']:.2f} real time): "
                  f"expert {act.sum() / 1000:.1f} s, env.step {r['sim_wall']:.1f} s"
                  + ("" if ep.base_model is None else f"\n       base: {ep.base_model.describe()}")
                  + ("" if args.no_video else f"; video {path}"), flush=True)
    ok = sum(r["success"] for r in results)
    print(f"\n{ok}/{len(results)} episodes succeeded")
    sim, wall = sum(r["time"] for r in results), sum(r["wall"] for r in results)
    print(f"timing: {sim:.1f} s sim in {wall:.1f} s wall (x{sim / wall:.2f} real time), "
          f"{3600 / (wall / len(results)):.0f} episodes / hour at this episode length")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # Kit's close() can hang; nothing to clean up here
