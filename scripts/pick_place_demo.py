"""Pick-and-place room in Isaac Sim: the cuRobo MPC expert picks the cube off the pick table; videos with the wrist camera.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_place_demo.py --headless --episodes 3          # MP4s in logs/videos/
    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_place_demo.py --headless --episodes 10 --no-video

So far the expert only picks (approach, close, lift 20 cm: ``WholeBodyPickController``); carrying the cube to the place
table comes next. Each episode samples a scenario from its seed (``envs/pick_place_scene``: base start, arm start,
cube pose). Videos: overview of the room | wrist camera RGB | wrist camera depth (0 - 2 m, turbo colour map), the
wrist images scaled up from 128 x 128 without smoothing, so every camera pixel shows.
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
parser.add_argument("--max-time", type=float, default=40.0, help="[s] per episode")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.no_video:
    args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il import PROJECT_ROOT  # noqa: E402
from steve_il.envs import pick_place_scene as pps  # noqa: E402
from steve_il.envs.pick_place_env_cfg import (  # noqa: E402
    VIDEO_SIZE,
    VIDEO_VIEWS,
    WRIST_CAM,
    PickPlaceEnvCfg,
    place_video_cameras,
    with_video_cameras,
    with_wrist_camera,
)
from steve_il.envs.steve_env_cfg import ACTION_DIM, ARM, BASE, GRIPPER  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.planning import grasps  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.planning.client import WholeBodyPickClient  # noqa: E402
from steve_il.planning.world import Prim  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import gripper  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402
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
        self.sc = pps.sample_scenario(np.random.default_rng(seed))
        self.obs = None
        self.t = 0.0
        self.prev_target = np.array(self.sc.arm_start)  # last arm command
        self.log = dict(seed=seed, solve=[], act=[], sim_wall=0.0)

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
        return self.obs["privileged"]["cube_pose"][0].cpu().numpy().astype(float)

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

        h = VIDEO_SIZE[1]
        views = [self.env.scene[name].data.output["rgb"][0, ..., :3].cpu().numpy() for name in VIDEO_VIEWS]
        out = self.env.scene[WRIST_CAM].data.output
        rgb = out["rgb"][0, ..., :3].cpu().numpy()
        depth = out["distance_to_image_plane"][0, ..., 0].cpu().numpy()
        depth = np.nan_to_num(depth, nan=wcam.DEPTH_MAX, posinf=wcam.DEPTH_MAX).clip(0.0, wcam.DEPTH_MAX)
        depth = cv2.applyColorMap((depth / wcam.DEPTH_MAX * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        wrist = [cv2.resize(np.ascontiguousarray(im), (h, h), interpolation=cv2.INTER_NEAREST) for im in (rgb, depth)]
        img = np.ascontiguousarray(np.concatenate([*views, *wrist], axis=1))
        lines = [f"seed {self.seed}  t={self.t:5.2f}s", *text]
        for i, line in enumerate(lines):
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
        x0 = VIDEO_SIZE[0] * len(views)
        for x, label in ((x0, "wrist RGB 128x128"), (x0 + h, f"wrist depth 0-{wcam.DEPTH_MAX:.0f} m")):
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, label, (x + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
        return img

    # -- episode -----------------------------------------------------------------------------
    def reset(self) -> None:
        """Robot at the scenario's start pose, cube on the pick table, everything settled."""
        self.obs, _ = self.env.reset()
        ids = self.robot.find_joints(list(n.BASE_PLANAR_JOINTS) + list(n.ARM_JOINTS), preserve_order=True)[0]
        q = torch.tensor([[*self.sc.base_start, *self.sc.arm_start]], dtype=torch.float32, device=self.device)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
        pose = torch.as_tensor(self.sc.cube_prim().pose, dtype=torch.float32, device=self.device).reshape(1, 7).clone()
        pose[:, :3] += self.origin
        self.cube.write_root_pose_to_sim(pose)
        self.cube.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.device))
        for _ in range(round(0.5 / self.dt)):
            self.step(np.zeros(3), self.sc.arm_start, GRIP_OPEN, ["settling"])
        self.t = 0.0

    def run(self, max_time: float) -> dict:
        sc, log = self.sc, self.log
        cube = Prim(pps.CUBE.name, "box", pps.CUBE.size, self.cube_pose())
        expected = gripper.finger_angle_for_width(grasps.grasp_width(cube, grasps.topdown_quat(0.0)))
        pre = expected - GRIP_PRE_CLOSE
        close_time = FAST_CLOSE + (GRIP_TARGET - pre) / GRIP_CLOSE_RATE + CLOSED_HOLD
        self.expert.reset([*pps.STATIC_PRIMS, cube], cube, self.base_pose, self.arm_q, pps.TABLE_TOP_Z, close_time)
        log.update(cube=sc.cube_xy_yaw, start=sc.base_start, phase=wbc.APPROACH, t_close=None)
        t_closing = None
        phase = wbc.APPROACH
        while self.t < max_time:
            t0 = time.perf_counter()
            cmd = self.expert.act(self.base_pose, self.arm_q)
            log["act"].append(time.perf_counter() - t0)
            if cmd.solve_time is not None:
                log["solve"].append(cmd.solve_time)
            if phase == wbc.APPROACH and cmd.phase == wbc.CLOSING:
                log["t_close"] = self.t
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
            self.prev_target = cmd.arm_target
            tw = cmd.base_twist
            self.step(cmd.base_twist, cmd.arm_target, grip, [
                f"phase {phase}",
                f"base twist vx {tw[0]:+.2f} vy {tw[1]:+.2f} m/s  wz {tw[2]:+.2f} rad/s",
                f"TCP to goal {np.linalg.norm(cmd.tcp[:3] - cmd.goal[:3]) * 100:5.1f} cm",
            ])
        for _ in range(round(1.0 / self.dt)):  # hold the cube up for a moment, then check it is in the hand
            grip = GRIP_TARGET if t_closing is not None else GRIP_OPEN
            self.step(np.zeros(3), self.prev_target, grip, [f"phase {phase} (holding)"])
        c = self.cube_pose()
        tcp = self.expert.tcp_pose(np.array([*self.base_pose, *self.arm_q]))
        log["lift"] = float(c[2] - sc.cube_prim().pose[2])
        log["cube_off_tcp"] = float(np.hypot(*(c[:2] - tcp[:2])))
        log["success"] = phase == wbc.DONE and log["lift"] >= LIFTED and log["cube_off_tcp"] <= HELD_RADIUS
        log["time"] = self.t
        return log


def main() -> int:
    import imageio

    cfg = PickPlaceEnvCfg()
    cfg.seed = args.seed
    if not args.no_video:
        cfg = with_wrist_camera(with_video_cameras(cfg))
    env = ManagerBasedRLEnv(cfg)
    if not args.no_video:
        place_video_cameras(env)
    video_dir = args.video_dir or PROJECT_ROOT / "logs" / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    print("starting the cuRobo MPC process (first run compiles CUDA kernels, ~1 min) ...", flush=True)
    results = []
    with WholeBodyPickClient() as expert:
        for i in range(args.episodes):
            seed = args.seed + i
            writer = None
            path = video_dir / f"pick_place_seed{seed:03d}.mp4"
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
            solve = np.array(r["solve"][1:]) * 1000
            close = f"closed at {r['t_close']:.1f}s" if r["t_close"] is not None else "never closed"
            print(f"[{'PASS' if r['success'] else 'FAIL'}] seed {seed}: start {np.round(r['start'], 2)}, cube "
                  f"{np.round(r['cube'], 2)}; {close}; cube lifted {r['lift'] * 100:.1f} cm, {r['cube_off_tcp'] * 1000:.0f} mm "
                  f"off the TCP; warm solves median {np.median(solve):.1f} ms; {r['time']:.1f} s sim in {r['wall']:.1f} s wall"
                  + ("" if args.no_video else f"; video {path}"), flush=True)
    ok = sum(r["success"] for r in results)
    print(f"\n{ok}/{len(results)} episodes succeeded")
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
