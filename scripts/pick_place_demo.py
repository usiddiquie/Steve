"""Pick and place in Isaac Sim: the cuRobo MPC expert takes the cube from the pick table to the marker on the place table.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_place_demo.py --headless --episodes 3          # MP4s in logs/videos/
    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_place_demo.py --headless --episodes 30 --no-video
    OMNI_KIT_ACCEPT_EULA=YES python scripts/pick_place_demo.py --headless --episodes 1 --seed 9 --trace   # one episode

Expert: ``WholeBodyPickPlaceController`` (approach, close, lift 20 cm, carry, place, open, retreat 10 cm), fed the
measured base pose, arm joints and (privileged) cube pose every control step (30 Hz). Each episode samples a
scenario from its seed (``envs/pick_place_scene``: base start, arm start, cube pose); the place pose is fixed.
Success: after the retreat (and 1 s more), the cube rests on the place table within ``PLACE_TOL`` of the target and
``PLACE_YAW_TOL`` of its heading (the cube looks the same every 90 degrees), out of the gripper.
Videos: overview of the room | wrist camera RGB | wrist camera depth (0 - 2 m, turbo colour map), the wrist images
scaled up from 128 x 128 without smoothing, so every camera pixel shows.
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
parser.add_argument("--max-time", type=float, default=60.0, help="[s] per episode")
parser.add_argument("--trace", action="store_true", help="print the cube in the hand and the fingers (closing, lift, carry), the TCP to its goal (approach, place)")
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
from steve_il.planning.client import WholeBodyPickPlaceClient  # noqa: E402
from steve_il.planning.world import Prim  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import gripper  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402
from steve_il.robots.gripper import GRIP_CLOSE_RATE, GRIP_OPEN, GRIP_PRE_CLOSE, GRIP_TARGET  # noqa: E402

BASE_SCALE = np.array(lim.SIM_MAX_SPEED)  # normalised base action 1.0 = this twist (steve_env_cfg.ActionsCfg)
FAST_CLOSE = 0.5  # [s] close quickly to just before contact ...
CLOSED_HOLD = 0.5  # [s] ... ramp slowly to GRIP_TARGET, then hold this long before lifting
PLACE_TOL = 0.03  # [m] success: the cube's centre this close to the target (sideways) ...
PLACE_YAW_TOL = np.radians(10.0)  # ... its heading this close (modulo 90 degrees) ...
REST_TOL = 0.01  # [m] ... and resting on the table (centre height)


class Episode:
    def __init__(self, env, expert, seed: int, writer=None):
        self.env, self.expert, self.seed, self.writer = env, expert, seed, writer
        self.dt = env.step_dt
        self.device = env.device
        self.robot = env.scene["robot"]
        self.cube = env.scene["cube"]
        self.tool_id = self.robot.find_bodies("ur5e_tool0")[0][0]
        self.finger_ids = self.robot.find_joints([n.GRIPPER_DRIVEN_JOINT, "right_outer_knuckle_joint"], preserve_order=True)[0]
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

    def cube_in_hand(self) -> np.ndarray:
        """Where the cube is in the ``ur5e_tool0`` frame [m], from the simulator's poses (not the planner's model)."""
        tool = self.robot.data.body_pose_w[0, self.tool_id].cpu().numpy().astype(float)
        cube = self.cube.data.root_pos_w[0].cpu().numpy().astype(float)
        return geo.quat_rotate(geo.quat_conj(tool[3:]), cube - tool[:3])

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
        self.expert.reset([*pps.STATIC_PRIMS, cube], cube, self.base_pose, self.arm_q, pps.TABLE_TOP_Z,
                          pps.PLACE_XY_YAW, pps.PLACE_WAYPOINT, close_time)
        log.update(cube=sc.cube_xy_yaw, start=sc.base_start, phase=wbc.APPROACH, phase_start={wbc.APPROACH: 0.0},
                   stall_resets=0, twist=[], cube_in_hand=[])
        t_closing = None
        phase = wbc.APPROACH
        while self.t < max_time:
            t0 = time.perf_counter()
            cmd = self.expert.act(self.base_pose, self.arm_q, self.cube_pose())
            log["act"].append(time.perf_counter() - t0)
            if cmd.solve_time is not None:
                log["solve"].append(cmd.solve_time)
            log["stall_resets"] += bool(cmd.stall_reset)
            if cmd.phase != phase:
                log["phase_start"][cmd.phase] = self.t
            phase = log["phase"] = cmd.phase
            if phase == wbc.DONE:
                break
            if phase == wbc.CLOSING:  # fast to just before contact, then slowly to the holding angle
                t_closing = 0.0 if t_closing is None else t_closing + self.dt
                grip = pre * min(t_closing / FAST_CLOSE, 1.0) + max(0.0, t_closing - FAST_CLOSE) * GRIP_CLOSE_RATE
                grip = min(grip, GRIP_TARGET)
            elif phase in (wbc.LIFT, wbc.CARRY, wbc.PLACE):
                grip = GRIP_TARGET
            else:  # approach, and from opening on
                grip = GRIP_OPEN
            self.prev_target = cmd.arm_target
            self.grip = grip
            log["twist"].append(np.asarray(cmd.base_twist, dtype=float))
            log.setdefault("twist_phase", []).append(phase)
            if args.trace and phase in (wbc.CLOSING, wbc.LIFT, wbc.CARRY) and round(self.t / self.dt) % 6 == 0:
                tool = self.robot.data.body_pose_w[0, self.tool_id].cpu().numpy().astype(float)
                cq = self.cube.data.root_quat_w[0].cpu().numpy().astype(float)
                rel_yaw = np.degrees(geo.wrap_angle(4 * (geo.quat_to_yaw(cq) - geo.quat_to_yaw(tool[3:])))) / 4
                fingers = self.robot.data.joint_pos[0, self.finger_ids].cpu().numpy()
                print(f"  t {self.t:5.1f} {phase:8s} cube in tool0 [mm] {np.round(self.cube_in_hand() * 1000, 1)} "
                      f"cube yaw to tool (mod 90) {rel_yaw:+5.1f} deg fingers {np.round(fingers, 3)} grip cmd {grip:.2f}", flush=True)
            if args.trace and phase in (wbc.PLACE, wbc.APPROACH) and round(self.t / self.dt) % 15 == 0:
                d = cmd.tcp[:3] - cmd.goal[:3]
                print(f"  t {self.t:5.1f} {phase:8s} tcp-goal xy {np.hypot(d[0], d[1]) * 1000:6.1f} mm z {d[2] * 1000:+6.1f} mm "
                      f"yaw {np.degrees(wbc.yaw_error(cmd.tcp[3:], cmd.goal[3:])):5.1f} deg goal z {cmd.goal[2]:.3f} "
                      f"twist {np.round(cmd.base_twist, 2)} w {({k: round(v, 3) for k, v in cmd.weights.items()} if cmd.weights else '')}", flush=True)
            if phase in (wbc.CARRY, wbc.PLACE):  # how far the cube moves in the hand while it is carried
                log["cube_in_hand"].append(self.cube_in_hand())
            if phase == wbc.CARRY:  # tool tilt from straight down, TCP height
                log.setdefault("carry_tcp", []).append((float(np.arccos(np.clip(-geo.quat_rotate(cmd.tcp[3:], np.array([0.0, 0.0, 1.0]))[2], -1, 1))),
                                                        float(cmd.tcp[2])))
            tw = cmd.base_twist
            self.step(cmd.base_twist, cmd.arm_target, grip, [
                f"phase {phase}",
                f"base twist vx {tw[0]:+.2f} vy {tw[1]:+.2f} m/s  wz {tw[2]:+.2f} rad/s",
                f"TCP to goal {np.linalg.norm(cmd.tcp[:3] - cmd.goal[:3]) * 100:5.1f} cm",
            ])
        for _ in range(round(1.0 / self.dt)):  # let it settle, then check where the cube is
            self.step(np.zeros(3), self.prev_target, getattr(self, "grip", GRIP_OPEN), [f"phase {phase} (settling)"])
        c = self.cube_pose()
        target = pps.PickPlaceScenario.place_prim().pose
        log["place_err"] = float(np.hypot(*(c[:2] - target[:2])))
        log["yaw_err"] = float(abs(geo.wrap_angle(4 * (geo.quat_to_yaw(c[3:]) - pps.PLACE_XY_YAW[2]))) / 4)
        log["height_err"] = float(c[2] - target[2])
        log["tilt"] = float(geo.cube_tilt(c[3:]))
        log["success"] = (phase == wbc.DONE and log["place_err"] <= PLACE_TOL and log["yaw_err"] <= PLACE_YAW_TOL
                          and abs(log["height_err"]) <= REST_TOL)
        log["time"] = self.t
        tw = np.array(log["twist"])
        log["max_speed"] = float(np.hypot(tw[:, 0], tw[:, 1]).max())
        log["max_turn"] = float(np.abs(tw[:, 2]).max())
        ph = np.array(log["twist_phase"])
        log["max_by_phase"] = {k: (float(np.hypot(tw[ph == k, 0], tw[ph == k, 1]).max()), float(np.abs(tw[ph == k, 2]).max()))
                               for k in dict.fromkeys(ph)}
        log["max_acc"] = float((np.hypot(*np.diff(tw[:, :2], axis=0).T) / self.dt).max())
        hand = np.array(log["cube_in_hand"])
        log["slip"] = float(np.linalg.norm(hand - hand[0], axis=1).max()) if len(hand) else 0.0
        carry = np.array(log.get("carry_tcp", [(0.0, np.nan)]))
        log["carry_tilt"], log["carry_low"] = float(carry[:, 0].max()), float(carry[:, 1].min())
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
    with WholeBodyPickPlaceClient() as expert:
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
            phases = " ".join(f"{k} {v:.1f}" for k, v in r["phase_start"].items())
            print(f"[{'PASS' if r['success'] else 'FAIL'}] seed {seed}: ended in {r['phase']}; cube {r['place_err'] * 1000:.0f} mm "
                  f"/ {np.degrees(r['yaw_err']):.1f} deg off the target, {r['height_err'] * 1000:+.0f} mm high, tilted "
                  f"{np.degrees(r['tilt']):.1f} deg; phases from [s]: {phases}; stall resets {r['stall_resets']}; "
                  f"base max {r['max_speed']:.2f} m/s, {r['max_turn']:.2f} rad/s, {r['max_acc']:.1f} m/s^2; "
                  f"cube slipped {r['slip'] * 1000:.0f} mm in the hand; carry: tool tilt max {np.degrees(r['carry_tilt']):.1f} "
                  f"deg, TCP down to {r['carry_low']:.2f} m; "
                  f"max m/s, rad/s by phase: { {k: (round(a, 2), round(b, 2)) for k, (a, b) in r['max_by_phase'].items()} }; "
                  f"warm solves median {np.median(solve):.1f} ms; {r['time']:.1f} s sim in {r['wall']:.1f} s wall"
                  + ("" if args.no_video else f"; video {path}"), flush=True)
    ok = sum(r["success"] for r in results)
    print(f"\n{ok}/{len(results)} episodes succeeded")
    times = [r["time"] for r in results if r["success"]]
    if times:
        print(f"episode time (successes): median {np.median(times):.1f} s, max {max(times):.1f} s")
    failed = [r["seed"] for r in results if not r["success"]]
    if failed:
        print(f"failed seeds: {failed}")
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
