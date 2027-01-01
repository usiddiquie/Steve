"""Closed-loop evaluation of flow-matching policy checkpoints in the pick-place or pick-lift env (``policy.rollout``;
the task the policy was trained on).

Pick and lift: the real robot's camera (``wrist_camera.D435I``), the table where the seed puts it; an episode ends
when the cube has been 25 cm up for 2 s, falls, or at ``--max-time`` (default 30 s); success: still up at the end.
Approach and pick: the same, from about a metre away (default 45 s); the policy sees the true masks of the table and
the cube (the renderer's segmentation; ``--mask-noise``: with the training's noise, as the real detector's), and
each episode also reports how close the base's footprint came to the table edge. Approach and stack: the same with
the red cube's mask too (default 60 s); over when the green cube rests on the red one and the gripper has been open
for 1 s (``rollout.StackJudge``); success: still on it at the end.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/eval_policy.py --headless --run outputs/fm/v1_100ep --ckpt 10000 100000
    OMNI_KIT_ACCEPT_EULA=YES python scripts/eval_policy.py --headless --run outputs/fm/v1_100ep --ckpt 100000 \\
        --episodes 3 --envs 3 --video 3                                                     # MP4s in logs/videos/

Seeds from ``--seed`` (default 10000: the dataset uses 0, 1, 2, ...; these are never in it). Every sub-env runs one
episode at a time, all of a wave start together: reset to the seed's scenario, settle 0.5 s, the policy (10 Hz:
two observation steps of wrist RGB-D, centre-cropped, and ``obs/policy`` state; a chunk is sampled when the last
one's 8 executed steps are used up; ``ActionQueue`` / ``GripperDriver`` turn them into 30 Hz env actions), then a
final settle of 1 s and the expert's success test with the gripper open. An episode ends when the cube is on the
target and the gripper has been open for 1 s, when the cube falls off, or at ``--max-time``.

The wrist camera is the tiled one the dataset was rendered with, rendered every control step as in the render pass.
Results per checkpoint: ``<run>/eval/ckpt_<step>_seeds<a>-<b>.json`` and a summary line.
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402
from steve_il.policy import base_cap, smooth_chunk  # noqa: E402  (numpy only)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--run", type=Path, required=True, help="training run directory (outputs/fm/<name>)")
parser.add_argument("--ckpt", nargs="+", default=["last"], help="checkpoint steps, 'last' or 'all'")
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--seed", type=int, default=10_000, help="first seed")
parser.add_argument("--envs", type=int, default=50, help="sub-envs (episodes at once)")
parser.add_argument("--max-time", type=float, default=None, help="[s] of policy time per episode (60; pick_lift 30)")
parser.add_argument("--flow-steps", type=int, default=None, help="Euler steps (default: the checkpoint's)")
parser.add_argument("--video", type=int, default=0, help="MP4s of the first K episodes (adds video cameras: few envs)")
parser.add_argument("--mask-noise", action="store_true", help="masks policies: the training's mask / depth noise")
parser.add_argument("--speed-scale", type=float, default=1.0,
                    help="approach: base twists times this after the speed cap, as real/approach_bridge.py does")
parser.add_argument("--base-stop", type=float, default=None,
                    help="approach: [m] the base stops for good once the footprint's gap to the table, less --lead s "
                         "at the current speed, is this (real/approach_bridge.py --stop-gap)")
parser.add_argument("--lead", type=float, default=0.4, help="[s] see --base-stop")
parser.add_argument("--base-cap", action="store_true",
                    help="approach, with --base-stop: instead of the lock, the base's speed capped by the gap left "
                         "(base_cap; the real bridge's --cap), stopped for good base_cap.LOCK from --base-stop")
parser.add_argument("--base-delay", type=float, default=0.0,
                    help="[s] approach: the base gets each twist this late (the real base's ~0.5 s, sometimes)")
parser.add_argument("--real-holes", type=Path, default=None,
                    help="masks policies: an .npz of real depth-hole masks ('holes' [K, 96, 128] bool, from the real "
                         "wrist camera); each step one at random is cut into the table's depth (the D435i's stereo "
                         "shadow along the gripper, which the renderer does not have)")
parser.add_argument("--samples", type=int, default=1,
                    help="chunks sampled per step; run the one that carries on the last (rollout.pick_sample)")
parser.add_argument("--reduce", choices=("pick", "mean"), default="pick",
                    help="--samples: run the one that carries on the last chunk (pick) or their mean (mean)")
parser.add_argument("--n-exec", type=int, default=None,
                    help="steps of each chunk run before the next (default: the checkpoint's n_action_steps)")
parser.add_argument("--noise-scale", type=float, default=1.0, help="the flow's starting noise times this")
parser.add_argument("--smooth", action="store_true",
                    help="each chunk's arm as one smooth rest-to-rest motion (smooth_chunk; the real bridge's --smooth)")
parser.add_argument("--v-max", type=float, default=smooth_chunk.V_MAX, help="[rad/s] --smooth: per joint")
parser.add_argument("--a-max", type=float, default=smooth_chunk.A_MAX, help="[rad/s^2] --smooth: per joint")
parser.add_argument("--fill-holes", action="store_true",
                    help="masks policies: fill the depth holes inside the masks (pdata.fill_depth_holes), as the "
                         "policy server does on the robot")
parser.add_argument("--box-stop", type=float, default=None, help="[m] as serve_policy.py's")
parser.add_argument("--view-shift", type=int, nargs=2, default=None, help="[px] down, right: the wrist picture moved by this (needs a multi-px error)")
parser.add_argument("--near-box", choices=("empty", "far"), default=None,
                    help="cabinet policies: with a third of the box nearer than the wrist camera's minimum none of it has depth but specks "
                         "(the robot, 2026-12-31, with pdata.drop_far_readings), or its upper third reads 0.42 m (without)")
parser.add_argument("--blank", choices=("wrist", "tower"), default=None,
                    help="approach_pick_side: this camera sees nothing at all (the policy must do with the other)")
parser.add_argument("--reference-noise", type=float, default=1.0,
                    help="open_door, shelf_pick: the error of the measured start position (data.REFERENCE_NOISE) times this")
parser.add_argument("--start", choices=("drive", "door", "pick"), default="drive",
                    help="cabinet_full: away from the cabinet, or at the stop with the door closed / open")
parser.add_argument("--hold-back", type=float, default=0.0,
                    help="[m] every arm target this far back along the hand's axis (serve_policy.py's option); negative: deeper; "
                         "cabinet_full: once the arm has left its rest")
parser.add_argument("--door-gap", type=float, default=0.0,
                    help="[m] the fingertips no closer to the door's face (serve_policy.py's option), after --hold-back")
parser.add_argument("--closed-reading", type=float, default=None,
                    help="[rad] the policy is told this whenever the gripper is closed (> 0.7), as on the robot: the real reading "
                         "does not tell an empty closed gripper (sim 0.748) from one that pushes the door (0.80)")
parser.add_argument("--frame-gap", type=int, default=1,
                    help="steps between the two frames the policy sees (the robot's server skips frames when it is behind)")
parser.add_argument("--sight-delay", type=int, default=0,
                    help="cabinet tasks: steps until a box or handle that comes into view has a mask (the server's search)")
parser.add_argument("--trace", action="store_true",
                    help="write each episode's base pose, arm joints, arm targets and door (10 Hz) to an .npz beside the results")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il import PROJECT_ROOT  # noqa: E402
from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.collect import episode as epi  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs.pick_place_env_cfg import WRIST_CAM, with_wrist_camera  # noqa: E402
from steve_il.envs.steve_env_cfg import ACTION_DIM, ARM, BASE, GRIPPER  # noqa: E402
from steve_il.envs.cabinet import handle_x  # noqa: E402
from steve_il.envs.cabinet_scene import ARM_REST as CABINET_REST  # noqa: E402
from steve_il.planning import arm_ik  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy import rollout  # noqa: E402
from steve_il.policy.model import FlowMatchingPolicy  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots.gripper import GRIP_OPEN  # noqa: E402

BASE_SCALE = np.array(lim.SIM_MAX_SPEED)  # normalised base action 1.0 = this twist

SETTLE_STEPS = round(epi.SETTLE_TIME / pdata.POLICY_DT)  # 10 Hz steps
FINAL_STEPS = round(epi.FINAL_SETTLE_TIME / pdata.POLICY_DT)


TASK = json.loads((args.run / "run.json").read_text())["config"].get("task", "pick_place")
LIFT_TASK = TASK in ("pick_lift", "approach_pick", "approach_pick_side")  # pick the cube and lift it (success: LiftJudge)
SEG = "instance_id_segmentation_fast"
HANDLE_X = handle_x(True)  # [m] world, the door shut
FULL = TASK == "cabinet_full"  # ... after driving up to it
CABINET = FULL or TASK in ("open_door", "shelf_pick", "close_door")  # both cameras, the base stands still
if TASK == "pick_lift":
    from steve_il.envs import pick_lift_scene as pls  # noqa: E402
    from steve_il.envs.pick_lift_env_cfg import VIDEO_SIZE, VIDEO_VIEWS, place_video_cameras, with_video_cameras  # noqa: E402

    CAM_MODEL = wcam.D435I
elif CABINET or TASK in ("approach_pick", "approach_pick_side", "approach_stack"):
    from steve_il.envs import pick_lift_scene as pls  # noqa: E402
    from steve_il.envs.approach_pick_env_cfg import (  # noqa: E402
        VIDEO_SIZE,
        VIDEO_VIEWS,
        place_video_cameras,
        with_video_cameras,
    )

    CAM_MODEL = wcam.D435I
else:
    from steve_il.envs.pick_place_env_cfg import (  # noqa: E402
        VIDEO_SIZE,
        VIDEO_VIEWS,
        place_video_cameras,
        with_video_cameras,
    )

    CAM_MODEL = None
TASK_DEF = tasks.get(TASK)
MAX_TIME = args.max_time or {"pick_lift": 30.0, "approach_pick": 45.0, "approach_pick_side": 45.0, "open_door": 40.0, "shelf_pick": 40.0, "close_door": 40.0, "cabinet_full": 110.0}.get(TASK, 60.0)
REAL_HOLES = None if args.real_holes is None else torch.as_tensor(np.load(args.real_holes)["holes"]).bool()
APPROACH = TASK in ("approach_pick", "approach_pick_side", "approach_stack")  # the base drives up: report its closest approach
STACK = TASK == "approach_stack"
TWO = CABINET or TASK == "approach_pick_side"  # the tower camera too
SIDE = TASK == "approach_pick_side"  # the robot's right side to the table, and the tower camera
if SIDE:
    from steve_il.envs import approach_pick_side_scene as side_scene  # noqa: E402
    from steve_il.envs.approach_pick_side_env_cfg import TOWER_CAM, own_labels, with_tower_camera  # noqa: E402


if CABINET:
    from steve_il.envs.approach_pick_side_env_cfg import TOWER_CAM  # noqa: E402
    from steve_il.envs.cabinet_env_cfg import own_labels, with_tower_camera  # noqa: E402
    from steve_il.envs import cabinet_scene as cabs  # noqa: E402
    from steve_il.robots import tower_camera as tcam  # noqa: E402

    ZED = tcam.cabinet_camera(TASK)
BASE_REST = 0.015  # [m/s], [rad/s] cabinet_full: a slower twist is none (as the bridge; the demonstrations' slowest is 0.03)


def edge_gap(base) -> float:
    """The footprint's distance to the table edge."""
    return side_scene.edge_gap(base) if SIDE else -base[0] - pls.base_front_reach(base[2])


def checkpoints(run: Path, which: list[str]) -> list[Path]:
    found = sorted(run.glob("ckpt_*.pt"))
    if not found:
        raise SystemExit(f"no checkpoints in {run}")
    if which == ["all"]:
        return found
    out = []
    for w in which:
        out.append(found[-1] if w == "last" else run / f"ckpt_{int(w):06d}.pt")
        if not out[-1].exists():
            raise SystemExit(f"{out[-1]} does not exist")
    return out



def near_box_depth(mask: torch.Tensor, depth_mm: torch.Tensor, how: str) -> torch.Tensor:
    """``--near-box``: [N, H, W] labels and depth (0: none)."""
    box = mask == ds.MASK_CUBE
    n = box.sum((1, 2))
    near = (box & (depth_mm == 0)).sum((1, 2)) > 0.3 * n.clamp(min=1)
    keep = torch.rand(box.shape, device=box.device) < 0.02
    out = torch.where(near[:, None, None] & box & ~keep, torch.zeros_like(depth_mm), depth_mm)
    if how == "far":
        rank = box.any(2).cumsum(1) / box.any(2).sum(1, keepdim=True).clamp(min=1)  # the box's rows from its top, 0 .. 1
        out = torch.where(near[:, None, None] & box & (rank[..., None] < 0.35), torch.full_like(depth_mm, 420), out)
    return out


class Evaluator:
    def __init__(self, env):
        self.env, self.dev, self.n = env, env.device, env.num_envs
        self.robot, self.cube, self.cam = env.scene["robot"], env.scene["cube"], env.scene[WRIST_CAM]
        self.tower = env.scene[TOWER_CAM] if TWO else None
        self.q_ids = self.robot.find_joints(list(n.BASE_PLANAR_JOINTS) + list(n.ARM_JOINTS), preserve_order=True)[0]
        self.timing = {"env_step": 0.0, "inference": 0.0, "chunks": 0, "control_steps": 0}

    def scene_labels(self, cam=None) -> torch.Tensor:
        """[N, H, W] uint8: ds.MASK_TABLE / ds.MASK_CUBE where the renderer's segmentation has the table / the cube."""
        cam = cam or self.cam
        if TWO:  # only the sub-env's own table and cube (cabinet: box and handle)
            return own_labels(cam, SEG, **({"cabinet": True} if self.cabinet_depth and cam is self.tower else {}))
        labels = cam.data.info[SEG]["idToLabels"]
        seg = cam.data.output[SEG][..., 0]
        out = torch.zeros(seg.shape, dtype=torch.uint8, device=seg.device)
        for name, value in (("/table", ds.MASK_TABLE), ("/cube", ds.MASK_CUBE), ("/target", ds.MASK_TARGET)):
            inst = [int(i) for i, path in labels.items() if name in str(path).lower()]
            out[torch.isin(seg, torch.tensor(inst, dtype=seg.dtype, device=seg.device))] = value
        return out

    def observe(self, obs) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Images [N, C, h, w] as the policy was trained on them, low-dim [N, LOWDIM_DIM], arm joints [N, 6]."""
        out = self.cam.data.output
        depth = pdata.depth_mm_tensor(pdata.center_crop(out["distance_to_image_plane"][..., 0], self.crop, h_axis=-2))
        if self.min_depth_mm:
            depth = torch.where(depth < self.min_depth_mm, torch.zeros_like(depth), depth)
        if self.image_mode in pdata.MASK_MODES:
            mask = self.scene_labels()
            if args.sight_delay and CABINET:
                mask = self.late(mask, "wrist", 0)
            mask = pdata.center_crop(mask, self.crop, h_axis=-2)
            if args.mask_noise:
                mask, depth = pdata.mask_noise(mask, depth, target=self.image_mode in ("masks_target", "masks_cabinet"))
            if REAL_HOLES is not None:
                pick = torch.randint(len(REAL_HOLES), (self.n,), device=self.dev)
                holes = pdata.center_crop(REAL_HOLES.to(self.dev)[pick], self.crop, h_axis=-2)
                depth = torch.where(holes & (mask == ds.MASK_TABLE), torch.zeros_like(depth), depth)
            if args.view_shift:  # labels and depth moved in the picture: a camera a little off
                dy, dx = args.view_shift
                mask, depth = (torch.roll(x, (dy, dx), (-2, -1)) for x in (mask, depth))
            if args.near_box:  # what the real D435i gives on the box right in front of it
                depth = near_box_depth(mask, depth, args.near_box)
            if args.fill_holes:
                depth = pdata.fill_depth_holes(mask, depth)
            image = pdata.masks_tensor(self.image_mode, mask, depth)
            if TWO:
                image = (image, self.observe_tower())
                if args.blank:
                    image[("wrist", "tower").index(args.blank)].zero_()
        else:
            image = pdata.image_tensor(pdata.center_crop(out["rgb"][..., :3], self.crop, h_axis=-3), depth)
        p = {k: v.cpu().numpy() for k, v in obs["policy"].items()}
        zeros = np.zeros((self.n, 3), np.float32)  # pick_lift: the base stands still, no base observations
        grip_pos = p["gripper_pos"]
        if args.closed_reading is not None:
            grip_pos = np.where(np.asarray(grip_pos) > 0.7, args.closed_reading, grip_pos)
        arm = p["arm_joint_pos"]
        low = pdata.lowdim_obs(arm, grip_pos, p.get("base_pose", zeros),
                               p.get("base_odom_vel", zeros))
        low = torch.as_tensor(low, device=self.dev)
        if self.joints_only:
            low = low[:, : pdata.JOINTS_DIM]
        if self.reference is not None:
            low = torch.cat([low, self.reference], 1)
        return image, low, arm.astype(float)

    def late(self, mask: torch.Tensor, camera: str, instead: int) -> torch.Tensor:
        """--sight-delay: the box's and the handle's labels only once they have been in view that long."""
        mask = mask.clone()
        for label in (ds.MASK_CUBE, ds.MASK_TARGET):
            m = mask == label
            n = self.in_view.get((camera, label), torch.full((self.n,), args.sight_delay, device=self.dev))
            n = torch.where(m.sum((1, 2)) >= 3, n + 1, 0)  # what is in view at the start has its mask at once
            self.in_view[camera, label] = n
            mask[m & (n <= args.sight_delay)[:, None, None]] = instead
        return mask

    def observe_tower(self) -> torch.Tensor:
        """The tower camera's image [N, 3, h, w] as the policy was trained on it."""
        depth, mask = self.tower.data.output["distance_to_image_plane"][..., 0], self.scene_labels(self.tower)
        if CABINET:  # rendered larger, the camera's own picture cut out
            (x, y), z = tcam.centred(ZED)[1], ZED
            depth, mask = (v[:, y:y + z.height, x:x + z.width] for v in (depth, mask))
        if args.sight_delay and CABINET:
            mask = self.late(mask, "tower", ds.MASK_TABLE if self.cabinet_depth else 0)
        if args.mask_noise and self.cabinet_depth:
            mask = pdata.cabinet_mask_noise(mask, pdata.depth_mm_tensor(depth), self.cabinet_draws, ZED)
        depth = pdata.depth_mm_tensor(pdata.center_crop(depth, self.crop_tower, h_axis=-2))
        mask = pdata.center_crop(mask, self.crop_tower, h_axis=-2)
        if args.mask_noise:
            mask, depth = pdata.mask_noise(mask, depth, edge=pdata.TOWER_EDGE, target=CABINET)
        return pdata.tower_image_tensor(mask, depth, self.image_mode, self.cabinet_depth)

    def reset(self, scenarios: list) -> dict:
        obs, _ = self.env.reset()
        ids = torch.arange(len(scenarios), device=self.dev)
        q = torch.tensor([[*sc.base_start, *sc.arm_start] for sc in scenarios], dtype=torch.float32, device=self.dev)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self.q_ids, env_ids=ids)
        if TASK_DEF.place_scene is not None:
            TASK_DEF.place_scene(self.env, ids, scenarios)
        pose = torch.tensor(np.array([sc.cube_prim().pose for sc in scenarios]), dtype=torch.float32, device=self.dev)
        pose[:, :3] += self.env.scene.env_origins[ids]
        self.cube.write_root_pose_to_sim(pose, env_ids=ids)
        self.cube.write_root_velocity_to_sim(torch.zeros(len(scenarios), 6, device=self.dev), env_ids=ids)
        return obs

    def run_wave(self, policy: FlowMatchingPolicy, seeds: list[int], writers: dict) -> list[dict]:
        self.crop, self.min_depth_mm, self.image_mode = policy.cfg.crop, policy.cfg.min_depth_mm, policy.cfg.image_mode
        self.crop_tower = policy.cfg.crop_tower
        self.cabinet_depth, self.joints_only = policy.cfg.cabinet_depth, policy.cfg.joints_only
        self.cabinet_draws = torch.tensor(np.array([np.random.default_rng([s, 2]).random(4) for s in seeds]
                                                   + [np.ones(4)] * (self.n - len(seeds))), dtype=torch.float32, device=self.dev)  # --mask-noise
        To, gap = policy.cfg.obs_horizon, args.frame_gap
        N = self.n
        self.in_view = {}
        kw = {"stage": args.start} if FULL else {}
        scen = [(TASK_DEF.eval_sample or TASK_DEF.sample)(np.random.default_rng(s), **kw) for s in seeds]
        obs = self.reset(scen)
        self.reference = None
        if policy.cfg.reference:  # as measured before a run on the robot: one error per episode
            from steve_il.envs import cabinet_scene as cs

            ref = [cs.reference(TASK, sc.base_start, sc.box_xy_yaw)
                   + args.reference_noise * np.random.default_rng([s, 1]).normal(0, pdata.REFERENCE_NOISE)
                   for s, sc in zip(seeds, scen)]
            self.reference = torch.tensor(np.array(ref + ref[:1] * (N - len(ref))), dtype=torch.float32, device=self.dev)
        stage = ["settle"] * len(seeds) + ["idle"] * (N - len(seeds))
        left = [SETTLE_STEPS] * N
        smooth = (args.v_max, args.a_max) if args.smooth else None
        n_exec = args.n_exec or policy.cfg.n_action_steps
        queue = [rollout.ActionQueue(n_exec, smooth=smooth) for _ in range(N)]
        box_first = np.zeros((N, 2))  # base_link, --box-stop
        bounds = [rollout.CabinetBounds(args.door_gap, args.box_stop, 0.033, 0.019, CABINET_REST) for _ in range(N)] if FULL and args.door_gap and args.box_stop is not None else None
        acc = [[] for _ in range(N)]
        t_stop = [None] * N  # approach: the policy time [s] the base stopped (after it had moved)
        moved = [False] * N  # the arm's joint acceleration [rad/s^2] (norm) every control step while running
        vel_prev = None
        driver = [rollout.GripperDriver(pls.cube_prim(*pls.CUBE_REGION_XY, 0.0) if LIFT_TASK or STACK or CABINET else None)
                  for _ in range(N)]
        if CABINET:  # closing on the box's 3.5 cm
            for d in driver:
                d.pre = tasks.BoxGripper(None).pre
        judge: list[rollout.Judge | None] = [None] * N
        hist = [deque(maxlen=(To - 1) * gap + 1) for _ in range(N)]
        closed = [False] * N
        arm_hold = np.array([sc.arm_start for sc in scen] + [np.zeros(6)] * (N - len(seeds)), dtype=float)
        chunks = [0] * N
        min_gap = [np.inf] * N  # approach_pick: the footprint's closest approach to the table edge [m]
        base_locked = [None] * N  # --base-stop: the gap [m] at which the base was stopped for good
        capper = [base_cap.BaseCap(pdata.POLICY_DT) for _ in range(N)]  # --base-cap
        twist_fifo = deque([np.zeros((N, 3))] * round(args.base_delay / pdata.POLICY_DT))  # --base-delay
        results: dict[int, dict] = {}
        self.trace = {s: [] for s in seeds}
        gen = torch.Generator(device=self.dev).manual_seed(0)
        while any(s in ("settle", "run", "final") for s in stage):
            img, low, arm_q = self.observe(obs)
            for i in range(N):
                if stage[i] == "idle":
                    arm_hold[i] = arm_q[i]
                if stage[i] != "run":
                    continue
                im = tuple(x[i] for x in img) if TWO else img[i]
                while len(hist[i]) < (To - 1) * gap:  # the first step: its observation repeated, as in training
                    hist[i].append((im, low[i]))
                hist[i].append((im, low[i]))
            need = [i for i in range(N) if stage[i] == "run" and queue[i].empty]
            if need:
                t0 = time.perf_counter()
                if TWO:
                    images = tuple(torch.stack([torch.stack([h[0][c] for h in list(hist[i])[::gap]]) for i in need]) for c in (0, 1))
                else:
                    images = torch.stack([torch.stack([h[0] for h in list(hist[i])[::gap]]) for i in need])
                lowdim = torch.stack([torch.stack([h[1] for h in list(hist[i])[::gap]]) for i in need])
                S = args.samples
                if S > 1:
                    lowdim = lowdim.repeat_interleave(S, 0)
                    images = (tuple(x.repeat_interleave(S, 0) for x in images) if TWO
                              else images.repeat_interleave(S, 0))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=lowdim.is_cuda):
                    chunk = policy.sample(images, lowdim, steps=args.flow_steps, generator=gen,
                                          noise_scale=args.noise_scale)
                chunk = pdata.absolute(chunk.float().cpu().numpy(), np.repeat(arm_q[need], S, axis=0))
                if args.hold_back:
                    for c, i in zip(chunk, np.repeat(need, S)):  # a chunk the arm cannot follow so (far from the cabinet) stays as it is
                        # cabinet_full: only once the arm works. Else it creeps out of its rest while the base still drives, and the
                        # door's face (CabinetBounds) is an old one; on the robot the base is locked from there on (2027-01-01)
                        if FULL and np.abs(arm_q[i] - CABINET_REST).max() < rollout.CabinetBounds.AT_REST:
                            continue
                        try:
                            c[:, pdata.ARM] = arm_ik.along_tool(c[:, pdata.ARM], -args.hold_back)
                        except ValueError:
                            pass
                if bounds:  # cabinet_full: as the server, each in its part of the task
                    b, o, shut = (obs["privileged"][x].cpu().numpy() for x in ("base_pose", "cube_pose", "door_pos"))
                    fingers = np.asarray(obs["policy"]["gripper_pos"].cpu().numpy()).reshape(N, -1)[:, 0]
                    for j, i in enumerate(np.repeat(need, S)):
                        c, s = np.cos(b[i, 2]), np.sin(b[i, 2])
                        to_base = np.array([[c, s], [-s, c]])
                        handle = to_base @ ([HANDLE_X + float(shut[i].reshape(-1)[0]), 0.0] - b[i, :2])  # moves with the door, as the server sees it
                        bounds[i].seen(arm_q[i], fingers[i] < 0.1, handle, -b[i, 2], to_base @ (o[i, :2] - b[i, :2]))
                        chunk[j] = bounds[i].apply(chunk[j], arm_q[i], fingers[i] < 0.1, n_exec)
                elif args.door_gap:  # the door's face is the world's y = 0
                    b = obs["privileged"]["base_pose"].cpu().numpy()
                    for j, i in enumerate(np.repeat(need, S)):
                        c, s = np.cos(b[i, 2]), np.sin(b[i, 2])
                        chunk[j][:, pdata.ARM] = arm_ik.keep_off(chunk[j][:, pdata.ARM], (-b[i, 1] * s, -b[i, 1] * c), -b[i, 2], args.door_gap, 0.033)
                if args.box_stop is not None and not bounds:
                    b, o = (obs["privileged"][x].cpu().numpy() for x in ("base_pose", "cube_pose"))
                    fingers = np.asarray(obs["policy"]["gripper_pos"].cpu().numpy()).reshape(N, -1)[:, 0]
                    for j, i in enumerate(np.repeat(need, S)):
                        c, s = np.cos(b[i, 2]), np.sin(b[i, 2])
                        if chunks[i] == 0:
                            box_first[i] = np.array([[c, s], [-s, c]]) @ (o[i, :2] - b[i, :2])
                        chunk[j] = rollout.stop_at_box(chunk[j], arm_q[i], box_first[i], -b[i, 2], args.box_stop, n_exec, fingers[i] < 0.1)
                chunk = chunk.reshape(len(need), S, *chunk.shape[1:])
                for j, i in enumerate(need):
                    if args.reduce == "mean":
                        queue[i].push(chunk[j].mean(0))
                    else:
                        k = rollout.pick_sample(chunk[j][:, :, pdata.ARM], queue[i].tail, n_exec)
                        queue[i].push(chunk[j, k])
                    chunks[i] += 1
                self.timing["inference"] += time.perf_counter() - t0
                self.timing["chunks"] += len(need)

            P = ds.RENDER_PERIOD
            twist = np.zeros((N, 3))
            arm = np.repeat(arm_hold[:, None], P, axis=1)
            grip = np.full((N, P), GRIP_OPEN)
            for i in range(N):
                if stage[i] == "run":
                    twist[i], arm[i], closed[i] = queue[i].pop()
                    arm_hold[i] = arm[i, -1]
                if stage[i] in ("run", "final"):
                    grip[i] = [driver[i].command(closed[i]) for _ in range(P)]
            twist = np.clip(twist, -1, 1)
            if TASK_DEF.max_base_speed is not None:  # the base's speed limit, as in the collection (and on the robot)
                over = np.abs(twist * BASE_SCALE) / np.asarray(TASK_DEF.max_base_speed)
                twist = twist / np.maximum(1.0, over.max(axis=1, keepdims=True))
            if FULL:
                v = np.abs(twist * BASE_SCALE)
                twist[(np.hypot(v[:, 0], v[:, 1]) < BASE_REST) & (v[:, 2] < BASE_REST)] = 0.0
            if APPROACH:
                twist = twist * args.speed_scale
                if args.base_stop is not None:
                    base = obs["privileged"]["base_pose"].cpu().numpy().astype(float)
                    speed = np.linalg.norm(obs["policy"]["base_odom_vel"].cpu().numpy()[:, :2], axis=1)
                    for i in range(N):
                        gap = edge_gap(base[i])
                        if args.base_cap:
                            to_stop = gap - args.base_stop  # (not "left": the settle countdown)
                            if stage[i] == "run" and base_locked[i] is None and to_stop <= base_cap.LOCK:
                                base_locked[i] = float(gap)
                            if stage[i] == "run":
                                twist[i] = capper[i](twist[i] * BASE_SCALE, to_stop) / BASE_SCALE
                        elif stage[i] == "run" and base_locked[i] is None and gap - speed[i] * args.lead <= args.base_stop:
                            base_locked[i] = float(gap)
                        if base_locked[i] is not None:
                            twist[i] = 0.0
                if twist_fifo:
                    twist_fifo.append(twist)
                    twist = twist_fifo.popleft()
            for k in range(P):
                act = torch.zeros(N, ACTION_DIM, device=self.dev)
                act[:, BASE] = torch.as_tensor(twist, dtype=torch.float32, device=self.dev)
                act[:, ARM] = torch.as_tensor(arm[:, k], dtype=torch.float32, device=self.dev)
                act[:, GRIPPER] = torch.as_tensor(grip[:, k], dtype=torch.float32, device=self.dev)
                t0 = time.perf_counter()
                obs, *_ = self.env.step(act)
                self.timing["env_step"] += time.perf_counter() - t0
                vel = obs["privileged"]["arm_joint_vel"].cpu().numpy().astype(float)
                if vel_prev is not None:
                    a_norm = np.linalg.norm(vel - vel_prev, axis=1) / rollout.CONTROL_DT
                    for i in range(N):
                        if stage[i] == "run":
                            acc[i].append(float(a_norm[i]))
                vel_prev = vel
                self.timing["control_steps"] += 1
                for i, w in writers.items():
                    if i < len(seeds) and stage[i] != "done":
                        w.append_data(self.frame(i, seeds[i], stage[i], judge[i], closed[i], chunks[i]))

            cube = obs["privileged"]["cube_pose"].cpu().numpy().astype(float)
            target = obs["privileged"]["target_pose"].cpu().numpy().astype(float) if STACK else None
            door = obs["privileged"]["door_pos"].cpu().numpy() if CABINET else None
            tgt = (lambda i: (target[i],)) if STACK else (lambda i: (door[i],)) if CABINET else (lambda i: ())
            if APPROACH or FULL:
                base = obs["privileged"]["base_pose"].cpu().numpy().astype(float)
                for i in range(N):
                    if stage[i] in ("run", "final"):
                        min_gap[i] = min(min_gap[i], cabs.gap(base[i]) if FULL else edge_gap(base[i]))
            if args.trace:
                b, q = (obs["privileged"]["base_pose"].cpu().numpy(), obs["policy"]["arm_joint_pos"].cpu().numpy())
                for i, s in enumerate(seeds):
                    if stage[i] == "run":
                        self.trace[s].append(np.r_[b[i], q[i], arm[i, -1], door[i].reshape(-1)[:1] if CABINET else np.nan,
                                                   *((cube[i], closed[i], twist[i] * BASE_SCALE) if FULL else ())])
            for i in range(N):
                if stage[i] == "settle":
                    left[i] -= 1
                    if left[i] == 0:
                        stage[i] = "run"
                        queue[i].reset(obs["policy"]["arm_joint_pos"][i].cpu().numpy())
                        judge[i] = (rollout.LiftJudge(cube[i, 2], pls.LIFT_SUCCESS, MAX_TIME) if LIFT_TASK
                                    else rollout.StackJudge(cube[i, 2], MAX_TIME) if STACK
                                    else rollout.CabinetJudge(TASK_DEF, scen[i], MAX_TIME) if CABINET
                                    else rollout.Judge(cube[i, 2], MAX_TIME))
                elif stage[i] == "run":
                    if APPROACH and t_stop[i] is None:
                        sp = float(np.linalg.norm(obs["policy"]["base_odom_vel"][i, :2].cpu().numpy()))
                        moved[i] = moved[i] or sp > 0.05
                        if moved[i] and sp < 0.01:
                            t_stop[i] = judge[i].t
                    if judge[i].update(cube[i], closed[i], *tgt(i)):
                        stage[i], left[i] = "final", FINAL_STEPS
                elif stage[i] == "final":
                    left[i] -= 1
                    if left[i] == 0:
                        stage[i] = "done"
                        results[i] = dict(seed=seeds[i], chunks=chunks[i],
                                          **judge[i].result(cube[i], closed[i], *tgt(i)))
                        a = np.array(acc[i] or [0.0])
                        results[i]["arm_acc_p95"], results[i]["arm_acc_max"] = float(np.percentile(a, 95)), float(a.max())
                        if FULL:
                            b = base[i]
                            results[i].update(min_gap=float(min_gap[i]), end_gap=float(cabs.gap(b)), end_x=float(b[0] - cabs.STOP_X),
                                              end_yaw=float(b[2]))
                        if APPROACH:
                            results[i]["min_gap"] = float(min_gap[i])
                            results[i]["t_base_stop"] = t_stop[i]
                            tp = results[i].get("t_picked")
                            results[i]["pick_after_stop"] = None if tp is None or t_stop[i] is None else tp - t_stop[i]
                            results[i]["base_stopped_at"] = base_locked[i]
        return [results[i] for i in range(len(seeds))]

    def frame(self, i: int, seed: int, stage: str, judge, closed: bool, chunks: int) -> np.ndarray:
        import cv2

        h = VIDEO_SIZE[1]
        views = [self.env.scene[name].data.output["rgb"][i, ..., :3].cpu().numpy() for name in VIDEO_VIEWS]
        out = self.cam.data.output
        rgb = out["rgb"][i, ..., :3].cpu().numpy()
        depth = out["distance_to_image_plane"][i, ..., 0].cpu().numpy()
        depth = np.nan_to_num(depth, nan=wcam.DEPTH_MAX, posinf=wcam.DEPTH_MAX).clip(0.0, wcam.DEPTH_MAX)
        depth = cv2.applyColorMap((depth / wcam.DEPTH_MAX * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        ww = round(h * rgb.shape[1] / rgb.shape[0])
        wrist = [cv2.resize(np.ascontiguousarray(im), (ww, h), interpolation=cv2.INTER_NEAREST) for im in (rgb, depth)]
        if TWO:
            top = self.tower.data.output["rgb"][i, ..., :3].cpu().numpy()
            tw = round(h * top.shape[1] / top.shape[0])
            wrist.append(cv2.resize(np.ascontiguousarray(top), (tw, h), interpolation=cv2.INTER_NEAREST))
        img = np.ascontiguousarray(np.concatenate([*views, *wrist], axis=1))
        t = judge.t if judge is not None else 0.0
        lines = [f"policy  seed {seed}  t={t:5.1f}s  {stage}", f"gripper {'closed' if closed else 'open'}  chunk {chunks}"]
        for k, line in enumerate(lines):
            for color, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(img, line, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)
        return img


def main() -> int:
    ckpts = checkpoints(args.run, args.ckpt)
    run_cfg = json.loads((args.run / "run.json").read_text())["config"]
    data_types = (*wcam.DATA_TYPES, SEG) if run_cfg.get("image_mode") in pdata.MASK_MODES else wcam.DATA_TYPES
    cfg = with_wrist_camera(TASK_DEF.env_cfg(), camera=CAM_MODEL, data_types=data_types)
    if TWO:
        cfg = with_tower_camera(cfg, data_types=data_types, **({"camera": ZED} if CABINET else {}))
    if args.video:
        cfg = with_video_cameras(cfg)
    cfg.scene.num_envs = min(args.envs, args.episodes)
    env = ManagerBasedRLEnv(cfg)
    if args.video:
        place_video_cameras(env)
    ev = Evaluator(env)
    seeds = list(range(args.seed, args.seed + args.episodes))
    out_dir = args.run / "eval"
    out_dir.mkdir(exist_ok=True)
    summaries = []
    for path in ckpts:
        ckpt = torch.load(path, map_location=env.device, weights_only=True)
        policy = FlowMatchingPolicy.from_checkpoint(ckpt).to(env.device).eval()
        start, t_before = time.perf_counter(), dict(ev.timing)
        results, traces = [], {}
        for w0 in range(0, len(seeds), ev.n):
            wave = seeds[w0:w0 + ev.n]
            writers = {}
            if args.video and w0 < args.video:
                import imageio

                vdir = PROJECT_ROOT / "logs" / "videos"
                vdir.mkdir(parents=True, exist_ok=True)
                for i in range(min(len(wave), args.video - w0)):
                    name = f"policy_{args.run.name}_{path.stem}_seed{wave[i]}.mp4"
                    writers[i] = imageio.get_writer(vdir / name, fps=round(1 / rollout.CONTROL_DT), macro_block_size=1)
            try:
                results += ev.run_wave(policy, wave, writers)
                traces.update({str(s): np.array(t) for s, t in ev.trace.items()})
            finally:
                for w in writers.values():
                    w.close()
        wall = time.perf_counter() - start
        for r in results:
            print(f"  [{'PASS' if r['success'] else 'FAIL'}] seed {r['seed']}: {r['reason']} after {r['time']:.1f} s, "
                  f"cube {r['place_err'] * 1000:.0f} mm / {np.degrees(r['yaw_err']):.1f} deg off, lifted "
                  f"{r.get('lifted', float('nan')) * 100:.0f} cm, picked "
                  f"{'-' if r['t_picked'] is None else round(r['t_picked'], 1)} s, max lift "
                  f"{r['max_lift'] * 100:.0f} cm, {r['chunks']} chunks"
                  + (f", closest to the table {r['min_gap'] * 100:.1f} cm" if "min_gap" in r else ""), flush=True)
        ok = [r for r in results if r["success"]]
        t = {k: ev.timing[k] - t_before[k] for k in ev.timing}
        summary = {
            "checkpoint": path.name, "step": int(ckpt.get("step", -1)), "seeds": [seeds[0], seeds[-1]],
            "success": len(ok), "episodes": len(results), "picked": sum(r["picked"] for r in results),
            "reasons": dict(Counter(r["reason"] for r in results)),
            "time_success_median": float(np.median([r["time"] for r in ok])) if ok else None,
            "place_err_success_median_mm": float(np.median([r["place_err"] for r in ok]) * 1000) if ok else None,
            "sampling_ms_per_chunk": 1000 * t["inference"] / max(1, t["chunks"]),
            "wall_s": wall, "flow_steps": args.flow_steps or policy.cfg.flow_steps,
        }
        if FULL:
            print(f"base: closest to the door {min(r['min_gap'] for r in results):.3f} m, ends " + ", ".join(
                f"{k} {np.min(v):.3f} .. {np.max(v):.3f}" for k, v in ((k, [r[k] for r in results]) for k in ("end_gap", "end_x", "end_yaw"))),
                flush=True)
        if APPROACH:
            gaps = [r["min_gap"] for r in results]
            summary["min_gap_cm"] = {"min": 100 * min(gaps), "median": 100 * float(np.median(gaps)),
                                     "max": 100 * max(gaps), "under_17": int(sum(g < 0.17 for g in gaps))}
            print(f"closest to the table: min {100 * min(gaps):.1f} cm, median {100 * np.median(gaps):.1f} cm, max "
                  f"{100 * max(gaps):.1f} cm, {sum(g < 0.17 for g in gaps)} under 17 cm", flush=True)
            pas = [r["pick_after_stop"] for r in results if r.get("pick_after_stop") is not None]
            if pas:
                summary["pick_after_stop_s"] = {"median": float(np.median(pas)), "p90": float(np.percentile(pas, 90)),
                                                "n": len(pas)}
                print(f"pick after the base stopped: median {np.median(pas):.1f} s, p90 {np.percentile(pas, 90):.1f} s "
                      f"({len(pas)} picked)", flush=True)
        out = out_dir / (f"{path.stem}_seeds{seeds[0]}-{seeds[-1]}{'_noise' if args.mask_noise else ''}"
            f"{f'_speed{args.speed_scale:g}' if args.speed_scale != 1 else ''}"
            f"{f'_stop{args.base_stop:g}' if args.base_stop is not None else ''}"
            f"{'_cap' if args.base_cap else f'_lead{args.lead:g}' if args.base_stop is not None else ''}"
            f"{f'_delay{args.base_delay:g}' if args.base_delay else ''}"
            f"{f'_gap{args.frame_gap}' if args.frame_gap != 1 else ''}{f'_sight{args.sight_delay}' if args.sight_delay else ''}"
            f"{f'_blank{args.blank}' if args.blank else ''}{f'_from_{args.start}' if args.start != 'drive' else ''}{f'_closed{args.closed_reading}' if args.closed_reading is not None else ''}{f'_back{args.hold_back}' if args.hold_back else ''}{f'_gap{args.door_gap}mm' if args.door_gap else ''}"
            f"{f'_ref{args.reference_noise:g}' if args.reference_noise != 1 else ''}"
            f"{'_realholes' if args.real_holes else ''}{'_filled' if args.fill_holes else ''}{f'_near{args.near_box}' if args.near_box else ''}{f'_stop{args.box_stop}' if args.box_stop is not None else ''}{'_shift%d_%d' % tuple(args.view_shift) if args.view_shift else ''}"
            f"{f'_flow{args.flow_steps}' if args.flow_steps else ''}"
            f"{f'_samples{args.samples}' if args.samples > 1 else ''}{'_mean' if args.reduce == 'mean' else ''}"
            f"{f'_noise{args.noise_scale:g}' if args.noise_scale != 1 else ''}{f'_exec{args.n_exec}' if args.n_exec else ''}"
            f"{f'_smooth{args.v_max:g}-{args.a_max:g}' if args.smooth else ''}.json")
        out.write_text(json.dumps({"summary": summary, "episodes": results}, indent=1))
        if args.trace:
            np.savez(out.with_suffix(".npz"), **traces)
        summaries.append(summary)
        print(f"EVAL {path.name}: success {len(ok)}/{len(results)}, picked {summary['picked']}/{len(results)}, "
              f"ends {summary['reasons']}, successes median {summary['time_success_median'] or float('nan'):.1f} s and "
              f"{summary['place_err_success_median_mm'] or float('nan'):.0f} mm off; {wall / 60:.1f} min wall, "
              f"env.step {1000 * t['env_step'] / max(1, t['control_steps']):.0f} ms, sampling "
              f"{1000 * t['inference'] / max(1, t['chunks']):.1f} ms per chunk", flush=True)
    print("\n" + "\n".join(f"{s['checkpoint']}: {s['success']}/{s['episodes']} ({s['picked']} picked)" for s in summaries))
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # Kit's close() can hang
