"""The tower camera's real picture of the cabinet next to the same view in Isaac Sim.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/cabinet_twin.py --headless --real shelf/auto.npz --out DIR

``--real``: npz with ``L`` (rectified left image) and ``d`` (its depth [m], ``perception.zed_depth``). Prints real minus
simulated depth on the cabinet's parts and writes a panel: real | sim, real depth | sim depth, difference (+-3 cm).
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--real", type=Path, required=True)
parser.add_argument("--out", type=Path, default=ROOT / "logs" / "cabinet_twin")
parser.add_argument("--base", type=float, nargs=3, default=(0.205, -1.084, 0.0), help="base_link in the cabinet frame")
parser.add_argument("--door", type=float, default=-0.486)
parser.add_argument("--box", type=float, nargs=3, default=(0.312, 0.166, 0.0))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.envs.cabinet_env_cfg import CabinetEnvCfg, place_doors, tower_image, with_tower_camera  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots import tower_camera as tcam  # noqa: E402


def main() -> None:
    cfg = with_tower_camera(CabinetEnvCfg(), tiled=False, camera=tcam.ZED_LEFT_SIDE,
                            data_types=("rgb", "distance_to_image_plane"))
    env = ManagerBasedRLEnv(cfg)
    env.reset()
    ids = torch.tensor([0], device=env.device)
    robot = env.scene["robot"]
    j = robot.find_joints(list(n.BASE_PLANAR_JOINTS) + list(n.ARM_JOINTS), preserve_order=True)[0]
    q = torch.tensor([[*args.base, *cs.ARM_REST]], dtype=torch.float32, device=env.device)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=j)
    place_doors(env, ids, [args.door])
    sc = cs.CabinetScenario(tuple(args.base), cs.ARM_REST, args.door, tuple(args.box))
    pose = torch.tensor(sc.box_pose()[None], dtype=torch.float32, device=env.device)
    pose[:, :3] += env.scene.env_origins
    env.scene["cube"].write_root_pose_to_sim(pose)
    action = torch.zeros(1, 10, device=env.device)
    action[0, 3:9] = torch.tensor(cs.ARM_REST)
    for _ in range(30):
        env.step(action)
    for _ in range(20):
        env.sim.render()
    cam = env.scene["tower_cam"]
    cam.update(0.0, force_recompute=True)
    rgb = tower_image(env, "rgb", tcam.ZED_LEFT_SIDE)[0, ..., :3].cpu().numpy().astype(np.uint8)[..., ::-1]
    dep = tower_image(env, "distance_to_image_plane", tcam.ZED_LEFT_SIDE)[0].cpu().numpy().squeeze().astype(float)
    print("[twin] door", env.scene["cabinet"].data.joint_pos[0].tolist(), "box",
          (env.scene["cube"].data.root_pos_w - env.scene.env_origins)[0].tolist(), "arm error [rad]",
          float((robot.data.joint_pos[0, j[3:]] - action[0, 3:9]).abs().max()), flush=True)
    real = np.load(args.real)
    L, d = real["L"], real["d"].astype(float)
    ok = np.isfinite(dep) & np.isfinite(d) & (dep < 3) & (d > 0)
    diff = np.where(ok, d - dep, np.nan)
    # where each part is, in the simulated picture's own geometry
    K = tcam.ZED_LEFT_SIDE
    v, u = np.mgrid[0:720, 0:1280]
    p = np.stack([(u - K.cx) * dep / K.fx, (v - K.cy) * dep / K.fy, dep], -1) @ K.mount_rotation().T + K.mount_pos
    p += [-0.115 + args.base[0], args.base[1], 0.766]  # cabinet frame (yaw 0)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    parts = {"door": (abs(y) < 0.006) & (z > 0.3) & (z < 0.85), "top's front edge": (abs(y + 0.02) < 0.004) & (z > 0.915) & (z < 0.93),
             "top": (abs(z - 0.935) < 0.003) & (y > 0.0), "shelf": (abs(z - 0.57) < 0.003) & (y > 0.10),
             "shelf edge": (abs(y - 0.06) < 0.004) & (z > 0.55) & (z < 0.565), "back": (y > 0.41) & (y < 0.43) & (x > 0.1),
             "floor": (abs(z) < 0.003) & (y < -0.03), "box front": (abs(y - args.box[1] + 0.072) < 0.004) & (z > 0.58) & (z < 0.71)}
    for name, m in parts.items():
        k = cv2.erode(m.astype(np.uint8), np.ones((3, 3))).astype(bool) & ok
        if k.sum() > 15:
            print(f"[twin] {name:17s} real - sim depth: median {1000 * np.median(diff[k]):+6.1f} mm "
                  f"(10-90 %: {1000 * np.percentile(diff[k], 10):+.0f} .. {1000 * np.percentile(diff[k], 90):+.0f}), {k.sum()} px", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    vis = lambda a, lo, hi: cv2.applyColorMap((255 * np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)  # noqa: E731
    crop = np.s_[60:620, 260:1160]
    rows = [np.hstack([L[crop], rgb[crop]]), np.hstack([cv2.addWeighted(L, 0.5, rgb, 0.5, 0)[crop], vis(diff, -0.03, 0.03)[crop]])]
    cv2.imwrite(str(args.out / "panel.png"), np.vstack(rows))
    np.savez_compressed(args.out / "sim.npz", rgb=rgb, depth=dep)


try:
    main()
except BaseException:
    import traceback

    traceback.print_exc()
    os._exit(1)
os._exit(0)
