"""Serve a trained pick-lift policy to the real robot (``real/policy_bridge.py`` runs there and connects).

    $PY scripts/serve_policy.py --run outputs/fm/pick_lift_v1 --ckpt 100000        # listens on 127.0.0.1:5555
    ssh -R 5555:127.0.0.1:5555 steve ...                                            # the robot reaches it

No Isaac Sim. Per request (``real/wire.py``) the bridge sends the last ``obs_horizon`` observations at 10 Hz: the
wrist camera's colour (uint8 RGB) and aligned depth (uint16 mm, 0 = none) already resized to the policy's camera
(``wrist_camera.D435I``, 128 x 96), the arm joints [rad] and the real gripper's reading [rad]. The server turns them
into what the policy was trained on, as in simulation: the gripper reading into the simulated finger angle
(``gripper.sim_angle_from_real``), depth nearer than the camera's range dropped, the centre crop, base pose and
odometry zero (the base stands still). It answers with the chunk's ``n_action_steps`` steps: absolute arm joint
targets [n, 6] and gripper closed [n] (bool).
"""

import argparse
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import wire  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy.model import FlowMatchingPolicy  # noqa: E402
from steve_il.robots import gripper as grip  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--ckpt", type=int, required=True)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--flow-steps", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


def prepare(policy: FlowMatchingPolicy, msg: dict, dev) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    cfg = policy.cfg
    rgb = torch.as_tensor(msg["rgb"], device=dev)  # [To, H, W, 3] uint8
    depth = torch.as_tensor(msg["depth_mm"].astype(np.int32), device=dev)  # [To, H, W]
    if cfg.min_depth_mm:
        depth = torch.where(depth < cfg.min_depth_mm, torch.zeros_like(depth), depth)
    rgb, depth = pdata.center_crop(rgb, cfg.crop, h_axis=-3), pdata.center_crop(depth, cfg.crop, h_axis=-2)
    images = pdata.image_tensor(rgb, depth)[None]  # [1, To, 4, h, w]
    arm_q = msg["arm_q"].astype(np.float32)  # [To, 6]
    finger = np.array([[grip.sim_angle_from_real(float(r))] for r in msg["gripper_reading"]], np.float32)
    zeros = np.zeros((len(arm_q), 3), np.float32)
    low = pdata.lowdim_obs(arm_q, finger, zeros, zeros)
    return images, torch.as_tensor(low, device=dev)[None], arm_q[-1]


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.run / f"ckpt_{args.ckpt:06d}.pt", map_location=dev, weights_only=True)
    policy = FlowMatchingPolicy.from_checkpoint(ckpt).to(dev).eval()
    cfg = policy.cfg
    if cfg.task != "pick_lift":
        raise SystemExit(f"{args.run}: a {cfg.task} policy")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    print(f"policy {args.run.name} step {args.ckpt}: crop {cfg.crop}, obs {cfg.obs_horizon}, executes "
          f"{cfg.n_action_steps} of {cfg.horizon}", flush=True)
    h, w = pdata.crop_hw(cfg.crop)  # warm-up (the first call takes ~1 s)
    policy.sample(torch.zeros(1, cfg.obs_horizon, 4, h, w, device=dev),
                  torch.zeros(1, cfg.obs_horizon, pdata.LOWDIM_DIM, device=dev), generator=gen)
    srv = socket.create_server(("127.0.0.1", args.port))
    while True:
        print(f"waiting on 127.0.0.1:{args.port}", flush=True)
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("bridge connected", flush=True)
        try:
            while True:
                msg = wire.recv(conn)
                t0 = time.perf_counter()
                images, low, q_last = prepare(policy, msg, dev)
                chunk = policy.sample(images, low, steps=args.flow_steps, generator=gen)[0].cpu().numpy()
                chunk = pdata.absolute(chunk, q_last)[: cfg.n_action_steps]
                wire.send(conn, arm=chunk[:, pdata.ARM].astype(np.float64),
                          closed=chunk[:, pdata.GRIPPER] > 0.5, ms=np.float64((time.perf_counter() - t0) * 1000))
        except ConnectionError:
            print("bridge disconnected", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
