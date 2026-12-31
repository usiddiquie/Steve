"""Serve a trained pick-lift or approach-pick policy to the real robot (``real/policy_bridge.py`` runs there and
connects).

    $PY scripts/serve_policy.py --run outputs/fm/pick_lift_v1 --ckpt 100000        # listens on 127.0.0.1:5555
    $PY scripts/serve_policy.py --run outputs/fm/approach_pick_v1 --ckpt 100000    # + Grounding DINO, SAM 2
    $PY scripts/serve_policy.py --run outputs/fm/approach_stack_v1 --ckpt 100000   # + the red cube's tracker
    ssh -R 5555:127.0.0.1:5555 steve ...                                            # the robot reaches it

No Isaac Sim.

approach_pick and approach_stack (``policy.serve``): messages with a ``kind``: ``reset`` (a new run; answered ``ready``), ``frame``
(every 10 Hz frame: ``index``, ``jpeg`` 640 x 480, ``depth_mm`` 128 x 96, ``arm_q``, ``gripper_reading``, ``odom``;
not answered), ``act`` (answered with the chunk: ``arm``, ``closed``, ``twist`` [m/s, m/s, rad/s], the frames and
masks it saw). approach_pick_side: every frame also has ``tower_jpeg``, the ZED 2i's stereo image; ``gap`` with such an
image is answered with the footprint's distance to the desk. Messages that wait are read together; the newest waiting frame is masked after each batch.

pick_lift: per request (``real/wire.py``) the bridge sends the last ``obs_horizon`` observations at 10 Hz: the
wrist camera's colour (uint8 RGB) and aligned depth (uint16 mm, 0 = none) already resized to the policy's camera
(``wrist_camera.D435I``, 128 x 96), the arm joints [rad] and the real gripper's reading [rad]. The server turns them
into what the policy was trained on, as in simulation: the gripper reading into the simulated finger angle
(``gripper.sim_angle_from_real``), depth nearer than the camera's range dropped, the centre crop, base pose and
odometry zero (the base stands still). It answers with the chunk's ``n_action_steps`` steps: absolute arm joint
targets [n, 6] and gripper closed [n] (bool).
"""

import argparse
import select
import socket
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import wire  # noqa: E402
from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy.serve import decode_jpeg  # noqa: E402
from steve_il.policy.model import FlowMatchingPolicy  # noqa: E402
from steve_il.robots import gripper as grip  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--ckpt", type=int, required=True)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--flow-steps", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--samples", type=int, default=1,
                    help="approach: chunks sampled per request; the one that carries on the last runs")
parser.add_argument("--cube-threshold", type=float, default=None,
                    help="Grounding DINO score the cube needs (default scene_masks.CUBE's); on the bright table of "
                    "2026-12-19 the cube scored 0.41-0.50 at 1 m, the background ~0.3")
parser.add_argument("--cube-prompt", default=None,
                    help="what the detector looks for as the cube in the wrist camera (default scene_masks.CUBE's); "
                    "2026-12-27, the wrist camera at a fixed exposure: 'a green and white cube.' 0.59 at 1 m and the "
                    "whole cube, 'a green cube.' 0.42 and at times only its green top")
parser.add_argument("--target-threshold", type=float, default=None,
                    help="approach_stack: the same for the red cube (default scene_masks.TARGET's); 2026-12-19: "
                    "0.42-0.48 at 1 m")
parser.add_argument("--table-z", type=float, default=0.717, help="[m] approach_pick_side: the table top in base_link")
parser.add_argument("--hold-back", type=float, default=0.0,
                    help="[m] every arm target this far back along the hand's axis; open_door on the real robot, 2026-12-31: the tips "
                    "7-9 mm from the door instead of 13, the handle's bar caught on the finger's wider part")
parser.add_argument("--box-stop", type=float, default=None,
                    help="[m] shelf_pick: the hand goes no further than this past the box's centre as measured before the run, and closes "
                    "there when the policy plans to (rollout.stop_at_box; the demonstrations: 0.008)")
parser.add_argument("--door-gap", type=float, default=0.0,
                    help="[m] open_door: the arm's targets are moved back where the fingertips would come closer than this to the door's face "
                    "as measured before the run (0: off); 2026-12-31: a real run went 15 mm past it, beside the door")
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


def serve_approach(conn: socket.socket, session) -> None:
    """approach_pick: until the bridge disconnects."""
    while True:
        batch = [wire.recv(conn)]
        while select.select([conn], [], [], 0)[0]:  # everything that waits (frames while the policy thought)
            batch.append(wire.recv(conn))
        for msg in batch:
            kind = str(msg["kind"])
            if kind == "reset":
                session.reset(msg.get("reference"))
                wire.send(conn, kind="ready")
                print("reset", flush=True)
            elif kind == "frame":
                session.add_frame(msg)
            elif kind == "gap":  # approach_pick_side, before a run: the start gap from one stereo frame
                m = session.tower.gap(decode_jpeg(msg["tower_jpeg"])[..., ::-1])
                wire.send(conn, kind="gap", ok=m["ok"], why=m.get("why", ""),
                          **{k: np.float64(m.get(k, np.nan)) for k in ("gap", "yaw", "dist")})
            elif kind == "where":  # open_door, shelf_pick, before a run: the box and the handle in base_link
                m = session.tower.where(decode_jpeg(msg["tower_jpeg"])[..., ::-1])
                session.measured(m)
                wire.send(conn, kind="where", **m)
            elif kind == "act":
                try:
                    ans = session.act()
                except Exception as e:  # the bridge stops the robot on an error answer
                    wire.send(conn, kind="error", message=f"{type(e).__name__}: {e}")
                    print(f"act failed: {e}\n{traceback.format_exc()}", flush=True)
                    continue
                wire.send(conn, kind="chunk", **ans)
                print(f"chunk from frames {ans['frames'].tolist()}: {float(ans['ms']):.0f} ms (mask "
                      f"{float(ans['mask_ms']):.0f} ms), cube {int(ans['cube_state'])} table {int(ans['table_state'])} "
                      f"red {int(ans['target_state'])}, "
                      f"twist {np.round(ans['twist'][0], 3).tolist()}, closed {ans['closed'].astype(int).tolist()}, "
                      f"{int(ans['skipped'])} frames skipped so far"
                      + (f"; tower: red {int(ans['tower_target_state'])}, cube {int(ans['tower_cube_state'])} table {int(ans['tower_table_state'])}, gap "
                         f"{float(ans['tower_gap']):.2f} m" if "tower_gap" in ans else ""), flush=True)
            else:
                raise ValueError(f"unknown message kind {kind!r}")
        session.mask_newest()


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.run / f"ckpt_{args.ckpt:06d}.pt", map_location=dev, weights_only=True)
    policy = FlowMatchingPolicy.from_checkpoint(ckpt).to(dev).eval()
    cfg = policy.cfg
    if cfg.task not in ("pick_lift", "approach_pick", "approach_pick_side", "approach_stack", "open_door", "shelf_pick", "close_door",
                        "cabinet_full"):
        raise SystemExit(f"{args.run}: a {cfg.task} policy")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    print(f"policy {args.run.name} step {args.ckpt}: {cfg.task}, {cfg.image_mode}, crop {cfg.crop}, obs "
          f"{cfg.obs_horizon}, executes {cfg.n_action_steps} of {cfg.horizon}", flush=True)
    h, w = pdata.crop_hw(cfg.crop)  # warm-up (the first call takes ~1 s)
    blank = torch.zeros(1, cfg.obs_horizon, pdata.IMAGE_MODES[cfg.image_mode], h, w, device=dev)
    if cfg.image_mode in pdata.TWO_CAMERAS:
        blank = (blank, torch.zeros(1, cfg.obs_horizon, 3, *pdata.crop_hw(cfg.crop_tower), device=dev))
    policy.sample(blank,
                  torch.zeros(1, cfg.obs_horizon, policy.lowdim_dim, device=dev), generator=gen)
    session = None
    if cfg.image_mode == "masks_cabinet":
        import dataclasses

        from steve_il.perception.scene_masks import BOX, HANDLE, SceneMasker
        from steve_il.perception.tower_view import CabinetView
        from steve_il.policy.serve import ApproachSession
        from steve_il.robots import tower_camera as tcam

        over = {k: v for k, v in (("prompt", args.cube_prompt), ("box_threshold", args.cube_threshold)) if v is not None}
        masker = SceneMasker.load(str(dev), cube=dataclasses.replace(BOX, **over), table=None, target=HANDLE)
        tower = CabinetView.load(masker.detector, masker.segmenter, cabinet=bool(cfg.cabinet_depth),
                                 full=cfg.task in tcam.WIDE_TASKS)
        for _ in range(3):  # the first depth images are slow
            tower.stereo(*tower.rectifier(np.zeros((720, 2560, 3), np.uint8)))
        session = ApproachSession(policy, masker, dev, generator=gen, flow_steps=args.flow_steps, samples=args.samples, hold_back=args.hold_back, door_gap=args.door_gap, box_stop=args.box_stop,
                                  tower=tower)
        print("Grounding DINO + SAM 2 loaded: box and red handle, both cameras", flush=True)
    elif cfg.task in ("approach_pick", "approach_pick_side", "approach_stack"):
        import dataclasses

        from steve_il.perception.scene_masks import CUBE, TARGET, SceneMasker
        from steve_il.policy.serve import ApproachSession

        cube = CUBE if args.cube_threshold is None else dataclasses.replace(CUBE, box_threshold=args.cube_threshold)
        if args.cube_prompt is not None:
            cube = dataclasses.replace(cube, prompt=args.cube_prompt)
        print(f"cube: {cube.prompt!r}, score >= {cube.box_threshold}", flush=True)
        target = None
        if cfg.image_mode == "masks_target":
            target = TARGET if args.target_threshold is None else dataclasses.replace(TARGET,
                                                                                       box_threshold=args.target_threshold)
            print(f"red cube: {target.prompt!r}, score >= {target.box_threshold}", flush=True)
        masker = SceneMasker.load(str(dev), cube=cube, target=target)
        tower = None
        if cfg.image_mode == "masks_two":
            from steve_il.perception.tower_view import TowerView

            tower = TowerView.load(masker.detector, masker.segmenter, args.table_z)
            for _ in range(3):  # the first depth images are slow
                tower.gap(np.zeros((720, 2560, 3), np.uint8))
        session = ApproachSession(policy, masker, dev, generator=gen, flow_steps=args.flow_steps, samples=args.samples, hold_back=args.hold_back, door_gap=args.door_gap, box_stop=args.box_stop,
                                  tower=tower)
        print("Grounding DINO + SAM 2 loaded", flush=True)
    srv = socket.create_server(("127.0.0.1", args.port))
    while True:
        print(f"waiting on 127.0.0.1:{args.port}", flush=True)
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("bridge connected", flush=True)
        try:
            if session is not None:
                serve_approach(conn, session)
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
