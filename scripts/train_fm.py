"""Train the flow-matching policy on the rendered expert dataset (``policy.data``, ``policy.model``).

    python scripts/train_fm.py                                   # data/pick_place_v1 -> outputs/fm/<time>/
    python scripts/train_fm.py --steps 2000 --name smoke         # a short run

No Isaac Sim. The whole dataset sits on the GPU if it fits (``ChunkDataset``; ~24 MB per episode), else in RAM,
whole frames are gathered there in a background thread and cropped on the GPU; random samples, random 116 x 116
crops. A few episodes are held out (``--val-episodes``, chosen by seed) for validation: the
flow-matching loss and the error of sampled action chunks (EMA weights, over the executed steps: base twist MAE
in the env's normalised units, arm target MAE relative to the observed joints, gripper open / closed accuracy), the same on as many training samples, to see over-fitting. Checkpoints (EMA weights,
normalisers, config) every ``--save-every`` steps and at the end; which one is best is decided by closed-loop
success in the env (eval), not by these numbers. Logs: stdout, ``train.csv`` and TensorBoard in the run directory.
"""

import argparse
import copy
import csv
import json
import math
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il.policy import data as pdata  # noqa: E402
from steve_il.policy.model import FlowMatchingPolicy, PolicyConfig  # noqa: E402
from steve_il.robots import tower_camera as tcam  # noqa: E402
from steve_il.robots import wrist_camera as wcam  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--data", type=Path, default=ROOT / "data" / "pick_place_v1")
parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "fm")
parser.add_argument("--name", default=None, help="run directory name (default: date and time)")
parser.add_argument("--steps", type=int, default=100_000)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight-decay", type=float, default=1e-6)
parser.add_argument("--warmup", type=int, default=500)
parser.add_argument("--ema-power", type=float, default=0.75, help="EMA decay 1 - (1 + step)^-power, at most 0.9999")
parser.add_argument("--val-episodes", type=int, default=5)
parser.add_argument("--val-every", type=int, default=2000)
parser.add_argument("--save-every", type=int, default=10_000)
parser.add_argument("--log-every", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", action="store_true",
                    help="continue the run --name: from its resume.pt (full state), else its last ckpt_*.pt (weights "
                         "only: fresh optimizer, warm-up again, the schedule continues from that step)")
parser.add_argument("--crop", type=int, nargs="+", default=None,
                    help="random crop: one int (square) or H W; default 116 (128 x 128 images), 88 116 (128 x 96)")
parser.add_argument("--jitter", action=argparse.BooleanOptionalAction, default=None,
                    help="random brightness / contrast / white balance; default on for pick_lift (the real camera)")
parser.add_argument("--reference", action="store_true",
                    help="open_door, shelf_pick: tell the policy where the handle / the box was at the start (data.REFERENCE)")
parser.add_argument("--cabinet-depth", action="store_true",
                    help="open_door, shelf_pick: the tower camera's depth of the whole cabinet (render_dataset.py --cabinet-mask)")
parser.add_argument("--joints-only", action="store_true", help="the state is the arm joints and the gripper, nothing of the base")
parser.add_argument("--view-warp", type=float, default=1.0,
                    help="--cabinet-depth: how much of the wrist picture's random distortion (policy.data.view_warp); 0: none")
parser.add_argument("--device", default="cuda")
parser.add_argument("--data-device", default=None,
                    help="where the dataset lives (default: --device if it fits, ~24 MB per episode, else cpu)")
args = parser.parse_args()


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    return out + ("-dirty" if dirty else "")


class Prefetcher:
    """Batches made by ``make`` in a background thread (the CPU gathers the next ones while the GPU trains)."""

    def __init__(self, make, depth: int = 4):
        self._q: queue.Queue = queue.Queue(maxsize=depth)
        self._make = make
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self._q.put(self._make())

    def __call__(self):
        return self._q.get()


def data_device(n_episodes: int) -> str:
    """The GPU if the images fit in 60 % of it (~24 MB per episode), else the CPU."""
    if args.device == "cpu" or n_episodes * 24e6 > 0.6 * torch.cuda.get_device_properties(args.device).total_memory:
        return "cpu"
    return args.device


def split(paths: list[Path], n_val: int, seed: int) -> tuple[list[Path], list[Path]]:
    order = np.random.default_rng(seed).permutation(len(paths))
    val = sorted(paths[i] for i in order[:n_val])
    return [p for p in paths if p not in val], val


@torch.no_grad()
def evaluate(policy: FlowMatchingPolicy, data: pdata.ChunkDataset, idx: torch.Tensor, crop: int,
             device: torch.device) -> dict:
    """Flow-matching loss and sampled-chunk errors on the samples ``idx`` (centre crop, fixed noise)."""
    policy.eval()
    g = torch.Generator(device=device).manual_seed(0)
    torch.manual_seed(0)
    losses, base, arm, grip = [], [], [], []
    K = policy.cfg.n_action_steps
    for chunk in idx.split(256):
        b = data.batch(chunk, crop, random_crop=False, device=device, crop_tower=policy.cfg.crop_tower)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b.lowdim.is_cuda):
            losses.append(policy.loss(b.images, b.lowdim, b.action).item() * len(chunk))
            pred = policy.sample(b.images, b.lowdim, generator=g)
        err = (pred - b.action)[:, :K]
        base.append(err[..., pdata.BASE].abs().mean(dim=(1, 2)))
        arm.append(err[..., pdata.ARM].abs().mean(dim=(1, 2)))
        grip.append(((pred[:, :K, pdata.GRIPPER] > 0.5) == (b.action[:, :K, pdata.GRIPPER] > 0.5)).float().mean(1))
    policy.train()
    return {"fm_loss": sum(losses) / len(idx), "base_twist_mae": torch.cat(base).mean().item(),
            "arm_mae_deg": math.degrees(torch.cat(arm).mean().item()), "grip_acc": torch.cat(grip).mean().item()}


def main() -> int:
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    two = json.loads((args.data / "meta.json").read_text()).get("task") in ("approach_pick_side", "open_door", "shelf_pick", "close_door", "cabinet_full")  # packed, unpacked by the CPU
    data_dev = torch.device(args.data_device or ("cpu" if two else None) or data_device(len(list((args.data / "episodes").glob("seed_*.h5")))))
    torch.backends.cudnn.benchmark = True
    paths = sorted((args.data / "episodes").glob("seed_*.h5"))
    train_paths, val_paths = split(paths, args.val_episodes, args.seed)
    run = args.out / (args.name or datetime.now().strftime("%Y%m%d_%H%M%S"))
    run.mkdir(parents=True, exist_ok=args.resume)
    task = json.loads((args.data / "meta.json").read_text()).get("task", "pick_place")
    d435i = task in ("pick_lift", "approach_pick", "approach_pick_side", "approach_stack", "open_door", "shelf_pick", "close_door", "cabinet_full")  # the real camera (128 x 96)
    crop = args.crop or ([88, 116] if d435i else [116])
    cfg = PolicyConfig(crop=crop[0] if len(crop) == 1 else tuple(crop),
                       color_jitter=args.jitter if args.jitter is not None else d435i,
                       min_depth_mm=round(wcam.D435I.min_depth * 1000) if d435i else 0, task=task,
                       image_mode={"approach_pick": "masks", "approach_stack": "masks_target",
                                   "approach_pick_side": "masks_two", "open_door": "masks_cabinet",
                                   "shelf_pick": "masks_cabinet", "close_door": "masks_cabinet", "cabinet_full": "masks_cabinet"}.get(task, "rgbd"),
                       crop_tower=(132, 236) if two else None, reference=args.reference,
                       cabinet_depth=pdata.FULL_DEPTH if args.cabinet_depth and task in tcam.WIDE_TASKS else args.cabinet_depth,
                       joints_only=args.joints_only)

    t0 = time.perf_counter()
    train = pdata.ChunkDataset(train_paths, data_dev, cfg.obs_horizon, cfg.horizon, cfg.min_depth_mm, cfg.image_mode,
                               reference=task if cfg.reference else None, cabinet_depth=cfg.cabinet_depth,
                               joints_only=cfg.joints_only, tower_cam=tcam.cabinet_camera(task), view_warp=args.view_warp)
    val = pdata.ChunkDataset(val_paths, data_dev, cfg.obs_horizon, cfg.horizon, cfg.min_depth_mm, cfg.image_mode,
                               reference=task if cfg.reference else None, cabinet_depth=cfg.cabinet_depth,
                               joints_only=cfg.joints_only, tower_cam=tcam.cabinet_camera(task))
    print(f"data: {len(train_paths)} train episodes ({len(train)} steps), {len(val_paths)} val ({len(val)} steps); "
          f"loaded to {data_dev} in {time.perf_counter() - t0:.0f} s", flush=True)

    policy = FlowMatchingPolicy(cfg)
    policy.lowdim_norm.fit(train.lowdim, "std")
    policy.action_norm.fit(train.relative_actions(), "minmax")
    policy.to(dev)
    ema = copy.deepcopy(policy).eval().requires_grad_(False)
    first, resume_state = 1, None
    if args.resume:
        if (run / "resume.pt").exists():
            resume_state = torch.load(run / "resume.pt", map_location=dev, weights_only=True)
            policy.load_state_dict(resume_state["policy"])
            ema.load_state_dict(resume_state["ema"])
            first = resume_state["step"] + 1
        else:
            last = sorted(run.glob("ckpt_*.pt"))[-1]
            ck = torch.load(last, map_location=dev, weights_only=True)
            policy.load_state_dict(ck["state_dict"])
            ema.load_state_dict(ck["state_dict"])
            first = ck["step"] + 1
        print(f"resuming at step {first} ({'full state' if resume_state else 'weights only'})", flush=True)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"policy: {n_params / 1e6:.1f} M parameters (encoder {sum(p.numel() for p in policy.encoder.parameters()) / 1e6:.1f} M)",
          flush=True)
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "commit": git_commit(), "config": cfg.to_dict(),
            "train_episodes": [p.name for p in train_paths], "val_episodes": [p.name for p in val_paths],
            "dataset_meta": json.loads((args.data / "meta.json").read_text()),
            "action_scale": policy.action_norm.scale.tolist(), "action_offset": policy.action_norm.offset.tolist()}
    if not args.resume:
        (run / "run.json").write_text(json.dumps(meta, indent=1))

    decay, no_decay = [], []
    for name, p in policy.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in name else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.95, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    from torch.utils.tensorboard import SummaryWriter

    tb = SummaryWriter(run)
    log = open(run / "train.csv", "a" if args.resume else "w", newline="")
    log_w = csv.writer(log)
    if not args.resume:
        log_w.writerow(["step", "split", "fm_loss", "base_twist_mae", "arm_mae_deg", "grip_acc"])
    gen = torch.Generator(device=data_dev).manual_seed(args.seed + first - 1)
    if resume_state is not None:
        opt.load_state_dict(resume_state["opt"])
        sched.load_state_dict(resume_state["sched"])
    elif first > 1:  # weights only: the schedule where the run was, warmed up again (the optimizer's moments are new)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
            1 + math.cos(math.pi * min(s + first - 1, args.steps) / args.steps)))
    val_idx = torch.arange(len(val), device=data_dev)
    train_probe = torch.randperm(len(train), generator=torch.Generator().manual_seed(1))[: len(val)].to(data_dev)

    def save(step: int, metrics: dict) -> None:
        ckpt = ema.checkpoint() | {"step": step, "metrics": metrics}
        torch.save(ckpt, run / f"ckpt_{step:06d}.pt")

    def make_batch() -> pdata.Batch:
        idx = torch.randint(0, len(train), (args.batch,), device=data_dev, generator=gen)
        return train.batch(idx, cfg.crop, random_crop=True, generator=gen, device=dev, jitter=cfg.color_jitter,
                           crop_tower=cfg.crop_tower)

    next_batch = Prefetcher(make_batch) if data_dev != dev else make_batch
    start, running, metrics = time.perf_counter(), 0.0, {}
    for step in range(first, args.steps + 1):
        b = next_batch()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = policy.loss(b.images, b.lowdim, b.action)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        sched.step()
        d = min(0.9999, 1 - (1 + step) ** -args.ema_power)
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), policy.parameters()):
                pe.lerp_(p, 1 - d)
            for be, bp in zip(ema.buffers(), policy.buffers()):
                be.copy_(bp)
        running += loss.item() if step % 10 == 0 else 0.0  # .item() syncs: sample the loss every 10 steps
        if step % args.log_every == 0:
            mean = running / (args.log_every / 10)
            running = 0.0
            rate = (step - first + 1) / (time.perf_counter() - start)
            eta = (args.steps - step) / rate / 60
            print(f"step {step:6d}  loss {mean:.4f}  grad {grad_norm.item():.2f}  lr {sched.get_last_lr()[0]:.2e}  "
                  f"{rate:.1f} steps/s  ~{eta:.0f} min left", flush=True)
            tb.add_scalar("train/loss", mean, step)
            tb.add_scalar("train/lr", sched.get_last_lr()[0], step)
        if step % args.val_every == 0 or step == args.steps:
            metrics = {}
            for split_name, ds_, ix in (("val", val, val_idx), ("train", train, train_probe)):
                m = evaluate(ema, ds_, ix, cfg.crop, dev)
                metrics[split_name] = m
                log_w.writerow([step, split_name, *(f"{m[k]:.5f}" for k in ("fm_loss", "base_twist_mae", "arm_mae_deg",
                                                                              "grip_acc"))])
                for k, v in m.items():
                    tb.add_scalar(f"{split_name}/{k}", v, step)
            log.flush()
            v, t = metrics["val"], metrics["train"]
            print(f"  [eval {step}] val: fm {v['fm_loss']:.4f}, base twist MAE {v['base_twist_mae']:.3f}, arm MAE "
                  f"{v['arm_mae_deg']:.2f} deg, grip acc {v['grip_acc']:.3f} | train: fm {t['fm_loss']:.4f}, base "
                  f"{t['base_twist_mae']:.3f}, arm {t['arm_mae_deg']:.2f} deg, grip {t['grip_acc']:.3f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save(step, metrics)  # the metrics of the last validation
        if step % args.val_every == 0 or step % args.save_every == 0:  # everything to continue after a crash
            state = {"policy": policy.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                     "sched": sched.state_dict(), "step": step}
            torch.save(state, run / "resume.tmp")
            (run / "resume.tmp").replace(run / "resume.pt")
            if step % args.save_every == 0:  # and a copy kept with every checkpoint (resume.pt is overwritten)
                torch.save(state, run / f"state_{step:06d}.tmp")
                (run / f"state_{step:06d}.tmp").replace(run / f"state_{step:06d}.pt")

    wall = time.perf_counter() - start
    print(f"done: {args.steps} steps in {wall / 60:.1f} min; checkpoints in {run}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
