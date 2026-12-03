"""Training data for the flow-matching policy, from the rendered expert dataset (``collect.dataset``).

The policy runs at 10 Hz: step ``j`` of an episode is recorded row ``3j`` (``RENDER_PERIOD``), the row its wrist
image was rendered in. Per step:

* observation: the wrist RGB-D image and the low-dimensional state ``LOWDIM``: arm joints (6), gripper joint (1),
  base pose in the room ``x, y, sin yaw, cos yaw`` (4; localisation), base odometry twist (3), all of
  ``obs/policy`` (what the real robot has, no privileged state);
* action (``ACTION_DIM`` = 10): base twist, normalised as the env takes it, the mean of the three rows of the step;
  arm joint targets, the expert's at the step's last row (where the arm should be when the next step starts);
  gripper, 1 closed (the expert commands any closing) or 0 open.

A training sample at step ``j``: observations of steps ``j - OBS_HORIZON + 1 .. j`` (the first repeated at the
start) and the actions of steps ``j .. j + HORIZON - 1`` (the last repeated past the end); arm targets relative to
the arm joints observed at step ``j``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from steve_il.collect import dataset as ds
from steve_il.robots import wrist_camera as wcam

OBS_HORIZON = 2  # observation steps the policy sees
HORIZON = 16  # action steps it predicts
N_ACTION_STEPS = 8  # of which it executes (eval)
POLICY_DT = ds.RENDER_PERIOD / 30.0  # [s]
LOWDIM = ("arm_q", 6), ("gripper", 1), ("base_xy", 2), ("base_yaw_sin_cos", 2), ("odom_twist", 3)
LOWDIM_DIM = sum(d for _, d in LOWDIM)
BASE, ARM, GRIPPER = slice(0, 3), slice(3, 9), 9
ACTION_DIM = 10


def lowdim_obs(arm_q, gripper, base_pose, odom) -> np.ndarray:
    """[..., LOWDIM_DIM] from the ``obs/policy`` terms (base pose ``x, y, yaw``)."""
    base_pose = np.asarray(base_pose, dtype=np.float32)
    yaw = base_pose[..., 2:3]
    return np.concatenate([np.asarray(arm_q, np.float32), np.asarray(gripper, np.float32), base_pose[..., :2],
                           np.sin(yaw), np.cos(yaw), np.asarray(odom, np.float32)], axis=-1).astype(np.float32)


def episode_steps(e: dict) -> dict[str, np.ndarray]:
    """One episode (``dataset.read_episode``) at 10 Hz: ``rgb`` [T, H, W, 3] uint8, ``depth_mm`` [T, H, W] uint16,
    ``lowdim`` [T, LOWDIM_DIM], ``arm_q`` [T, 6], ``action`` [T, ACTION_DIM] (arm targets absolute)."""
    rows = e["render/rows"].astype(int)
    n = len(e["t"])
    p = ds.RENDER_PERIOD
    if not np.array_equal(rows, ds.render_rows(n, p)):
        raise ValueError("render rows are not every RENDER_PERIOD-th row")
    act = e["action"]
    pad = (-n) % p  # the last step may have fewer rows: repeat the last row
    act_p = np.concatenate([act, np.repeat(act[-1:], pad, axis=0)]) if pad else act
    target_p = np.concatenate([e["expert/arm_target"], np.repeat(e["expert/arm_target"][-1:], pad, axis=0)])
    grip_p = np.concatenate([e["expert/grip"], np.repeat(e["expert/grip"][-1:], pad, axis=0)])
    T = len(rows)
    action = np.zeros((T, ACTION_DIM), np.float32)
    action[:, BASE] = act_p[:, :3].reshape(T, p, 3).mean(axis=1)
    action[:, ARM] = target_p.reshape(T, p, 6)[:, -1]
    action[:, GRIPPER] = (grip_p.reshape(T, p).max(axis=1) > 1e-3).astype(np.float32)
    obs = {k: e[f"obs/policy/{k}"][rows] for k in ("arm_joint_pos", "gripper_pos", "base_pose", "base_odom_vel")}
    return dict(rgb=e["render/wrist_rgb"], depth_mm=e["render/wrist_depth_mm"], arm_q=obs["arm_joint_pos"],
                lowdim=lowdim_obs(obs["arm_joint_pos"], obs["gripper_pos"], obs["base_pose"], obs["base_odom_vel"]),
                action=action)


def chunk_indices(T: int, obs_horizon: int = OBS_HORIZON, horizon: int = HORIZON) -> tuple[np.ndarray, np.ndarray]:
    """For every step ``j`` of an episode of ``T`` steps: the steps of its observations [T, obs_horizon] and actions
    [T, horizon], clamped to the episode."""
    j = np.arange(T)[:, None]
    obs = np.clip(j + np.arange(-obs_horizon + 1, 1)[None], 0, T - 1)
    act = np.clip(j + np.arange(horizon)[None], 0, T - 1)
    return obs, act


def relative(action: np.ndarray | torch.Tensor, arm_q):
    """Actions [..., H, ACTION_DIM] with absolute arm targets -> relative to ``arm_q`` [..., 6] (and back with
    ``absolute``)."""
    out = action.clone() if isinstance(action, torch.Tensor) else np.array(action, copy=True)
    out[..., ARM] = out[..., ARM] - arm_q[..., None, :]
    return out


def absolute(action, arm_q):
    out = action.clone() if isinstance(action, torch.Tensor) else np.array(action, copy=True)
    out[..., ARM] = out[..., ARM] + arm_q[..., None, :]
    return out


def depth_mm_tensor(depth_m: torch.Tensor) -> torch.Tensor:
    """A live camera's depth [m] -> int32 mm as the dataset stores it (``dataset.depth_to_mm``: rounded, no hit 0)."""
    ok = torch.isfinite(depth_m) & (depth_m > 0)
    mm = torch.round(torch.nan_to_num(depth_m.double(), nan=0.0, posinf=0.0) * 1000.0).clamp(1, 65534)  # as numpy
    return torch.where(ok, mm, torch.zeros_like(mm)).to(torch.int32)


def image_tensor(rgb: torch.Tensor, depth_mm: torch.Tensor) -> torch.Tensor:
    """uint8 RGB [..., H, W, 3] and uint16 depth [..., H, W] (as int32: torch has no uint16 arithmetic) -> float
    [..., 4, H, W] in [-1, 1]; depth clipped to ``DEPTH_MAX``, no hit = far."""
    d = depth_mm.float() / 1000.0
    d = torch.where(d <= 0, torch.full_like(d, wcam.DEPTH_MAX), d).clamp(0, wcam.DEPTH_MAX) / wcam.DEPTH_MAX
    x = torch.cat([rgb.float() / 255.0, d[..., None]], dim=-1)
    return (x * 2 - 1).movedim(-1, -3)


class Normalizer(torch.nn.Module):
    """Per-dimension affine map to roughly [-1, 1]: ``mode`` "minmax" (actions) or "std" (observations)."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("offset", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))

    def fit(self, x: torch.Tensor, mode: str) -> Normalizer:
        x = x.reshape(-1, x.shape[-1]).float()
        if mode == "minmax":
            lo, hi = x.min(0).values, x.max(0).values
            self.offset.copy_((hi + lo) / 2)
            self.scale.copy_(((hi - lo) / 2).clamp_min(1e-3))
        elif mode == "std":
            self.offset.copy_(x.mean(0))
            self.scale.copy_(x.std(0).clamp_min(1e-3))
        else:
            raise ValueError(mode)
        return self

    def forward(self, x):
        return (x - self.offset) / self.scale

    def inverse(self, x):
        return x * self.scale + self.offset


@dataclass
class Batch:
    images: torch.Tensor  # [B, To, 4, h, w] float
    lowdim: torch.Tensor  # [B, To, LOWDIM_DIM]
    action: torch.Tensor  # [B, H, ACTION_DIM], arm relative


class ChunkDataset:
    """All steps of the given episode files, in memory on ``device``: RGB uint8, depth in mm as int16 (torch has no
    uint16 arithmetic; the camera sees no further than 32 m), widened per batch. ``batch`` assembles samples there,
    so training needs no data loader (100 episodes: ~2.4 GB)."""

    def __init__(self, paths: list[Path], device: str | torch.device = "cpu", obs_horizon: int = OBS_HORIZON,
                 horizon: int = HORIZON):
        self.paths = [Path(p) for p in paths]
        self.device = torch.device(device)
        lengths = [self._length(p) for p in self.paths]
        n = self.n_steps = sum(lengths)
        H, W = wcam.HEIGHT, wcam.WIDTH
        dev = self.device
        # filled episode by episode: loading never holds the images twice
        self.rgb = torch.empty((n, H, W, 3), dtype=torch.uint8, device=dev)
        self.depth = torch.empty((n, H, W), dtype=torch.int16, device=dev)
        self.lowdim = torch.empty((n, LOWDIM_DIM), device=dev)
        self.arm_q = torch.empty((n, 6), device=dev)
        self.action = torch.empty((n, ACTION_DIM), device=dev)
        self.obs_idx = torch.empty((n, obs_horizon), dtype=torch.long, device=dev)
        self.act_idx = torch.empty((n, horizon), dtype=torch.long, device=dev)
        self.episode = torch.empty(n, dtype=torch.long, device=dev)
        start = 0
        for k, (p, T) in enumerate(zip(self.paths, lengths)):
            s = episode_steps(ds.read_episode(p))
            if len(s["action"]) != T:
                raise ValueError(f"{p}: {len(s['action'])} steps, expected {T}")
            if s["depth_mm"].max() > 32767:  # stored as int16 (torch has no uint16 arithmetic)
                raise ValueError(f"{p}: depth beyond 32.767 m does not fit int16")
            o, a = chunk_indices(T, obs_horizon, horizon)
            sl = slice(start, start + T)
            self.rgb[sl] = torch.from_numpy(s["rgb"])
            self.depth[sl] = torch.from_numpy(s["depth_mm"].astype(np.int16))
            self.lowdim[sl] = torch.from_numpy(s["lowdim"])
            self.arm_q[sl] = torch.from_numpy(s["arm_q"])
            self.action[sl] = torch.from_numpy(s["action"])
            self.obs_idx[sl] = torch.from_numpy(o + start)
            self.act_idx[sl] = torch.from_numpy(a + start)
            self.episode[sl] = k
            start += T

    @staticmethod
    def _length(path: Path) -> int:
        import h5py

        with h5py.File(path, "r") as f:
            return int(f["render/rows"].shape[0])

    def __len__(self) -> int:
        return self.n_steps

    def relative_actions(self, idx: torch.Tensor | None = None) -> torch.Tensor:
        """Action chunks of the samples ``idx`` (all by default) [N, H, ACTION_DIM], arm relative."""
        idx = torch.arange(self.n_steps, device=self.device) if idx is None else idx
        return relative(self.action[self.act_idx[idx]], self.arm_q[idx])

    def batch(self, idx: torch.Tensor, crop: int, random_crop: bool, generator: torch.Generator | None = None,
              device: str | torch.device | None = None) -> Batch:
        """Samples ``idx`` (steps): images cropped to ``crop`` x ``crop`` (random offset per sample, the same for its
        observation steps; else centred). Gathered where the data is, then moved to ``device`` (default: there) as
        uint8 / int16 and only there turned into floats."""
        idx = idx.to(self.device)
        o = self.obs_idx[idx]  # [B, To]
        B, To = o.shape
        out = torch.device(device) if device is not None else self.device
        # whole frames where the data is (a row gather, fast on the CPU too), then everything else on ``out``
        rgb, depth = self.rgb[o.flatten()], self.depth[o.flatten()]
        lowdim, action = self.lowdim[o], self.relative_actions(idx)
        if out != self.device:
            pin = self.device.type == "cpu" and out.type == "cuda"
            rgb, depth, lowdim, action = (
                (x.pin_memory() if pin else x).to(out, non_blocking=pin) for x in (rgb, depth, lowdim, action))
        H, W = rgb.shape[1:3]
        if random_crop:
            oy = torch.randint(0, H - crop + 1, (B,), device=self.device, generator=generator).to(out)
            ox = torch.randint(0, W - crop + 1, (B,), device=self.device, generator=generator).to(out)
        else:
            oy = torch.full((B,), (H - crop) // 2, device=out)
            ox = torch.full((B,), (W - crop) // 2, device=out)
        r = torch.arange(crop, device=out)
        rows = (oy[:, None] + r)[:, None, :, None]  # [B, 1, crop, 1]
        cols = (ox[:, None] + r)[:, None, None, :]  # [B, 1, 1, crop]
        frames = torch.arange(B * To, device=out).reshape(B, To)[:, :, None, None]
        rgb = rgb[frames, rows, cols]  # [B, To, crop, crop, 3]
        depth = depth[frames, rows, cols]
        return Batch(image_tensor(rgb, depth.to(torch.int32)), lowdim, action)
