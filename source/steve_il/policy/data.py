"""Training data for the flow-matching policy, from the rendered expert dataset (``collect.dataset``).

The policy runs at 10 Hz: step ``j`` of an episode is recorded row ``3j`` (``RENDER_PERIOD``), the row its wrist
image was rendered in. Per step:

* observation: the wrist image and the low-dimensional state ``LOWDIM``: arm joints (6), gripper joint (1),
  base pose in the room ``x, y, sin yaw, cos yaw`` (4; localisation), base odometry twist (3), all of
  ``obs/policy`` (what the real robot has, no privileged state);
* action (``ACTION_DIM`` = 10): base twist, normalised as the env takes it, the mean of the three rows of the step;
  arm joint targets, the expert's at the step's last row (where the arm should be when the next step starts);
  gripper, 1 closed (the expert commands any closing) or 0 open.

The wrist image, by ``image_mode``: ``rgbd`` (pick_place, pick_lift): RGB and depth, 4 channels (``image_tensor``);
``masks`` (approach_pick): the cube's mask, the table's mask and the depth inside those masks only, 3 channels
(``mask_image_tensor``), from the renderer's true masks (``render/wrist_mask``) in training, made to look like
Grounding DINO + SAM 2's (``mask_noise``), and from those on the real robot. ``masks_target`` (approach_stack): the
same with the red cube's mask as well (cube, target, table, depth: 4 channels). ``masks_two`` (approach_pick_side): the
``masks`` channels of both cameras, every step, the wrist's 96 x 128 and the tower's 144 x 256 (``Batch.images`` is the
pair); a camera that does not see the cube has an empty cube mask, and in training one camera is now and then blank
(``WRIST_BLANK_P``, ``TOWER_BLANK_P``), so that the policy learns to use either. ``masks_cabinet`` (open_door, shelf_pick):
both cameras every step as ``masks_two``, the channels the box's mask, the red handle's mask and the depth inside them.
With ``PolicyConfig.cabinet_depth`` the tower camera's depth is that of the whole cabinet (``dataset.TOWER_CABINET``: the
rest of it labelled ``MASK_TABLE``), scaled to ``CABINET_DEPTH``: how far the door is open can be seen; with
``PolicyConfig.joints_only`` the low-dimensional state is only the arm joints and the gripper (``JOINTS_DIM``).

A training sample at step ``j``: observations of steps ``j - OBS_HORIZON + 1 .. j`` (the first repeated at the
start) and the actions of steps ``j .. j + HORIZON - 1`` (the last repeated past the end); arm targets relative to
the arm joints observed at step ``j``.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from steve_il.collect import dataset as ds
from steve_il.robots import tower_camera as tcam
from steve_il.robots import wrist_camera as wcam

OBS_HORIZON = 2  # observation steps the policy sees
HORIZON = 16  # action steps it predicts
N_ACTION_STEPS = 8  # of which it executes (eval)
POLICY_DT = ds.RENDER_PERIOD / 30.0  # [s]
LOWDIM = ("arm_q", 6), ("gripper", 1), ("base_xy", 2), ("base_yaw_sin_cos", 2), ("odom_twist", 3)
LOWDIM_DIM = sum(d for _, d in LOWDIM)
JOINTS_DIM = 7  # LOWDIM's first: arm_q, gripper (``PolicyConfig.joints_only``)
REFERENCE = 3  # open_door, shelf_pick (``PolicyConfig.reference``): after LOWDIM, ``cabinet_scene.reference``, the same all episode
REFERENCE_NOISE = (0.008, 0.008, 0.01)  # [m], [m], [rad] (standard deviation): measured from the tower camera's picture
BASE, ARM, GRIPPER = slice(0, 3), slice(3, 9), 9
ACTION_DIM = 10


def lowdim_dim(reference=False, joints_only: bool = False) -> int:
    return (JOINTS_DIM if joints_only else LOWDIM_DIM) + (REFERENCE if reference else 0)


def lowdim_obs(arm_q, gripper, base_pose, odom) -> np.ndarray:
    """[..., LOWDIM_DIM] from the ``obs/policy`` terms (base pose ``x, y, yaw``)."""
    base_pose = np.asarray(base_pose, dtype=np.float32)
    yaw = base_pose[..., 2:3]
    return np.concatenate([np.asarray(arm_q, np.float32), np.asarray(gripper, np.float32), base_pose[..., :2],
                           np.sin(yaw), np.cos(yaw), np.asarray(odom, np.float32)], axis=-1).astype(np.float32)


IMAGE_MODES = {"rgbd": 4, "masks": 3, "masks_target": 4, "masks_two": 3, "masks_cabinet": 3}  # image mode -> channels (per camera)
MASK_MODES = ("masks", "masks_target", "masks_two", "masks_cabinet")
TWO_CAMERAS = ("masks_two", "masks_cabinet")


def episode_steps(e: dict) -> dict[str, np.ndarray]:
    """One episode (``dataset.read_episode``) at 10 Hz: ``rgb`` [T, H, W, 3] uint8, ``depth_mm`` [T, H, W] uint16,
    ``mask`` [T, H, W] uint8 labels (None if not rendered), ``lowdim`` [T, LOWDIM_DIM], ``arm_q`` [T, 6], ``action``
    [T, ACTION_DIM] (arm targets absolute)."""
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
    # tasks with a fixed base (pick_lift) record no base pose or odometry: constant zeros (the base never moves)
    obs = {k: e[f"obs/policy/{k}"][rows] if f"obs/policy/{k}" in e else np.zeros((len(rows), 3), np.float32)
           for k in ("arm_joint_pos", "gripper_pos", "base_pose", "base_odom_vel")}
    return dict(tower_mask=e.get(f"render/{ds.TOWER_MASK}"), tower_depth_mm=e.get(f"render/{ds.TOWER_DEPTH}"),
                rgb=e["render/wrist_rgb"], depth_mm=e["render/wrist_depth_mm"], mask=e.get(f"render/{ds.MASK}"),
                arm_q=obs["arm_joint_pos"],
                lowdim=lowdim_obs(obs["arm_joint_pos"], obs["gripper_pos"], obs["base_pose"], obs["base_odom_vel"]),
                action=action)


def episode_reference(e: dict, task: str) -> np.ndarray:
    """``cabinet_scene.reference`` of an episode (``dataset.read_episode``)."""
    from steve_il.envs import cabinet_scene as cs

    return cs.reference(task, e["attrs"]["scenario/base_start"], e["attrs"]["scenario/box_xy_yaw"]).astype(np.float32)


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


def mask_image_tensor(mask: torch.Tensor, depth_mm: torch.Tensor, target: bool = False,
                      max_depth: float = wcam.DEPTH_MAX, near: float = 0.0) -> torch.Tensor:
    """uint8 labels [..., H, W] (``dataset.MASK_TABLE`` / ``MASK_CUBE`` / ``MASK_TARGET``) and depth [..., H, W] in mm
    (int32, 0 = none) -> float [..., C, H, W] in [0, 1]: the cube's mask, (``target``: the target's mask,) the table's
    mask, and the depth inside any of them as ``1 - d / DEPTH_MAX`` (nearer is larger; 0: outside the masks, no depth,
    or beyond ``DEPTH_MAX``; ``max_depth``: the tower camera's instead; ``near``: 1 from there on)."""
    cube = mask == ds.MASK_CUBE
    table = mask == ds.MASK_TABLE
    tgt = mask == ds.MASK_TARGET
    d = depth_mm.float() / 1000.0
    ok = (cube | table | (tgt if target else torch.zeros_like(cube))) & (d > 0) & (d < max_depth)
    depth = torch.where(ok, ((max_depth - d) / (max_depth - near)).clamp(max=1.0), torch.zeros_like(d))
    chans = [cube.float(), tgt.float(), table.float(), depth] if target else [cube.float(), table.float(), depth]
    return torch.stack(chans, dim=-3)


CABINET_DEPTH = (0.6, 2.0)  # [m] the tower camera's depth from 1 to 0, ``cabinet_depth`` (the cabinet: 0.75 .. 1.55 m)
FULL_DEPTH = (0.6, 2.5)  # ... of cabinet_full, which starts farther away (the cabinet: up to 2.3 m)


def tower_image_tensor(mask: torch.Tensor, depth_mm: torch.Tensor, image_mode: str = "masks_two",
                       cabinet_depth=False) -> torch.Tensor:
    """``masks_tensor`` for the tower camera (its depth range; ``cabinet_depth``: ``PolicyConfig``'s)."""
    near, far = (CABINET_DEPTH if cabinet_depth is True else cabinet_depth) if cabinet_depth else (0.0, tcam.ZED.max_depth)
    return masks_tensor(image_mode, mask, depth_mm, max_depth=far, near=near)


FILL_ITERS = 32  # [px] fill_depth_holes reaches this far into a hole
FILL_MIN_MM = 400  # fill_depth_holes leaves a hole empty where the filled depth would be nearer than this


def fill_depth_holes(mask: torch.Tensor, depth_mm: torch.Tensor, labels=(1,), iters: int = FILL_ITERS,
                     min_mm: float = FILL_MIN_MM):
    """Depth [..., H, W] with the pixels of no depth (0) inside the table's mask (``labels``) filled from its valid
    neighbours (the mean of the 3 x 3 neighbourhood, grown inwards one pixel per iteration); other pixels unchanged.
    Holes whose fill would be nearer than ``min_mm`` stay empty: near the camera no depth means "nearer than the
    D435i's minimum" (the training zeroes those too, ``min_depth_mm``; filling them, the cube's included, kept the
    simulated policy from ever closing the gripper: 0/10 against 10/10).

    The real D435i on the wrist has a band of no depth along the gripper's outline (the stereo shadow of the gripper
    right in front of the lens: 18 % of the table's pixels in the real run of 2026-12-18), which the renderer does not
    have; with it the approach_pick policy tilted the camera half as much as with the band filled, and lost the cube."""
    shape = depth_mm.shape
    m = mask.reshape(-1, 1, *shape[-2:])
    d = depth_mm.reshape(-1, 1, *shape[-2:]).float()
    out = d.clone()
    for lab in labels:
        inside = m == lab
        if not inside.any():
            continue
        valid = inside & (d > 0)
        val, cnt = torch.where(valid, d, torch.zeros_like(d)), valid.float()
        for _ in range(iters):
            hole = inside & (cnt == 0)
            s = F.avg_pool2d(val, 3, 1, 1, count_include_pad=True) * 9  # 3 x 3 sums (zero outside the image)
            c = F.avg_pool2d(cnt, 3, 1, 1, count_include_pad=True) * 9
            new = hole & (c > 0.5)
            if not new.any():
                break
            val = torch.where(new, s / c.clamp(min=1e-6), val)
            cnt = torch.where(new, torch.ones_like(cnt), cnt)
        out = torch.where(inside & (d == 0) & (cnt > 0) & (val >= min_mm), val, out)
    return out.reshape(shape).to(depth_mm.dtype)


NEAR_MISSING, NEAR_MM, OBJECT_MM = 0.3, 155, 200


def drop_far_readings(mask: torch.Tensor, depth_mm: torch.Tensor, label: int = 2) -> torch.Tensor:
    """Depth [..., H, W] without the readings inside the box's mask (``label``) that lie behind the box: more than
    ``OBJECT_MM`` behind its near side, which is at the camera's minimum ``NEAR_MM`` once more than ``NEAR_MISSING`` of
    its pixels have no depth, else at the 10th percentile of its readings.

    Closer than its minimum the real D435i gives no depth on most of the box and 0.35 .. 0.5 m on 17 % of it.
    ``fill_depth_holes`` spread those over the whole box, so the shelf_pick policy saw it far away, went on and never
    closed the gripper (robot, 2026-12-31). In training those pixels are simply empty."""
    shape = depth_mm.shape
    m, out = mask.reshape(-1, *shape[-2:]) == label, depth_mm.reshape(-1, *shape[-2:]).clone()
    for i in range(len(out)):
        n = int(m[i].sum())
        seen = out[i][m[i] & (out[i] > 0)]
        if not len(seen):
            continue
        near = NEAR_MM if len(seen) < (1 - NEAR_MISSING) * n else float(torch.quantile(seen.float(), 0.1))
        out[i][m[i] & (out[i] > near + OBJECT_MM)] = 0
    return out.reshape(shape)


NEAR_BOX_P, NEAR_BOX_KEEP = 0.7, 0.3  # near_box_noise: this often, up to this much of the box's depth left


def near_box_noise(mask: torch.Tensor, depth_mm: torch.Tensor, draws: torch.Tensor, label: int = 2) -> torch.Tensor:
    """The wrist camera's depth [N, H, W] (nearer than its minimum already 0) without most of what the renderer still gives on
    the box's top and side once more than ``NEAR_MISSING`` of the box is too near: there the real D435i sees only specks
    (robot, 2026-12-31; its false far readings go by ``drop_far_readings``). ``draws`` [N, 2] uniform: whether, how much stays."""
    box = mask == label
    near = (box & (depth_mm == 0)).sum((1, 2)) > NEAR_MISSING * box.sum((1, 2)).clamp(min=1)
    keep = torch.rand(box.shape, device=box.device) < (draws[:, 1] ** 2 * NEAR_BOX_KEEP)[:, None, None]
    return torch.where((near & (draws[:, 0] < NEAR_BOX_P))[:, None, None] & box & ~keep, torch.zeros_like(depth_mm), depth_mm)


WARP_P, WARP_SCALE, WARP_ROT, WARP_SHEAR, WARP_SHIFT = 0.8, 0.07, 0.05, 0.08, 3.0  # -, -, [rad], -, [px], each +-


def view_warp(mask: torch.Tensor, depth_mm: torch.Tensor, draws: torch.Tensor, amount: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """The wrist camera's labels and depth [N, H, W] slightly scaled, turned, sheared and shifted (nearest pixel; ``draws`` [N, 7]
    uniform): a camera or a hand a few millimetres and a degree from the demonstrations'. The shelf_pick policy closed the
    gripper by the box's upper right edge to within 5 px (robot, 2026-12-31: that much higher, and it never closed).
    ``amount`` scales all of it: at 1 cabinet_full_v3 no longer lined the hand up with the box (1.2 cm and 4 degrees off,
    cabinet_full_v2 without it 0.4 cm and 1 degree; 2027-01-01)."""
    H, W = mask.shape[-2:]
    on = (draws[:, 0] < WARP_P).float() * amount
    f, r, sx, sy, dy, dx = ((2 * draws[:, 1 + i] - 1) * on * m for i, m in
                            enumerate((WARP_SCALE, WARP_ROT, WARP_SHEAR, WARP_SHEAR, WARP_SHIFT, WARP_SHIFT)))
    c, s, f = torch.cos(r), torch.sin(r), 1 + f
    y, x = torch.meshgrid(torch.arange(H, device=mask.device) - (H - 1) / 2, torch.arange(W, device=mask.device) - (W - 1) / 2,
                          indexing="ij")
    v = lambda a: a[:, None, None]  # noqa: E731
    col = (v(c * f) * x + v(sx - s) * y + v(dx) + (W - 1) / 2).round().long()
    row = (v(sy + s) * x + v(c * f) * y + v(dy) + (H - 1) / 2).round().long()
    out = (row < 0) | (row >= H) | (col < 0) | (col >= W)
    k = torch.arange(len(mask), device=mask.device)[:, None, None]
    row, col = row.clamp(0, H - 1), col.clamp(0, W - 1)
    return tuple(torch.where(out, torch.zeros_like(a), a[k, row, col]) for a in (mask, depth_mm))


def masks_tensor(image_mode: str, mask: torch.Tensor, depth_mm: torch.Tensor,
                 max_depth: float = wcam.DEPTH_MAX, near: float = 0.0) -> torch.Tensor:
    """``mask_image_tensor`` for a mask image mode (``MASK_MODES``)."""
    if image_mode not in MASK_MODES:
        raise ValueError(f"{image_mode!r} is not a mask image mode")
    if image_mode == "masks_cabinet":  # the box, the handle, the depth inside them (and inside MASK_TABLE: the cabinet, if labelled)
        return mask_image_tensor(mask, depth_mm, target=True, max_depth=max_depth, near=near)[..., (0, 1, 3), :, :]
    return mask_image_tensor(mask, depth_mm, target=image_mode == "masks_target", max_depth=max_depth, near=near)


# What the masks of Grounding DINO + SAM 2 on the real wrist images do that the renderer's do not (per observation
# frame, independently, so they also flicker between frames). Guesses for now: set them from the real pipeline's
# masks on recorded robot images.
MASK_EDGE_P = 0.5  # a mask's edge moves by a pixel (grown or shrunk, 50 / 50) ...
MASK_EDGE_2PX_P = 0.15  # ... or by two
CUBE_MISS_P = 0.05  # the cube is not found
CUBE_FALSE_P = 0.03  # a cube-sized blob where there is none
TARGET_MISS_P = CUBE_MISS_P  # the red cube: as the green one (same size, same detector)
TARGET_FALSE_P = CUBE_FALSE_P
TABLE_MISS_P = 0.02  # the table is not found
DEPTH_HOLES = (0, 4)  # rectangles of no depth per frame (the D435i on edges and glossy spots) ...
DEPTH_HOLE_SIZE = (2, 10)  # ... this many pixels across
DEPTH_DROPOUT = 0.02  # single pixels with no depth
DEPTH_NOISE = 0.003  # [m] x (depth [m])^2: the D435i's error grows with the square of the distance
TOWER_EDGE = (0.4, 0.0)  # MASK_EDGE_P, MASK_EDGE_2PX_P of the tower camera (3 of its image's pixels are one here)
WRIST_BLANK_P, TOWER_BLANK_P = 0.05, 0.10  # masks_two: one camera's image empty for a whole sample
DEPTH_OFFSET = 0.01  # relative, uniform +- per frame (calibration)


# the whole cabinet's mask on the real pictures of 2026-12-27 (SAM 2): the white top left out when overexposed, the blocks
# mostly in; the arm in front cuts it in two and the part beyond it may get lost (a guess: no picture of that yet)
CABINET_TOP_P, CABINET_BLOCKS_P, CABINET_PART_P = 0.35, 0.3, 0.12  # per sample: without them
CABINET_TOP_Z, CABINET_BLOCKS_Z = 0.915, 0.15  # [m] above / below: the top, the blocks
CABINET_PART = (0.1, 0.45)  # of the image's width, from its right edge


def _tower_height(device, cam=tcam.ZED_CABINET) -> tuple[torch.Tensor, float]:
    """Height above the floor of the cabinet policies' tower image: depth [m] x the first [H, W] + the second."""
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    ray = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones(u.shape)], -1) @ cam.mount_rotation().T
    return torch.tensor(ray[..., 2], dtype=torch.float32, device=device), cam.mount_pos[2] + tcam.FOOT_Z


def cabinet_mask_noise(mask: torch.Tensor, depth_mm: torch.Tensor, draws: torch.Tensor,
                       cam=tcam.ZED_CABINET) -> torch.Tensor:
    """The tower camera's whole labels [N, 144, 256] with ``MASK_TABLE`` (the cabinet) missing where SAM 2 may leave it out;
    ``draws`` [N, 4] in [0, 1): the same for all frames of a sample (an episode)."""
    slope, z0 = _tower_height(mask.device, cam)
    z = depth_mm.float() / 1000.0 * slope + z0
    top, blocks, part = (draws[:, k] < p for k, p in enumerate((CABINET_TOP_P, CABINET_BLOCKS_P, CABINET_PART_P)))
    W = mask.shape[-1]
    cut = W * (1 - CABINET_PART[0] - (CABINET_PART[1] - CABINET_PART[0]) * draws[:, 3])
    gone = (top[:, None, None] & (z > CABINET_TOP_Z)) | (blocks[:, None, None] & (z < CABINET_BLOCKS_Z)) | (
        part[:, None, None] & (torch.arange(W, device=mask.device)[None, None] >= cut[:, None, None]))
    return torch.where(gone & (mask == ds.MASK_TABLE), torch.zeros_like(mask), mask)


def _grow(x: torch.Tensor, px: int) -> torch.Tensor:
    """Binary masks [N, H, W] grown (px > 0) or shrunk (px < 0) by ``|px|`` pixels (square structuring element)."""
    if px == 0:
        return x
    k = 2 * abs(px) + 1
    f = x.float()[:, None]
    if px > 0:
        return F.max_pool2d(f, k, 1, abs(px))[:, 0] > 0.5
    return -F.max_pool2d(-f, k, 1, abs(px))[:, 0] > 0.5


def mask_noise(mask: torch.Tensor, depth_mm: torch.Tensor, generator: torch.Generator | None = None,
               target: bool = False, edge: tuple[float, float] = (MASK_EDGE_P, MASK_EDGE_2PX_P)):
    """Make true masks [N, H, W] (uint8 labels) and rendered depth [N, H, W] (int32 mm) look like the real
    pipeline's (see the constants above), one random draw per frame; ``target``: the task has the red cube (its mask
    gets the same errors as the cube's, false blobs included). Returns the new (mask, depth_mm)."""
    N, H, W = mask.shape
    dev = mask.device

    def rand(*shape):
        return torch.rand(shape, device=dev, generator=generator)

    out = []
    for label, miss in ((ds.MASK_TABLE, TABLE_MISS_P), (ds.MASK_CUBE, CUBE_MISS_P), (ds.MASK_TARGET, TARGET_MISS_P)):
        m = mask == label
        r = rand(N)
        px = torch.where(r < edge[0], 1, 0) + torch.where(r < edge[1], 1, 0)  # 0, 1 or 2
        px = px * torch.where(rand(N) < 0.5, -1, 1)
        for v in (-2, -1, 1, 2):
            sel = px == v
            if sel.any():
                g = _grow(m[sel], v)
                if v < 0:  # a thin thing (the handle, 1-2 px in the tower camera) does not vanish by shrinking
                    thin = g.sum((1, 2)) * 3 < m[sel].sum((1, 2))
                    g[thin] = m[sel][thin]
                m[sel] = g
        m[rand(N) < miss] = False
        out.append(m)
    table, cube, tgt = out
    for m, p in ((cube, CUBE_FALSE_P), (tgt, TARGET_FALSE_P if target else 0.0)):
        false = rand(N) < p  # a blob of 3-6 px somewhere
        if false.any():
            idx = false.nonzero()[:, 0]
            size = (3 + 4 * rand(len(idx))).long()
            y0 = (rand(len(idx)) * (H - size)).long()
            x0 = (rand(len(idx)) * (W - size)).long()
            yy, xx = torch.arange(H, device=dev), torch.arange(W, device=dev)
            blob = ((yy[None, :, None] >= y0[:, None, None]) & (yy[None, :, None] < (y0 + size)[:, None, None])
                    & (xx[None, None, :] >= x0[:, None, None]) & (xx[None, None, :] < (x0 + size)[:, None, None]))
            m[idx] |= blob
    new = torch.zeros_like(mask)
    new[table] = ds.MASK_TABLE
    new[tgt] = ds.MASK_TARGET
    new[cube] = ds.MASK_CUBE  # the cube in front of the table and of the red cube

    d = depth_mm.float() / 1000.0
    d = d * (1 + DEPTH_OFFSET * (2 * rand(N, 1, 1) - 1)) + DEPTH_NOISE * d * d * torch.randn(
        (N, H, W), device=dev, generator=generator)
    hole = rand(N, H, W) < DEPTH_DROPOUT
    n_holes = DEPTH_HOLES[0] + (rand(N) * (DEPTH_HOLES[1] - DEPTH_HOLES[0] + 1)).long()
    yy, xx = torch.arange(H, device=dev), torch.arange(W, device=dev)
    for k in range(DEPTH_HOLES[1]):
        on = n_holes > k
        size = DEPTH_HOLE_SIZE[0] + rand(N) * (DEPTH_HOLE_SIZE[1] - DEPTH_HOLE_SIZE[0])
        y0, x0 = rand(N) * (H - size), rand(N) * (W - size)
        hole |= (on[:, None, None] & (yy[None, :, None] >= y0[:, None, None]) & (yy[None, :, None] < (y0 + size)[:, None, None])
                 & (xx[None, None, :] >= x0[:, None, None]) & (xx[None, None, :] < (x0 + size)[:, None, None]))
    ok = (depth_mm > 0) & ~hole & (d > 0)
    return new, torch.where(ok, torch.round(d * 1000.0), torch.zeros_like(d)).to(torch.int32)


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
    images: torch.Tensor  # [B, To, 4, h, w] float (masks_two: the pair wrist, tower)
    lowdim: torch.Tensor  # [B, To, LOWDIM_DIM]
    action: torch.Tensor  # [B, H, ACTION_DIM], arm relative


class PackedFrames:
    """Label + depth images of one size, each compressed on its own (zlib), in memory: ~60 GB as they are for 3000
    two-camera episodes. One int16 per pixel: depth [mm] (at most 8191) x 4 + label (0..3)."""

    def __init__(self, n: int, threads: int = 8):
        from concurrent.futures import ThreadPoolExecutor

        self.blobs: list[bytes] = [b""] * n
        self.pool = ThreadPoolExecutor(threads)  # zlib releases the GIL
        self.shape: tuple[int, int] = (0, 0)

    def put(self, start: int, mask: np.ndarray, depth_mm: np.ndarray) -> None:
        if mask.max() > 3:
            raise ValueError("labels must be 0..3")
        self.shape = mask.shape[1:]
        v = (np.minimum(depth_mm, 8191).astype(np.uint16) << 2) | mask
        for k, b in enumerate(self.pool.map(lambda x: zlib.compress(np.diff(x, axis=1, prepend=np.uint16(0)).tobytes(), 1), v)):
            self.blobs[start + k] = b

    def get(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        """(labels uint8, depth int16 [mm]), [len(idx), H, W]."""
        idx = np.asarray(idx)
        out = np.empty((len(idx), *self.shape), np.uint16)

        def one(k):
            np.cumsum(np.frombuffer(zlib.decompress(self.blobs[idx[k]]), np.uint16).reshape(self.shape), axis=1,
                      dtype=np.uint16, out=out[k])

        list(self.pool.map(one, range(len(idx)), chunksize=8))
        return torch.from_numpy((out & 3).astype(np.uint8)), torch.from_numpy((out >> 2).astype(np.int16))

    @property
    def nbytes(self) -> int:
        return sum(map(len, self.blobs))


class ChunkDataset:
    """All steps of the given episode files, in memory on ``device``: RGB uint8, depth in mm as int16 (torch has no
    uint16 arithmetic; the camera sees no further than 32 m), widened per batch. ``batch`` assembles samples there,
    so training needs no data loader (100 episodes: ~2.4 GB)."""

    def __init__(self, paths: list[Path], device: str | torch.device = "cpu", obs_horizon: int = OBS_HORIZON,
                 horizon: int = HORIZON, min_depth_mm: int = 0, image_mode: str = "rgbd",
                 reference: str | None = None, cabinet_depth=False, joints_only: bool = False,
                 tower_cam=tcam.ZED_CABINET, view_warp: float = 1.0):
        """``min_depth_mm``: nearer depth becomes "no hit" (0), as the real camera gives none there (the D435i:
        155 mm; the renderer sees everything, the fingers included). ``image_mode``: ``rgbd`` keeps the RGB, ``masks``
        the scene masks instead (``render/wrist_mask``). ``reference``: the task whose ``episode_reference`` is added to
        the low-dimensional state. ``cabinet_depth``, ``joints_only``: see ``PolicyConfig``;
        ``tower_cam``: ``tower_camera.cabinet_camera`` of the task; ``view_warp``: the function's ``amount``."""
        if image_mode not in IMAGE_MODES:
            raise ValueError(f"image_mode {image_mode!r}: one of {list(IMAGE_MODES)}")
        self.image_mode = image_mode
        self.paths = [Path(p) for p in paths]
        self.device = torch.device(device)
        lengths = [self._length(p) for p in self.paths]
        n = self.n_steps = sum(lengths)
        H, W = self._image_shape(self.paths[0])  # the dataset's camera (pick_place 128 x 128, pick_lift 96 x 128)
        dev = self.device
        # filled episode by episode: loading never holds the images twice
        masks = image_mode in MASK_MODES
        self.packed = (PackedFrames(n), PackedFrames(n)) if image_mode in TWO_CAMERAS else None  # wrist, tower
        if self.packed is None:
            self.rgb = torch.empty((n, H, W, 3) if not masks else (n, H, W), dtype=torch.uint8, device=dev)  # or the masks
            self.depth = torch.empty((n, H, W), dtype=torch.int16, device=dev)
        self.reference, self.cabinet_depth, self.tower_cam, self.view_warp = reference, cabinet_depth, tower_cam, view_warp
        self.lowdim = torch.empty((n, lowdim_dim(reference, joints_only)), device=dev)
        self.arm_q = torch.empty((n, 6), device=dev)
        self.action = torch.empty((n, ACTION_DIM), device=dev)
        self.obs_idx = torch.empty((n, obs_horizon), dtype=torch.long, device=dev)
        self.act_idx = torch.empty((n, horizon), dtype=torch.long, device=dev)
        self.episode = torch.empty(n, dtype=torch.long, device=dev)
        start = 0
        for k, (p, T) in enumerate(zip(self.paths, lengths)):
            e = ds.read_episode(p)
            s = episode_steps(e)
            if cabinet_depth:
                s["tower_mask"] = e.get(f"render/{ds.TOWER_CABINET}")
            if joints_only:
                s["lowdim"] = s["lowdim"][:, :JOINTS_DIM]
            if reference:
                s["lowdim"] = np.concatenate([s["lowdim"], np.tile(episode_reference(e, reference), (T, 1))], axis=1)
            if len(s["action"]) != T:
                raise ValueError(f"{p}: {len(s['action'])} steps, expected {T}")
            if s["depth_mm"].max() > 32767:  # stored as int16 (torch has no uint16 arithmetic)
                raise ValueError(f"{p}: depth beyond 32.767 m does not fit int16")
            o, a = chunk_indices(T, obs_horizon, horizon)
            sl = slice(start, start + T)
            if masks and s["mask"] is None:
                raise ValueError(f"{p}: no render/{ds.MASK} (render the masks first)")
            d = s["depth_mm"]
            if min_depth_mm:
                d = np.where(d < min_depth_mm, 0, d)
            if self.packed is not None:
                if s["tower_mask"] is None:
                    raise ValueError(f"{p}: no render/{ds.TOWER_CABINET if cabinet_depth else ds.TOWER_MASK}")
                self.packed[0].put(start, s["mask"], d)
                self.packed[1].put(start, s["tower_mask"], s["tower_depth_mm"])
            else:
                self.rgb[sl] = torch.from_numpy(s["mask"] if masks else s["rgb"])
                self.depth[sl] = torch.from_numpy(d.astype(np.int16))
            self.lowdim[sl] = torch.from_numpy(s["lowdim"])
            self.arm_q[sl] = torch.from_numpy(s["arm_q"])
            self.action[sl] = torch.from_numpy(s["action"])
            self.obs_idx[sl] = torch.from_numpy(o + start)
            self.act_idx[sl] = torch.from_numpy(a + start)
            self.episode[sl] = k
            start += T

    @staticmethod
    def _image_shape(path: Path) -> tuple[int, int]:
        import h5py

        with h5py.File(path, "r") as f:
            return tuple(f["render/wrist_rgb"].shape[1:3])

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

    def batch(self, idx: torch.Tensor, crop, random_crop: bool, generator: torch.Generator | None = None,
              device: str | torch.device | None = None, jitter: bool = False, crop_tower=None) -> Batch:
        """Samples ``idx`` (steps): images cropped to ``crop`` (int: square, or (h, w); random offset per sample, the
        same for its observation steps; else centred); ``jitter``: random colour (``color_jitter``), or with masks
        the real pipeline's errors (``mask_noise``). Gathered where the data is, then moved to ``device`` (default:
        there) as uint8 / int16 and only there turned into floats."""
        if self.packed is not None:
            return self._batch_two(idx, (crop, crop_tower), random_crop, generator, device, jitter)
        ch, cw = crop_hw(crop)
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
            oy = torch.randint(0, H - ch + 1, (B,), device=self.device, generator=generator).to(out)
            ox = torch.randint(0, W - cw + 1, (B,), device=self.device, generator=generator).to(out)
        else:
            oy = torch.full((B,), (H - ch) // 2, device=out)
            ox = torch.full((B,), (W - cw) // 2, device=out)
        rows = (oy[:, None] + torch.arange(ch, device=out))[:, None, :, None]  # [B, 1, ch, 1]
        cols = (ox[:, None] + torch.arange(cw, device=out))[:, None, None, :]  # [B, 1, 1, cw]
        frames = torch.arange(B * To, device=out).reshape(B, To)[:, :, None, None]
        rgb = rgb[frames, rows, cols]  # [B, To, ch, cw, 3] (masks: [B, To, ch, cw])
        depth = depth[frames, rows, cols]
        if self.image_mode in MASK_MODES:
            mask, depth = rgb, depth.to(torch.int32)
            if jitter:
                m, d = mask_noise(mask.flatten(0, 1), depth.flatten(0, 1),
                                  generator=generator if out == self.device else None,
                                  target=self.image_mode == "masks_target")
                mask, depth = m.reshape(mask.shape), d.reshape(depth.shape)
            return Batch(masks_tensor(self.image_mode, mask, depth), lowdim, action)
        if jitter:
            rgb = color_jitter(rgb, generator=generator if out == self.device else None)
        return Batch(image_tensor(rgb, depth.to(torch.int32)), lowdim, action)


    def _batch_two(self, idx, crops, random_crop, generator, device, jitter) -> Batch:
        """``batch`` for masks_two: both cameras' frames unpacked here (on the CPU), the rest on ``device``."""
        idx = idx.to(self.device)
        o = self.obs_idx[idx]
        B, To = o.shape
        out = torch.device(device) if device is not None else self.device
        lowdim, action = self.lowdim[o].to(out), self.relative_actions(idx).to(out)
        if self.reference and jitter:  # one error per sample
            off = torch.randn(B, REFERENCE, device=self.device, generator=generator).to(out)
            lowdim = lowdim.clone()
            lowdim[..., -REFERENCE:] += (off * torch.tensor(REFERENCE_NOISE, device=out))[:, None]
        flat = o.flatten().cpu().numpy()
        blank = torch.rand(B, device=self.device, generator=generator).to(out) if jitter else torch.ones(B, device=out)
        blanks = blank < WRIST_BLANK_P, (blank >= WRIST_BLANK_P) & (blank < WRIST_BLANK_P + TOWER_BLANK_P)
        images = []
        for frames, crop, gone, edge, to_tensor in zip(
                self.packed, crops, blanks, ((MASK_EDGE_P, MASK_EDGE_2PX_P), TOWER_EDGE), (masks_tensor, tower_image_tensor)):
            mask, depth = (x.to(out) for x in frames.get(flat))
            if jitter and self.cabinet_depth and frames is self.packed[1]:
                draws = torch.rand(B, 4, device=self.device, generator=generator).to(out)
                mask = cabinet_mask_noise(mask, depth, draws.repeat_interleave(To, 0), self.tower_cam)
            if jitter and self.cabinet_depth and frames is self.packed[0]:
                draws = torch.rand(B, 7, device=self.device, generator=generator).to(out)
                mask, depth = view_warp(mask, depth, draws.repeat_interleave(To, 0), self.view_warp)
            H, W = mask.shape[1:]
            ch, cw = crop_hw(crop)
            if random_crop:
                oy = torch.randint(0, H - ch + 1, (B,), device=self.device, generator=generator).to(out)
                ox = torch.randint(0, W - cw + 1, (B,), device=self.device, generator=generator).to(out)
            else:
                oy, ox = torch.full((B,), (H - ch) // 2, device=out), torch.full((B,), (W - cw) // 2, device=out)
            rows = (oy[:, None] + torch.arange(ch, device=out)).repeat_interleave(To, 0)[:, :, None]
            cols = (ox[:, None] + torch.arange(cw, device=out)).repeat_interleave(To, 0)[:, None, :]
            k = torch.arange(B * To, device=out)[:, None, None]
            mask, depth = mask[k, rows, cols], depth[k, rows, cols].to(torch.int32)
            if jitter:
                mask, depth = mask_noise(mask, depth, generator=generator if out == self.device else None, edge=edge,
                                         target=self.image_mode == "masks_cabinet")
                mask[gone.repeat_interleave(To)] = 0
            if jitter and self.cabinet_depth and frames is self.packed[0]:
                draws = torch.rand(B, 2, device=self.device, generator=generator).to(out)
                depth = near_box_noise(mask, depth, draws.repeat_interleave(To, 0))
            x = to_tensor(self.image_mode, mask, depth) if to_tensor is masks_tensor else to_tensor(mask, depth, self.image_mode, self.cabinet_depth)
            images.append(x.reshape(B, To, 3, ch, cw))
        return Batch(tuple(images), lowdim, action)


def crop_hw(crop) -> tuple[int, int]:
    """``PolicyConfig.crop``: an int (square) or (h, w)."""
    return (int(crop), int(crop)) if np.isscalar(crop) else (int(crop[0]), int(crop[1]))


def center_crop(x: torch.Tensor, crop, h_axis: int = -3) -> torch.Tensor:
    """Centre crop of [..., H, W, ...] images (``h_axis``: the height axis; width follows it)."""
    ch, cw = crop_hw(crop)
    H, W = x.shape[h_axis], x.shape[h_axis + 1]
    y0, x0 = (H - ch) // 2, (W - cw) // 2
    return x.narrow(h_axis, y0, ch).narrow(h_axis + 1, x0, cw)


JITTER_BRIGHTNESS = (0.55, 1.25)  # the sim renders brighter than the real D435i (twin check 2026-12-15)
JITTER_CONTRAST = (0.7, 1.3)
JITTER_GAIN = 0.1  # per colour channel, +-


def color_jitter(rgb: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """uint8 RGB [B, To, h, w, 3] -> float [0, 255], one random brightness / contrast / white balance per sample
    (the same for its observation steps): the real camera's exposure and colours differ from the renderer's."""
    B, dev = rgb.shape[0], rgb.device

    def u(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand((B, *shape), device=dev, generator=generator)

    x = rgb.float()
    mean = x.mean(dim=(1, 2, 3, 4), keepdim=True)
    x = (x - mean) * u(*JITTER_CONTRAST, 1, 1, 1, 1) + mean
    x = x * u(*JITTER_BRIGHTNESS, 1, 1, 1, 1) * u(1 - JITTER_GAIN, 1 + JITTER_GAIN, 1, 1, 1, 3)
    return x.clamp(0, 255)
