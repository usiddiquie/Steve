"""Flow-matching policy: a wrist RGB-D encoder (ResNet-18 with GroupNorm and a spatial softmax, from scratch) and a
conditional 1D U-Net (Diffusion Policy's ``ConditionalUnet1D``: residual conv blocks over the action horizon, FiLM
conditioning on the observations and the flow time) that predicts the velocity of a straight-line flow from noise to
the normalised action chunk.

Training (``loss``): ``x0 ~ N(0, I)``, ``x1`` the normalised action chunk, ``t ~ U(0, 1)``,
``x_t = (1 - t) x0 + t x1``, regress the U-Net's output on ``x1 - x0``. Sampling (``sample``): Euler steps of the
learned velocity from noise, ``t`` 0 -> 1.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from steve_il.policy import data as pdata


@dataclass
class PolicyConfig:
    obs_horizon: int = pdata.OBS_HORIZON
    horizon: int = pdata.HORIZON
    n_action_steps: int = pdata.N_ACTION_STEPS
    crop: int | tuple[int, int] = 116  # training: random crop (int: square, or (h, w)); inference: centre crop
    color_jitter: bool = False  # training: random brightness / contrast / white balance (data.color_jitter)
    min_depth_mm: int = 0  # nearer depth is "no hit" (the real camera's range; 155 for the D435i)
    task: str = "pick_place"
    image_mode: str = "rgbd"  # data.IMAGE_MODES: rgbd (4 channels) or masks (3)
    crop_tower: tuple[int, int] | None = None  # masks_two: the tower camera's crop (h, w)
    reference: bool = False  # the state ends with ``data.REFERENCE``: where the handle or the box was at the start
    cabinet_depth: bool | tuple[float, float] = False  # masks_cabinet: the tower camera's depth of the whole cabinet, not only of
    # box and handle; from ``data.CABINET_DEPTH`` or this near and far distance [m]
    joints_only: bool = False  # the state is the arm joints and the gripper (data.JOINTS_DIM): no base pose, no odometry
    num_keypoints: int = 32  # spatial softmax
    image_features: int = 64
    down_dims: tuple[int, ...] = (128, 256, 512)
    kernel_size: int = 5
    n_groups: int = 8
    time_embed: int = 128
    flow_steps: int = 10  # Euler steps when sampling

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PolicyConfig:
        d = dict(d)
        d["down_dims"] = tuple(d["down_dims"])
        if isinstance(d.get("crop"), list):
            d["crop"] = tuple(d["crop"])
        if d.get("crop_tower") is not None:
            d["crop_tower"] = tuple(d["crop_tower"])
        if isinstance(d.get("cabinet_depth"), list):
            d["cabinet_depth"] = tuple(d["cabinet_depth"])
        return cls(**d)


# -- image encoder -----------------------------------------------------------------------------------------------
def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(ch // 16, ch)


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = _gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = _gn(cout)
        self.short = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), _gn(cout))
                      if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        y = F.relu(self.n1(self.conv1(x)))
        return F.relu(self.n2(self.conv2(y)) + self.short(x))


class SpatialSoftmax(nn.Module):
    """Feature map -> ``num_keypoints`` expected image positions (x, y in [-1, 1]) of learned 1x1-conv heat maps."""

    def __init__(self, cin: int, num_keypoints: int):
        super().__init__()
        self.kp = nn.Conv2d(cin, num_keypoints, 1)

    def forward(self, x):
        h = self.kp(x)
        B, K, H, W = h.shape
        attn = torch.softmax(h.flatten(2).float(), dim=-1)  # [B, K, HW]
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device), torch.linspace(-1, 1, W, device=x.device),
                                indexing="ij")
        pos = torch.stack([xs.flatten(), ys.flatten()], dim=-1)  # [HW, 2]
        return (attn @ pos).flatten(1)  # [B, 2K]


class ImageEncoder(nn.Module):
    """ResNet-18 (GroupNorm instead of BatchNorm) on 4 channels (RGB-D) -> spatial softmax -> ``features``."""

    def __init__(self, in_ch: int = 4, num_keypoints: int = 32, features: int = 64):
        super().__init__()
        layers = [nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False), _gn(64), nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
        cin = 64
        for cout, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            layers += [_BasicBlock(cin, cout, stride), _BasicBlock(cout, cout, 1)]
            cin = cout
        self.backbone = nn.Sequential(*layers)
        self.pool = SpatialSoftmax(512, num_keypoints)
        self.out = nn.Linear(2 * num_keypoints, features)

    def forward(self, x):
        return self.out(self.pool(self.backbone(x)))


# -- conditional 1D U-Net ------------------------------------------------------------------------------------------
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        a = t.float()[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class _Conv1dBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int, groups: int):
        super().__init__(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.Mish())


class _CondResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, cond_dim: int, k: int, groups: int):
        super().__init__()
        self.b1, self.b2 = _Conv1dBlock(cin, cout, k, groups), _Conv1dBlock(cout, cout, k, groups)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        scale, bias = self.film(cond)[..., None].chunk(2, dim=1)
        return self.b2(scale * self.b1(x) + bias) + self.res(x)


class ConditionalUnet1D(nn.Module):
    def __init__(self, action_dim: int, global_cond_dim: int, cfg: PolicyConfig):
        super().__init__()
        k, g, te = cfg.kernel_size, cfg.n_groups, cfg.time_embed
        self.time = nn.Sequential(SinusoidalEmbedding(te), nn.Linear(te, 4 * te), nn.Mish(), nn.Linear(4 * te, te))
        cond = te + global_cond_dim
        dims = [action_dim, *cfg.down_dims]
        in_out = list(zip(dims[:-1], dims[1:]))
        self.down = nn.ModuleList()
        for i, (cin, cout) in enumerate(in_out):
            last = i == len(in_out) - 1
            self.down.append(nn.ModuleList([_CondResBlock(cin, cout, cond, k, g), _CondResBlock(cout, cout, cond, k, g),
                                            nn.Conv1d(cout, cout, 3, 2, 1) if not last else nn.Identity()]))
        mid = cfg.down_dims[-1]
        self.mid = nn.ModuleList([_CondResBlock(mid, mid, cond, k, g), _CondResBlock(mid, mid, cond, k, g)])
        self.up = nn.ModuleList()
        for cin, cout in reversed(in_out[1:]):
            self.up.append(nn.ModuleList([_CondResBlock(2 * cout, cin, cond, k, g), _CondResBlock(cin, cin, cond, k, g),
                                          nn.ConvTranspose1d(cin, cin, 4, 2, 1)]))
        d0 = cfg.down_dims[0]
        self.final = nn.Sequential(_Conv1dBlock(d0, d0, k, g), nn.Conv1d(d0, action_dim, 1))

    def forward(self, x, t, global_cond):
        """x [B, H, action_dim], t [B] in [0, 1], global_cond [B, G] -> velocity [B, H, action_dim]."""
        cond = torch.cat([self.time(t * 1000.0), global_cond], dim=-1)
        x = x.movedim(-1, 1)
        skips = []
        for r1, r2, down in self.down:
            x = r2(r1(x, cond), cond)
            skips.append(x)
            x = down(x)
        for r in self.mid:
            x = r(x, cond)
        for r1, r2, up in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = up(r2(r1(x, cond), cond))
        return self.final(x).movedim(1, -1)


# -- policy --------------------------------------------------------------------------------------------------------
class FlowMatchingPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig | None = None):
        super().__init__()
        self.cfg = cfg or PolicyConfig()
        c = self.cfg
        self.encoder = ImageEncoder(pdata.IMAGE_MODES[c.image_mode], c.num_keypoints, c.image_features)
        # masks_two: the tower camera through an encoder of its own, and per camera whether it sees the cube
        self.two = c.image_mode in pdata.TWO_CAMERAS
        self.encoder_tower = ImageEncoder(pdata.IMAGE_MODES[c.image_mode], c.num_keypoints, c.image_features) if self.two else None
        self.lowdim_dim = pdata.lowdim_dim(c.reference, c.joints_only)
        self.lowdim_norm = pdata.Normalizer(self.lowdim_dim)
        self.action_norm = pdata.Normalizer(pdata.ACTION_DIM)
        self.things = 2 if c.image_mode == "masks_cabinet" else 1  # mask channels with a "sees it" flag: the box, the handle
        cond_dim = c.obs_horizon * ((2 * c.image_features + 2 * self.things if self.two else c.image_features) + self.lowdim_dim)
        self.unet = ConditionalUnet1D(pdata.ACTION_DIM, cond_dim, c)

    def condition(self, images: torch.Tensor, lowdim: torch.Tensor) -> torch.Tensor:
        """images [B, To, C, h, w] (``data.image_tensor`` / ``mask_image_tensor``), lowdim [B, To, LOWDIM_DIM] (raw) -> [B, cond].
        masks_two: ``images`` is (wrist, tower), both [B, To, 3, h, w] of their own size."""
        if self.two:
            B, To = images[0].shape[:2]
            parts = []
            for enc, im in zip((self.encoder, self.encoder_tower), images):
                seen = (im[:, :, : self.things] > 0.5).flatten(3).any(-1).float()  # channel 0: the cube's mask
                parts += [enc(im.flatten(0, 1)).reshape(B, To, -1), 2 * seen - 1]
            return torch.cat([*parts, self.lowdim_norm(lowdim)], dim=-1).flatten(1)
        B, To = images.shape[:2]
        f = self.encoder(images.flatten(0, 1)).reshape(B, To, -1)
        return torch.cat([f, self.lowdim_norm(lowdim)], dim=-1).flatten(1)

    def loss(self, images, lowdim, action) -> torch.Tensor:
        """Flow-matching loss of a batch; ``action`` [B, H, ACTION_DIM] raw (arm relative)."""
        x1 = self.action_norm(action)
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[0], device=x1.device)
        xt = x0 + t[:, None, None] * (x1 - x0)
        v = self.unet(xt, t, self.condition(images, lowdim))
        return F.mse_loss(v.float(), x1 - x0)

    @torch.no_grad()
    def sample(self, images, lowdim, steps: int | None = None, generator: torch.Generator | None = None,
               noise_scale: float = 1.0):
        """Action chunks [B, H, ACTION_DIM], raw units (arm relative to the last observed arm joints).
        ``noise_scale`` < 1: the flow starts from narrower noise (samples nearer the likeliest chunk, less spread)."""
        cond = self.condition(images, lowdim)
        B = cond.shape[0]
        x = torch.randn(B, self.cfg.horizon, pdata.ACTION_DIM, device=cond.device, generator=generator) * noise_scale
        steps = steps or self.cfg.flow_steps
        for i in range(steps):
            t = torch.full((B,), i / steps, device=cond.device)
            x = x + self.unet(x, t, cond).float() / steps
        return self.action_norm.inverse(x)

    def checkpoint(self) -> dict:
        return {"config": self.cfg.to_dict(), "state_dict": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> FlowMatchingPolicy:
        policy = cls(PolicyConfig.from_dict(ckpt["config"]))
        policy.load_state_dict(ckpt["state_dict"])
        return policy
