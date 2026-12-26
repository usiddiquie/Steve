"""Depth from the tower camera (ZED 2i) without the ZED SDK: factory calibration, rectification, Fast-FoundationStereo.

``Rectifier``: the raw left | right image to a rectified pair, from Stereolabs' factory calibration of this camera
(``https://calib.stereolabs.com/?SN=35477861``, kept next to this file). Checked on a real frame (2026-12-26, 169 SIFT
matches): rows agree to 0.3 px median; the opposite sign of the rotation gives 1.2 px.

``StereoDepth``: a rectified pair to depth [m] in the left rectified camera. NVIDIA's Fast-FoundationStereo with the
c-fast-foundationstereo weights, both outside this repo in ``$FFS_ROOT`` (default ``~/Work/third_party``):

    git clone https://github.com/NVlabs/Fast-FoundationStereo          (476f424; its code is for research use only)
    weights/c-fast/{cfg.yaml,model_best_bp2_serialize.pth}             huggingface.co/nvidia/c-fast-foundationstereo
    ffs_deps/                                                          pip install --target ffs_deps --no-deps timm

On that frame against the SIFT matches: median error 0.04 px, 0.36 px absolute; 1 px is ~16 mm at 1 m.
"""

import configparser
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch

CALIBRATION = Path(__file__).with_name("zed2i_SN35477861.conf")
WIDTH, HEIGHT = 1280, 720  # one eye
THIRD_PARTY = Path(os.environ.get("FFS_ROOT", Path.home() / "Work/third_party"))
WEIGHTS_SHA256 = "7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214"


class Rectifier:
    def __init__(self, path: Path = CALIBRATION):
        c = configparser.ConfigParser()
        if not c.read(path):
            raise FileNotFoundError(path)

        def camera(side):
            s = c[f"{side}_CAM_HD"]
            v = {k: float(s[k]) for k in s}
            k = np.array([[v["fx"], 0, v["cx"]], [0, v["fy"], v["cy"]], [0, 0, 1]])
            return k, np.array([v[n] for n in ("k1", "k2", "p1", "p2", "k3")])

        s = {k: float(v) for k, v in c["STEREO"].items()}
        rotation = cv2.Rodrigues(np.array([s["rx_hd"], s["cv_hd"], s["rz_hd"]]))[0]
        translation = -np.array([s["baseline"], s["ty"], s["tz"]]) / 1000  # left to right camera [m]
        (kl, dl), (kr, dr) = camera("LEFT"), camera("RIGHT")
        size = (WIDTH, HEIGHT)
        r1, r2, p1, p2, *_ = cv2.stereoRectify(kl, dl, kr, dr, size, rotation, translation,
                                               flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.maps = [cv2.initUndistortRectifyMap(k, d, r, p, size, cv2.CV_16SC2)
                     for k, d, r, p in ((kl, dl, r1, p1), (kr, dr, r2, p2))]
        self.K = p1[:3, :3].copy()  # of both rectified images
        self.baseline = float(-p2[0, 3] / p2[0, 0])  # [m]

    def __call__(self, both: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """[720, 2560, 3] left | right as the camera gives it -> rectified left, right."""
        if both.shape[:2] != (HEIGHT, 2 * WIDTH):
            raise ValueError(f"expected {HEIGHT} x {2 * WIDTH}, got {both.shape}")
        eyes = both[:, :WIDTH], both[:, WIDTH:]
        return tuple(cv2.remap(e, *m, cv2.INTER_LINEAR) for e, m in zip(eyes, self.maps))


def _load_network(root: Path):
    import hashlib

    import numpy.core as core

    repo = root / "Fast-FoundationStereo"
    weights = repo / "weights/c-fast/model_best_bp2_serialize.pth"
    # a pickled module: unpickling runs code, so only the file we checked
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError(f"{weights} is not the file this was checked with")
    sys.path.insert(0, str(repo))
    sys.path.append(str(root / "ffs_deps"))
    if not hasattr(np, "_core"):  # saved with numpy 2; after cv2's import, which looks for numpy._core itself
        sys.modules.setdefault("numpy._core", core)
        for name in ("multiarray", "numeric", "umath"):
            sys.modules.setdefault(f"numpy._core.{name}", getattr(core, name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.load(weights, map_location="cpu", weights_only=False)


class StereoDepth:
    def __init__(self, rectifier: Rectifier, scale: float = 1.0, iters: int = 8, max_disp: int = 192,
                 device: str = "cuda", root: Path = THIRD_PARTY):
        """``scale``: of the images the network sees (1.0: 117 ms per pair on the RTX 4080 SUPER, 0.5: 33 ms, a little less exact).
        ``max_disp`` [px, at ``scale``]: 192 at full size is a nearest depth of 0.33 m."""
        from omegaconf import open_dict

        self.K, self.baseline = rectifier.K, rectifier.baseline
        self.scale, self.iters, self.device = scale, iters, device
        self.net = _load_network(root).to(device).eval()
        with open_dict(self.net.args):
            # not in the weights' config; on: 0.36 px median error on our frame, off: 1.19 px
            self.net.args.normalize = True
            self.net.args.max_disp, self.net.args.valid_iters = max_disp, iters

    @torch.no_grad()
    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Rectified BGR pair (uint8) -> depth along the optical axis [m], float32 [720, 1280]; 0 where the point lies
        outside the right image, so the network can only guess."""
        from core.utils.utils import InputPadder

        size = int(WIDTH * self.scale), int(HEIGHT * self.scale)
        pair = []
        for im in (left, right):
            im = im if self.scale == 1.0 else cv2.resize(im, size, interpolation=cv2.INTER_AREA)
            rgb = torch.as_tensor(im[..., ::-1].copy(), device=self.device)
            pair.append(rgb.permute(2, 0, 1)[None].float())
        pad = InputPadder(pair[0].shape, divis_by=32, force_square=False)
        with warnings.catch_warnings(), torch.amp.autocast("cuda", dtype=torch.float16):
            warnings.simplefilter("ignore")
            disp = self.net.forward(*pad.pad(*pair), iters=self.iters, test_mode=True,
                                    optimize_build_volume="pytorch1")
        disp = pad.unpad(disp.float()) / self.scale
        if self.scale != 1.0:
            disp = torch.nn.functional.interpolate(disp, size=(HEIGHT, WIDTH), mode="nearest")
        disp = disp[0, 0]
        seen = (torch.arange(WIDTH, device=disp.device)[None] - disp >= 0) & (disp > 0.5)
        depth = torch.where(seen, self.K[0, 0] * self.baseline / disp.clamp(min=0.5), torch.zeros_like(disp))
        return depth.cpu().numpy().astype(np.float32)


def colour_depth(depth: np.ndarray, near: float = 0.4, far: float = 3.0) -> np.ndarray:
    """BGR picture: red near, blue far, black without depth."""
    out = cv2.applyColorMap((255 * (1 - np.clip((depth - near) / (far - near), 0, 1))).astype(np.uint8),
                            cv2.COLORMAP_TURBO)
    out[depth <= 0] = 0
    return out
