"""The policy's tower-camera image on the real robot (approach_pick_side): a raw ZED 2i stereo frame -> the cube and
table labels and the depth, 256 x 144, as ``scripts/render_dataset.py`` makes them in simulation.

Rectified left image, always the part ``tower_camera.VIEW`` of it; Grounding DINO + SAM 2 on that part
(``scene_masks.SceneMasker``); Fast-FoundationStereo's depth. The table's label is kept only at the table top's height
(``TABLE_BAND``): SAM 2 takes the desk's legs along, the simulated desk has none.

On the pictures of 2026-12-26 (4 arrangements of the cubes, exposure 496, gain 102: ``real/zed_exposure.py``) the green
cube was the detector's best box every time, 0.53-0.80; with the camera's automatic exposure the desk is overexposed and
only the cubes' tops can be seen.
"""

from __future__ import annotations

from dataclasses import replace

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "real"))
import table_gap  # noqa: E402  (shared with the robot, which has no steve_il)

from ..collect.dataset import MASK_CUBE, MASK_TABLE, MASK_TARGET
from ..envs.approach_pick_side_scene import SIDE_HALF_WIDTH, SIDE_REACH
from ..robots import tower_camera as tcam
from .scene_masks import BOX, CABINET, CUBE, HANDLE, TABLE, SceneMasker

SIZE = (tcam.WIDTH, tcam.HEIGHT)
TABLE_BAND = 0.05  # [m] table labels at most this far from the table top's height
# the cube: 5-12 px of 256 wide, so at most 1 % of the view; the scores: see above
CUBE_TOWER = replace(CUBE, box_threshold=0.42, max_area_frac=0.02, min_area=60)
TABLE_TOWER = replace(TABLE, min_area=4000)


def heights(depth_m: np.ndarray, cam=tcam.ZED, tower_in_base: np.ndarray | None = None) -> np.ndarray:
    """Height [m] above the floor (base_link z) of every pixel of a depth image of ``cam``; NaN without depth."""
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    d = np.where(depth_m > 0, depth_m, np.nan)
    p = np.stack([(u - cam.cx) / cam.fx * d, (v - cam.cy) / cam.fy * d, d], -1) @ cam.mount_rotation().T
    return p[..., 2] + cam.mount_pos[2] + TOWER_FOOT_Z


TOWER_FOOT_X = -0.115  # [m] camera_tower_link in base_link
TOWER_FOOT_Z = tcam.FOOT_Z  # [m] camera_tower_link above base_link


def _front_from_camera() -> np.ndarray:
    """The rectified left eye's pose [4, 4] in the front frame (base_link turned so that x points to the robot's right)."""
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = turn @ tcam.ZED.mount_rotation()
    T[:3, 3] = turn @ (np.array(tcam.ZED.mount_pos) + [TOWER_FOOT_X, 0, TOWER_FOOT_Z])
    return T


FRONT_FROM_CAMERA = _front_from_camera()
VIEW_CAM = tcam.cropped(tcam.ZED_LEFT, *tcam.VIEW)  # the images SAM 2 gets
CUBE_HALF = 0.025  # [m]
CORNERS = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
BOX_MARGIN = 4  # [px] around the cube's box in VIEW_CAM (the two cameras agree to 1 cm; 25 px cube at the start)


def cube_box(centre) -> list[float] | None:
    """The box (x0, y0, x1, y1) in ``VIEW_CAM`` of the cube with its centre at this base_link point; None if it is not
    wholly in view."""
    c = np.asarray(centre, float) - [TOWER_FOOT_X, 0, TOWER_FOOT_Z]
    p = np.array([VIEW_CAM.project(c + CUBE_HALF * np.array(s)) for s in CORNERS])
    if p[:, 2].min() < 0.2:
        return None
    x0, y0, x1, y1 = *(p[:, :2].min(0) - BOX_MARGIN), *(p[:, :2].max(0) + BOX_MARGIN)
    return [x0, y0, x1, y1] if x0 >= 0 and y0 >= 0 and x1 < VIEW_CAM.width and y1 < VIEW_CAM.height else None


class TowerView:
    """``reset`` at the start of a run, then ``step`` on every frame, in order."""

    VIEW = tcam.VIEW  # the part of the rectified left image the policy sees

    def __init__(self, rectifier, stereo, masker: SceneMasker, table_z: float):
        self.rectifier, self.stereo, self.masker, self.table_z = rectifier, stereo, masker, table_z

    @classmethod
    def load(cls, detector, segmenter, table_z: float, scale: float = 0.5) -> TowerView:
        """The detector and SAM 2 are shared with the wrist camera's masker."""
        from .zed_depth import Rectifier, StereoDepth

        rect = Rectifier()
        return cls(rect, StereoDepth(rect, scale=scale), SceneMasker(detector, segmenter, cube=CUBE_TOWER,
                                                                     table=TABLE_TOWER, size=SIZE), table_z)

    def reset(self) -> None:
        self.masker.reset()

    def track(self, both: np.ndarray, cube=None, search: set[str] | None = None) -> tuple[tuple, dict]:
        """The masks only (every frame, in order): what ``finish`` needs, and the tracker states. ``cube``: its centre in
        base_link as the wrist camera sees it, or None: where to look if the detector does not find it. ``search``: see
        ``SceneMasker.step``."""
        left, right = self.rectifier(both)
        x, y, w, h = self.VIEW
        box = None if cube is None else cube_box(cube)
        _, labels, states = self.masker.step(left[y:y + h, x:x + w, ::-1].copy(), None if box is None else {"cube": box},
                                             search)
        return (left, right, labels), states

    def finish(self, tracked: tuple) -> tuple[np.ndarray, np.ndarray, dict]:
        """The depth (the slow part, only for the frames the policy looks at) -> labels, depth [mm], ``gap``."""
        left, right, labels = tracked
        depth = self.stereo(left, right)
        x, y, w, h = self.VIEW
        k = w // tcam.WIDTH
        small = depth[y:y + h, x:x + w][k // 2::k, k // 2::k]  # the middle pixel of each 3 x 3, as the renderer samples
        return (self.clean(labels, small), np.clip(small * 1000, 0, 65534).round().astype(np.uint16),
                self.gap_from_depth(depth))

    def step(self, both: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """[720, 2560, 3] BGR left | right -> labels [144, 256] uint8, depth [mm] [144, 256] uint16, tracker states."""
        tracked, states = self.track(both)
        labels, depth, _ = self.finish(tracked)
        return labels, depth, states

    def gap(self, both: np.ndarray) -> dict:
        """``table_gap.measure`` on one stereo frame (no masks): the footprint's right edge to the desk's front edge."""
        return self.gap_from_depth(self.stereo(*self.rectifier(both)))

    def gap_from_depth(self, depth_m: np.ndarray, every: int = 2) -> dict:
        K = self.stereo.K.astype(float).copy()
        K[:2] /= every  # every 2nd pixel, the first one kept
        return table_gap.measure(depth_m[::every, ::every], K, FRONT_FROM_CAMERA, self.table_z, front_x=SIDE_REACH,
                                 half_width=SIDE_HALF_WIDTH)

    def clean(self, labels: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        z = heights(depth_m)
        off = np.isfinite(z) & (np.abs(z - self.table_z) > TABLE_BAND)
        out = labels.copy()
        out[(labels == MASK_TABLE) & off] = 0
        return out


BOX_DEPTH = 0.144  # [m] the Corny box, away from the robot


class CabinetView(TowerView):
    """The tower camera turned to the left, for open_door and shelf_pick: the box and the red handle, no table, no gap;
    ``cabinet``: the rest of the cabinet too, as ``MASK_TABLE`` (``PolicyConfig.cabinet_depth``). ``full``: cabinet_full's
    wider view."""

    VIEW = tcam.LEFT_VIEW
    cam = tcam.ZED_CABINET

    @classmethod
    def load(cls, detector, segmenter, scale: float = 0.5, cabinet: bool = False,
             full: bool = False) -> CabinetView:
        from .zed_depth import Rectifier, StereoDepth

        rect = Rectifier()
        view = cls(rect, StereoDepth(rect, scale=scale),
                   SceneMasker(detector, segmenter, cube=BOX, table=CABINET if cabinet else None, target=HANDLE, size=SIZE), None)
        if full:
            view.VIEW, view.cam = tcam.FULL_VIEW, tcam.ZED_FULL
        return view

    def clean(self, labels: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        return labels

    def where(self, both: np.ndarray) -> dict[str, np.ndarray]:
        """``box`` and ``handle``: their centres in base_link [m] from one stereo frame (NaN: not found), and ``front``: the
        cabinet's front (``cabinet_front``). For the check before a run, the arm's limits during it and the policy's
        reference."""
        self.reset()
        labels, depth, _ = self.step(both)
        self.reset()
        return self.measure(labels, depth)

    def measure(self, labels: np.ndarray, depth_mm: np.ndarray) -> dict[str, np.ndarray]:
        """``where`` from a frame's finished labels and depth."""
        out = locate(labels, depth_mm, self.cam)
        return {**out, "front": cabinet_front(depth_mm, out["handle"], self.cam)}

    def gap_from_depth(self, depth_m: np.ndarray, every: int = 2) -> dict:
        return {"ok": False, "why": "the base stands still"}


def points(depth_mm: np.ndarray, cam=tcam.ZED_CABINET) -> np.ndarray:
    """[H, W, 3] in base_link from the policy's tower image."""
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    d = depth_mm / 1000.0
    p = np.stack([(u - cam.cx) / cam.fx * d, (v - cam.cy) / cam.fy * d, d], -1) @ cam.mount_rotation().T
    return p + np.array(cam.mount_pos) + [TOWER_FOOT_X, 0, TOWER_FOOT_Z]


FRONT_Z, FRONT_LEFT, FRONT_RIGHT = (0.25, 0.88), 0.52, 0.05  # [m] the right door's face: height, and x around its handle. Not the
# left door too: shut, it is 2 cm further back, and one plane through both is 2 to 3 degrees off (robot, 2026-12-31)
FRONT_FIT, FRONT_MIN = 0.008, 0.4  # [m] from the plane; so much of the points near the handle's distance must be on it


def cabinet_front(depth_mm: np.ndarray, handle: np.ndarray, cam=tcam.ZED_CABINET) -> np.ndarray:
    """The door's face from the depth: its y in base_link [m] at the handle's x, and its heading [rad]; NaN if there is no
    such plane. On three exposures of 2026-12-27 it was the same to 1 mm and 0.1 degrees."""
    none = np.full(2, np.nan)
    if not np.isfinite(handle).all():
        return none
    p = points(depth_mm, cam)[depth_mm > 0]
    x, y = p[:, 0] - handle[0], p[:, 1] - handle[1]
    p = np.stack([x, y], 1)[(np.abs(y - 0.03) < 0.12) & (p[:, 2] > FRONT_Z[0]) & (p[:, 2] < FRONT_Z[1])
                            & (x > -FRONT_LEFT) & (x < FRONT_RIGHT)]
    if len(p) < 200:
        return none
    rng, best = np.random.default_rng(0), None
    for _ in range(300):
        a, b = p[rng.integers(len(p), size=2)]
        if abs(a[0] - b[0]) < 0.2 or abs(b[1] - a[1]) > 0.2 * abs(b[0] - a[0]):
            continue
        on = np.abs(p[:, 1] - a[1] - (b[1] - a[1]) / (b[0] - a[0]) * (p[:, 0] - a[0])) < FRONT_FIT
        if best is None or on.sum() > best.sum():
            best = on
    if best is None or best.mean() < FRONT_MIN:
        return none
    k, y0 = np.polyfit(*p[best].T, 1)
    return np.array([handle[1] + y0, np.arctan(k)])


def locate(labels: np.ndarray, depth_mm: np.ndarray, cam=tcam.ZED_CABINET) -> dict[str, np.ndarray]:
    """The centres in base_link of the box (its front face, seen from the robot's left side, plus half its depth) and of
    the handle's bar, from the policy's tower image."""
    p = points(depth_mm, cam)
    out = {}
    for name, label in (("box", MASK_CUBE), ("handle", MASK_TARGET)):
        q = p[(labels == label) & (depth_mm > 0)]
        out[name] = np.full(3, np.nan)
        if len(q) < 15:
            continue
        front = np.percentile(q[:, 1], 15, method="lower")  # a pixel's own: between two groups there may be none (robot, 2026-12-31)
        q = q[np.abs(q[:, 1] - front) < 0.03]
        z = (q[:, 2].min() + q[:, 2].max()) / 2
        out[name] = np.array([np.median(q[:, 0]), front + (BOX_DEPTH / 2 if name == "box" else 0.0), z])
    return out
