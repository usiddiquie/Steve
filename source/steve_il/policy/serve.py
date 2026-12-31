"""The approach_pick and approach_stack policies on the real robot, server side (``scripts/serve_policy.py``): wrist frames in, chunks out.
No sockets here (and no Isaac): the script feeds it the bridge's messages (``real/wire.py``).

The bridge streams every 10 Hz frame, also while the arm and the base move: the colour image as JPEG (640 x 480;
the masks are made at full resolution), the depth aligned to it already shrunk to the policy's 128 x 96, and the
robot's state at that moment (arm joints, gripper reading, the wheel odometry's body twist). Each frame goes
through ``SceneMasker`` (Grounding DINO + SAM 2 track the cube and the table frame by frame). When frames come
faster than they are masked (the detector searching, ~0.3 s a frame) only the newest waiting frame is masked and the
older ones are skipped (SAM 2 copes with gaps), so the lag never grows.

``act``: the policy's chunk from the two newest masked frames (``obs_horizon``; the first repeated at the start), as
in simulation (``scripts/eval_policy.py``): masks + depth -> ``data.masks_tensor`` (the policy's image mode:
approach_stack also has the red cube's mask; centre crop, depth nearer than
the camera's range dropped), low-dim = arm joints, the gripper reading as the simulated finger angle, base pose zero,
odometry twist. Answer: absolute arm joint targets, gripper closed, base twist [m/s, m/s, rad/s] (the policy's
normalised twist x ``SIM_MAX_SPEED``, scaled down as a whole to ``APPROACH_SPEED``: the collection's speed limit).


approach_pick_side (image mode ``masks_two``): every frame also has the tower camera's stereo image of that moment
(``tower_jpeg``), which goes through ``perception.tower_view.TowerView``: masks on every masked frame, depth only for the
frames an ``act`` looks at. The answer then has ``tower_gap``, the footprint's distance to the desk in the newest frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from steve_il.collect.dataset import MASK_CUBE, MASK_TABLE, MASK_TARGET
from steve_il.envs import approach_pick_scene as aps
from steve_il.envs.cabinet_scene import ARM_REST
from steve_il.perception.scene_masks import SearchTurns
from steve_il.planning import arm_ik
from steve_il.robots import base_limits as lim
from steve_il.robots import gripper as grip
from steve_il.robots import wrist_camera as wcam

from . import data as pdata
from . import rollout


def base_twist(action_base: np.ndarray, max_speed=aps.APPROACH_SPEED) -> np.ndarray:
    """The policy's normalised base actions [..., 3] -> body twist [m/s, m/s, rad/s]: clipped to +-1, times
    ``SIM_MAX_SPEED``, then scaled down as a whole (the direction kept) to within ``max_speed``."""
    t = np.clip(np.asarray(action_base, dtype=np.float64), -1, 1) * np.asarray(lim.SIM_MAX_SPEED)
    over = np.abs(t) / np.asarray(max_speed, dtype=np.float64)
    return t / np.maximum(1.0, over.max(axis=-1, keepdims=True))


TABLE_BAND = 0.30  # [m] table labels of the wrist camera at most this far from the table top's height (the floor: 0.72)
TABLE_DEPTH_BAND = 0.06  # [m] farther from it (glare on the desk, 2026-12-27: up to 16 cm): the depth is not used
TABLE_KEEP = 0.3  # less of the labels than this at that height: the tracker is on something else (the floor)


def table_at_height(labels: np.ndarray, depth_mm: np.ndarray, cam_T: np.ndarray, table_z: float,
                    cam=wcam.D435I) -> tuple[np.ndarray, np.ndarray, bool]:
    """The wrist camera's labels [h, w] with "table" only near the table top's height, the depth without the table's
    wrong readings (0: filled from around them, ``pdata.fill_depth_holes``), and whether the table's tracker is on the
    table. ``cam_T``: base_link <- colour optical frame. On 2026-12-26, no table in view, the detector took the
    carpet for "a white table." and SAM 2 tracked it. Pixels without depth keep their label (close up there is none)."""
    table = labels == MASK_TABLE
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    d = np.asarray(depth_mm, np.float64) / 1000
    p = np.stack([(u - cam.cx) / cam.fx * d, (v - cam.cy) / cam.fy * d, d], -1)
    z = p @ np.asarray(cam_T)[2, :3] + np.asarray(cam_T)[2, 3]
    known = table & (d > 0)
    off = known & (np.abs(z - table_z) > TABLE_BAND)
    out, depth = labels.copy(), np.array(depth_mm)
    if known.sum() >= 30 and off.sum() > (1 - TABLE_KEEP) * known.sum():
        out[table] = 0
        return out, depth, False
    out[off] = 0
    depth[known & (np.abs(z - table_z) > TABLE_DEPTH_BAND)] = 0
    return out, depth, True


CUBE_HALF = 0.025  # [m]
OPEN_MAX = 0.1  # [rad] gripper reading: open, so the cube (if tracked) stands on the table


def cube_on_table(labels: np.ndarray, cam_T: np.ndarray, table_z: float, cam=wcam.D435I) -> np.ndarray | None:
    """The cube's centre [3] in base_link from the wrist camera's labels [h, w], the cube standing on the table; None if
    it is not wholly in view (or tiny)."""
    v, u = np.nonzero(labels == MASK_CUBE)
    if len(u) < 10 or u.min() == 0 or v.min() == 0 or u.max() == cam.width - 1 or v.max() == cam.height - 1:
        return None
    T = np.asarray(cam_T, np.float64)
    ray = T[:3, :3] @ [(u.mean() - cam.cx) / cam.fx, (v.mean() - cam.cy) / cam.fy, 1.0]
    if ray[2] > -0.1:
        return None
    return T[:3, 3] + ray * (table_z + CUBE_HALF - T[2, 3]) / ray[2]


def decode_jpeg(data: np.ndarray) -> np.ndarray:
    import cv2

    bgr = cv2.imdecode(np.asarray(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("not a JPEG image")
    return bgr[..., ::-1].copy()


BODY = np.array([0.45, 0.45])  # [m] base_link, |x| and |y|: the robot itself (its left edge at y 0.29); the handle is at y > 0.65


def handle_seen_at(labels: np.ndarray, depth_mm: np.ndarray, arm_q: np.ndarray, cam=wcam.D435I) -> np.ndarray | None:
    """Where in base_link [m] the wrist camera has the red handle (its labels' median point), or None."""
    v, u = np.nonzero((labels == MASK_TARGET) & (depth_mm > 0))
    if len(v) < 3:
        return None
    d = depth_mm[v, u] / 1000.0
    p = np.median(np.stack([(u - cam.cx) / cam.fx * d, (v - cam.cy) / cam.fy * d, d], 1), 0)
    T = arm_ik.fk(np.asarray(arm_q, np.float64)) @ np.linalg.inv(arm_ik._TOOL)  # tool0 in base_link
    x = T[:3, 3] + T[:3, :3] @ (cam.mount_rotation() @ p + np.asarray(cam.mount_pos))
    return x


def on_the_robot(labels: np.ndarray, depth_mm: np.ndarray, arm_q: np.ndarray) -> bool:
    """True if what the wrist camera has as the red handle lies on the robot. On 2026-12-31, the arm at rest, the detector
    took a red battery terminal in the robot's open side for it."""
    x = handle_seen_at(labels, depth_mm, arm_q)
    return x is not None and bool((np.abs(x[:2]) < BODY).all())


# [rad] the simulated finger_joint of a closed, empty gripper. In the door tasks' demonstrations it is above 0.77 in 98 % of the
# steps in which the door moves (the handle presses on the fingers) and hardly ever before; the real reading is the same with and
# without a push and maps to 0.80. Told 0.80 while closed the policy approached as if it were pushing: 11 of 50 in simulation and the
# first real run (2026-12-31); told 0.748, the push included, 49 of 50.
CLOSED_EMPTY = grip.CLOSED_JOINTS["finger_joint"]
TIP = 0.033  # [m] the closed fingertips past the TCP (cabinet_expert.TIP)
OPEN_TIP = 0.019  # ... and the open ones (cabinet_expert.OPEN_TIP)
HANDLE_ZONE = np.array([0.55, 0.60]), np.array([1.10, 1.00])  # [m] y and z in base_link where the red handle can be
RED_MIN = 40  # [px] of the wrist image


def red_handle_box(rgb: np.ndarray, depth_mm: np.ndarray, arm_q: np.ndarray) -> list[float] | None:
    """The box (x0, y0, x1, y1) around the largest red spot in the wrist image if it lies where the cabinet's handle can be:
    a hint for the tracker. In the first real run the detector found the handle only once most of it was in view, five
    decisions later than the simulated masks have it."""
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 168)) & (hsv[..., 1] > 100) & (hsv[..., 2] > 50)).astype(np.uint8)
    n, spots, stats, _ = cv2.connectedComponentsWithStats(red)
    if n < 2:
        return None
    k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    if stats[k, cv2.CC_STAT_AREA] < RED_MIN:
        return None
    small = cv2.resize((spots == k).astype(np.float32), depth_mm.shape[::-1], interpolation=cv2.INTER_AREA) > 0.2
    at = handle_seen_at(small * np.uint8(MASK_TARGET), depth_mm, arm_q)
    if at is None or (at[1:] < HANDLE_ZONE[0]).any() or (at[1:] > HANDLE_ZONE[1]).any():
        return None
    x, y, w, h = stats[k, :4]
    return [float(x), float(y), float(x + w), float(y + h)]


YELLOW_LO, YELLOW_HI, YELLOW_MIN = (10, 70, 25), (42, 255, 255), 0.15  # OpenCV's HSV; this much of the mask at least


def is_yellow(labels: np.ndarray, rgb: np.ndarray) -> bool:
    """Whether what is labelled as the yellow box has its colour. In the first real run (2026-12-31) the detector took the
    robot's white side and the black gripper for the box: 0 % yellow, the box in four real pictures 35 to 84 %."""
    import cv2

    box = labels == MASK_CUBE
    if not box.any():
        return True
    small = cv2.resize(rgb, labels.shape[::-1], interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[box]
    return float(((hsv >= YELLOW_LO) & (hsv <= YELLOW_HI)).all(1).mean()) >= YELLOW_MIN


@dataclass
class Frame:
    index: int
    depth_mm: np.ndarray  # [96, 128] uint16
    arm_q: np.ndarray  # [6]
    gripper_reading: float  # [rad] the real gripper's joint
    odom: np.ndarray  # [3] body twist (vx, vy, wz) from the wheel odometry
    jpeg: np.ndarray | None = None  # dropped once masked
    cam_T: np.ndarray | None = None  # [4, 4] base_link <- the wrist camera's colour optical frame
    labels: np.ndarray | None = None  # [96, 128] uint8, once masked
    tower_jpeg: np.ndarray | None = None  # dropped once masked
    tower: tuple | None = None  # TowerView.track's, until ``TowerView.finish``
    tower_seen: tuple | None = None  # labels [144, 256], depth [mm] [144, 256], gap (table_gap.measure)
    tower_states: dict | None = None
    states: dict | None = None  # the trackers' states (tracker.SEARCHING / DETECTED / TRACKED)


class ApproachSession:
    """One robot run: ``reset``, then ``add_frame`` per frame and ``act`` when the bridge wants a chunk."""

    def __init__(self, policy, masker, device, generator: torch.Generator | None = None,
                 flow_steps: int | None = None, decode=decode_jpeg, fill_holes: bool = True, samples: int = 1,
                 tower=None, hold_back: float = 0.0, door_gap: float = 0.0, box_stop: float | None = None):
        self.two = policy.cfg.image_mode in pdata.TWO_CAMERAS
        self.cabinet = policy.cfg.image_mode == "masks_cabinet"  # box and handle, no table, the base stands still
        if self.two != (tower is not None):
            raise ValueError(f"a {policy.cfg.image_mode} policy {'needs a' if self.two else 'has no'} tower camera")
        self.tower = tower
        self.policy, self.masker, self.dev = policy, masker, device
        self.fill_holes = fill_holes  # depth holes inside the masks filled (pdata.fill_depth_holes)
        self.gen, self.flow_steps, self.decode = generator, flow_steps, decode
        self.turns = SearchTurns({"open_door": "target", "close_door": "target", "shelf_pick": "cube"}.get(policy.cfg.task))  # the cabinet tasks'
        self.hold_back = hold_back  # [m] every arm target this far back along the hand's axis. (Telling the policy a hand that
        # reaches further instead changes nothing: it keeps its distance by the images)
        self.box_stop, self.box = box_stop, None  # [m] the TCP no further than this behind the box's measured centre (rollout.stop_at_box)
        self.door_gap, self.door = door_gap, None  # [m] the fingertips no closer to the door's face, as ``where`` last measured it
        self.samples = samples  # chunks sampled per act; the one that carries on the last runs (rollout.pick_sample)
        self.reset()

    def reset(self, reference=None) -> None:
        """``reference``: what ``where`` measured before the run, for a policy that is told (``PolicyConfig.reference``)."""
        self.reference = None if reference is None else np.asarray(reference, np.float32)
        self.masker.reset()
        self.turns.reset()
        if self.two:
            self.tower.reset()
        self.waiting: list[Frame] = []  # received, not masked yet (oldest first)
        self.masked: list[Frame] = []  # the newest obs_horizon masked frames
        self.skipped = 0  # frames never masked (the masker behind)
        self.mask_ms = 0.0
        self.tail: np.ndarray | None = None  # the last chunk's arm targets after its executed steps
        self.bounds = None  # cabinet_full: both boundaries, each in its part of the task (rollout.CabinetBounds)
        if self.policy.cfg.task == "cabinet_full" and self.door_gap and self.box_stop is not None:
            self.bounds = rollout.CabinetBounds(self.door_gap, self.box_stop, TIP, OPEN_TIP, ARM_REST)

    def add_frame(self, msg: dict) -> None:
        f = Frame(int(msg["index"]), np.asarray(msg["depth_mm"]), np.asarray(msg["arm_q"], np.float64),
                  float(msg["gripper_reading"]), np.asarray(msg["odom"], np.float64), jpeg=msg["jpeg"],
                  tower_jpeg=msg["tower_jpeg"] if self.two else None, cam_T=msg["cam_T"] if self.two else None)
        if self.masked and f.index <= self.masked[-1].index or self.waiting and f.index <= self.waiting[-1].index:
            raise ValueError(f"frame {f.index} after a newer one")
        self.waiting.append(f)

    def mask_newest(self) -> bool:
        """Masks the newest waiting frame (the older waiting ones are skipped); False if none waits."""
        if not self.waiting:
            return False
        f, self.skipped = self.waiting[-1], self.skipped + len(self.waiting) - 1
        self.waiting = []
        t0 = time.perf_counter()
        turns = self.turns({"wrist": self.masker, "tower": self.tower.masker}) if self.cabinet else {}
        rgb = self.decode(f.jpeg)
        hint = red_handle_box(rgb, f.depth_mm, f.arm_q) if self.cabinet and self.masker.target.searching else None
        if hint is not None:
            _, f.labels, f.states = self.masker.step(rgb, hints={"target": hint}, search=turns["wrist"] | {"target"})
        else:
            _, f.labels, f.states = self.masker.step(rgb, search=turns["wrist"]) if turns else self.masker.step(rgb)
        if self.two:
            cube = None  # for the tower camera's tracker, should its detector not find it (white side, white desk)
            if not self.cabinet and f.states["cube"] and f.gripper_reading < OPEN_MAX:
                cube = cube_on_table(f.labels, f.cam_T, self.tower.table_z)
            f.tower, f.tower_states = self.tower.track(self.decode(f.tower_jpeg)[..., ::-1], cube,
                                                        **({"search": turns["tower"]} if turns else {}))  # RGB -> BGR
            f.tower_jpeg = None
            on_table = True
            if not self.cabinet:
                f.labels, f.depth_mm, on_table = table_at_height(f.labels, f.depth_mm, f.cam_T, self.tower.table_z)
            if not on_table:
                self.masker.table.reset()  # search again
                f.states = {**f.states, "table": 0}
            if self.cabinet and not is_yellow(f.labels, rgb):
                f.labels = np.where(f.labels == MASK_CUBE, 0, f.labels)
                self.masker.cube.reset()  # search again
                f.states = {**f.states, "cube": 0}
            if self.cabinet and on_the_robot(f.labels, f.depth_mm, f.arm_q):
                f.labels = np.where(f.labels == MASK_TARGET, 0, f.labels)
                self.masker.target.reset()  # search again
                f.states = {**f.states, "target": 0}
        self.mask_ms = (time.perf_counter() - t0) * 1000
        f.jpeg = None
        self.masked = (self.masked + [f])[-self.policy.cfg.obs_horizon:]
        return True

    def observation(self) -> tuple[torch.Tensor, torch.Tensor, list[Frame]]:
        """Images [1, To, 3, h, w] and low-dim [1, To, LOWDIM_DIM] of the newest masked frames (the first repeated
        while there are fewer), and those frames."""
        cfg = self.policy.cfg
        if not self.masked:
            raise RuntimeError("no frame masked yet")
        frames = [self.masked[0]] * (cfg.obs_horizon - len(self.masked)) + self.masked
        mask = torch.as_tensor(np.stack([f.labels for f in frames]), device=self.dev)
        depth = torch.as_tensor(np.stack([f.depth_mm for f in frames]).astype(np.int32), device=self.dev)
        if cfg.min_depth_mm:
            depth = torch.where(depth < cfg.min_depth_mm, torch.zeros_like(depth), depth)
        mask, depth = pdata.center_crop(mask, cfg.crop, h_axis=-2), pdata.center_crop(depth, cfg.crop, h_axis=-2)
        if self.fill_holes:  # the D435i's stereo shadow along the gripper (pdata.fill_depth_holes)
            if self.cabinet:
                depth = pdata.drop_far_readings(mask, depth, MASK_CUBE)
            depth = pdata.fill_depth_holes(mask, depth, labels=(MASK_CUBE, MASK_TARGET) if self.cabinet else (MASK_TABLE,))
        images = pdata.masks_tensor(cfg.image_mode, mask, depth)[None]
        if self.two:
            for f in frames:
                if f.tower_seen is None:
                    f.tower_seen, f.tower = self.tower.finish(f.tower), None
            mask, depth = (torch.as_tensor(np.stack([f.tower_seen[k] for f in frames]).astype(np.int32), device=self.dev)
                           for k in (0, 1))
            mask, depth = (pdata.center_crop(x, cfg.crop_tower, h_axis=-2) for x in (mask, depth))
            images = (images, pdata.tower_image_tensor(mask, depth, cfg.image_mode, cfg.cabinet_depth)[None])
        arm_q = np.stack([f.arm_q for f in frames]).astype(np.float32)
        finger = np.array([[grip.sim_angle_from_real(f.gripper_reading)] for f in frames], np.float32)
        if self.cabinet:
            finger = np.minimum(finger, CLOSED_EMPTY)
        low = pdata.lowdim_obs(arm_q, finger, np.zeros((len(frames), 3), np.float32),
                               np.stack([f.odom for f in frames]).astype(np.float32))
        if cfg.joints_only:
            low = low[:, : pdata.JOINTS_DIM]
        if cfg.reference:
            if self.reference is None or self.reference.shape != (pdata.REFERENCE,) or not np.isfinite(self.reference).all():
                raise RuntimeError("this policy needs the measured start position (reference)")
            low = np.concatenate([low, np.tile(self.reference, (len(low), 1))], axis=1)
        return images, torch.as_tensor(low, device=self.dev)[None], frames

    def measured(self, where: dict) -> None:
        """Before a run: ``where``'s answer. The door's face behind the handle and its heading, if both were found."""
        door = (float(where["handle"][0]), float(where["front"][0])), float(where["front"][1])
        if np.isfinite([*door[0], door[1]]).all():
            self.door = door
        box = (float(where["box"][0]), float(where["box"][1])), float(where["front"][1])
        if np.isfinite([*box[0], box[1]]).all():
            self.box = box

    def act(self) -> dict:
        """The chunk's ``n_action_steps`` steps from the newest masked frames (masks the newest waiting one first)."""
        self.mask_newest()
        t0 = time.perf_counter()
        images, low, frames = self.observation()
        cfg = self.policy.cfg
        S = self.samples
        with torch.no_grad():
            images = (tuple(x.repeat_interleave(S, 0) for x in images) if self.two else images.repeat_interleave(S, 0))
            chunks = self.policy.sample(images, low.repeat_interleave(S, 0),
                                        steps=self.flow_steps, generator=self.gen).float().cpu().numpy()
        chunks = pdata.absolute(chunks, np.repeat(frames[-1].arm_q.astype(np.float32)[None], S, axis=0))
        k = rollout.pick_sample(chunks[:, :, pdata.ARM], self.tail, cfg.n_action_steps)
        self.tail = chunks[k, cfg.n_action_steps:, pdata.ARM].astype(np.float64)
        chunk = chunks[k]
        measured = self.tower.measure(*frames[-1].tower_seen[:2]) if cfg.task == "cabinet_full" else None
        if self.bounds is not None:
            q, is_open = frames[-1].arm_q, frames[-1].gripper_reading < OPEN_MAX
            m = measured
            self.bounds.seen(q, is_open, (m["handle"][0], m["front"][0]), m["front"][1], m["box"])
            chunk = self.bounds.apply(chunk, q, is_open, cfg.n_action_steps)
        elif self.box_stop is not None and cfg.task != "cabinet_full":
            if self.box is None:
                raise RuntimeError("the box has not been measured (where)")
            chunk = rollout.stop_at_box(chunk, frames[-1].arm_q, *self.box, self.box_stop, cfg.n_action_steps,
                                        frames[-1].gripper_reading < OPEN_MAX)
        chunk = chunk[: cfg.n_action_steps]
        if self.hold_back:
            chunk = chunk.astype(np.float64)
            chunk[:, pdata.ARM] = arm_ik.along_tool(chunk[:, pdata.ARM], -self.hold_back)
        if self.door_gap and self.bounds is None:
            if self.door is None:
                raise RuntimeError("the door has not been measured (where)")
            chunk = chunk.astype(np.float64)
            chunk[:, pdata.ARM] = arm_ik.keep_off(chunk[:, pdata.ARM], *self.door, self.door_gap, TIP)
        last = frames[-1]
        extra = {}
        if self.two:
            gap = last.tower_seen[2]
            extra = {"tower_gap": np.float64(gap["gap"] if gap["ok"] else np.nan),
                     "tower_labels": np.stack([f.tower_seen[0] for f in frames]),
                     "tower_depth_mm": np.stack([f.tower_seen[1] for f in frames]),
                     "tower_cube_state": np.int64(last.tower_states["cube"]),
                     "tower_table_state": np.int64(last.tower_states.get("table", -1)),
                     "tower_target_state": np.int64(last.tower_states.get("target", -1))}
            if cfg.task == "cabinet_full":  # for the bridge's checks on the base's way only: the policy is not told
                extra |= {"handle": measured["handle"], "front": measured["front"]}
                if self.bounds is not None:
                    box = self.bounds.box
                    extra |= {"door_done": np.bool_(self.bounds.door_done), "box": np.full(2, np.nan) if box is None else box}
        return {**extra, "arm": chunk[:, pdata.ARM].astype(np.float64), "closed": chunk[:, pdata.GRIPPER] > 0.5,
                "twist": base_twist(chunk[:, pdata.BASE]), "frames": np.array([f.index for f in frames]),
                "labels": np.stack([f.labels for f in frames]),
                "cube_state": np.int64(last.states["cube"]), "table_state": np.int64(last.states.get("table", -1)),
                "target_state": np.int64(last.states.get("target", -1)),
                "skipped": np.int64(self.skipped), "mask_ms": np.float64(self.mask_ms),
                "ms": np.float64((time.perf_counter() - t0) * 1000)}
