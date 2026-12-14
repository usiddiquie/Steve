"""The wrist RGB-D camera on the side of the Robotiq gripper (plain numpy).

Two cameras: the module constants below are the D405-like camera of the pick-place datasets (unchanged); ``CameraModel``
describes any pinhole camera by its intrinsics (as ROS ``camera_info`` gives them) and its mount, and ``D435I`` is
the real robot's camera (nominal numbers until the real ``camera_info`` and mount are measured).

The D405-like camera:

Mount: on ``ur5e_tool0`` (the flange; the approach direction is its +z, the fingers close along its x), 6.5 cm out
along tool +y, just past the gripper body (its collision spheres reach |y| <= 0.047 m), 2 cm down the approach axis
from the flange. That side keeps the fingers out of the way, since they open and close along x. The camera
is tilted towards the approach axis so that it looks at a point on it ~11 cm beyond the TCP: the fingertips are near
the bottom of the image and what lies under the gripper fills the rest.

Image: 128 x 128, 87 deg horizontal field of view (the D405's horizontal FOV; a square image has the same
vertically), RGB plus depth along the optical axis ("distance_to_image_plane"), clipped to ``DEPTH_MAX`` by whoever
uses it. Not in cuRobo's collision model: the camera sits 12 cm above the fingertips, so top-down grasps on a table
keep it clear.

Frames: ``mount_quat()`` is the camera frame in the ROS convention (x right, y down, z forward) relative to tool0,
as Isaac Lab's ``CameraCfg.OffsetCfg(convention="ros")`` wants it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from steve_il.planning import geometry as geo
from steve_il.robots import steve_names as n

MOUNT_LINK = n.EE_LINK  # ur5e_tool0
MOUNT_POS = (0.0, 0.065, 0.02)  # [m] in the tool0 frame
LOOK_AT = (0.0, 0.0, n.TCP_OFFSET_Z + 0.11)  # [m] tool0 frame: on the approach axis, beyond the TCP
WIDTH = HEIGHT = 128
HFOV_DEG = 87.0
CLIP = (0.01, 10.0)  # [m] near / far clipping plane of the renderer
DEPTH_MAX = 2.0  # [m] depth beyond this is clipped (D405-like short range)
DATA_TYPES = ("rgb", "distance_to_image_plane")


def mount_rotation(mount_pos=MOUNT_POS, look_at=LOOK_AT) -> np.ndarray:
    """3x3 rotation, columns = the camera's x (right), y (down), z (forward) axes in the tool0 frame."""
    p, t = np.asarray(mount_pos, dtype=float), np.asarray(look_at, dtype=float)
    z = (t - p) / np.linalg.norm(t - p)
    towards_axis = np.array([0.0, -np.sign(p[1]), 0.0])  # image "down" points at the gripper
    y = towards_axis - z * (towards_axis @ z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def mount_quat() -> np.ndarray:
    """(w, x, y, z) of the camera frame (ROS convention) in the tool0 frame."""
    return geo.quat_from_matrix(mount_rotation())


def project(point_tool0) -> tuple[float, float, float]:
    """Pixel (u right, v down) and depth of a point given in the tool0 frame (pinhole model of the same camera)."""
    r = mount_rotation()
    pc = r.T @ (np.asarray(point_tool0, dtype=float) - np.asarray(MOUNT_POS))
    f = (WIDTH / 2) / np.tan(np.radians(HFOV_DEG) / 2)
    return WIDTH / 2 + f * pc[0] / pc[2], HEIGHT / 2 + f * pc[1] / pc[2], float(pc[2])


def focal_and_aperture(focal_length: float = 2.0) -> tuple[float, float]:
    """(focal_length, horizontal_aperture) for Isaac's pinhole camera (only their ratio matters)."""
    return focal_length, 2 * focal_length * np.tan(np.radians(HFOV_DEG) / 2)


@dataclass(frozen=True)
class CameraModel:
    """A pinhole camera on the gripper: intrinsics at ``width`` x ``height`` (``camera_info``'s K), and its mount: the
    optical centre at ``mount_pos`` in the tool0 frame, the optical axis through ``look_at`` (tool0 frame), image
    "down" towards the gripper. ``min_depth`` / ``max_depth``: the depth sensor's range (closer / farther: no depth);
    the renderer itself sees everything, the range is applied to its depth by whoever uses it."""

    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    mount_pos: tuple[float, float, float]
    look_at: tuple[float, float, float]
    min_depth: float = 0.0
    max_depth: float = DEPTH_MAX
    clip: tuple[float, float] = CLIP

    def scaled(self, width: int, height: int) -> "CameraModel":
        """The same camera with its image resized to ``width`` x ``height`` (the policy's resolution)."""
        sx, sy = width / self.width, height / self.height
        return replace(self, name=f"{self.name}@{width}x{height}", width=width, height=height, fx=self.fx * sx,
                       fy=self.fy * sy, cx=(self.cx + 0.5) * sx - 0.5, cy=(self.cy + 0.5) * sy - 0.5)

    def intrinsic_matrix(self) -> list[float]:
        """Row-major 3x3 K (Isaac Lab's ``PinholeCameraCfg.from_intrinsic_matrix``)."""
        return [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]

    @property
    def hfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.width / 2 / self.fx)))

    @property
    def vfov_deg(self) -> float:
        return float(np.degrees(2 * np.arctan(self.height / 2 / self.fy)))

    def mount_rotation(self) -> np.ndarray:
        return mount_rotation(self.mount_pos, self.look_at)

    def mount_quat(self) -> np.ndarray:
        """(w, x, y, z) of the camera frame (ROS convention) in the tool0 frame."""
        return geo.quat_from_matrix(self.mount_rotation())

    def project(self, point_tool0) -> tuple[float, float, float]:
        """Pixel (u right, v down) and depth of a point given in the tool0 frame."""
        pc = self.mount_rotation().T @ (np.asarray(point_tool0, dtype=float) - np.asarray(self.mount_pos))
        return self.cx + self.fx * pc[0] / pc[2], self.cy + self.fy * pc[1] / pc[2], float(pc[2])

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def _d405_model() -> CameraModel:
    f = (WIDTH / 2) / np.tan(np.radians(HFOV_DEG) / 2)
    c = (WIDTH - 1) / 2
    return CameraModel("d405_like", WIDTH, HEIGHT, f, f, c, c, MOUNT_POS, LOOK_AT, min_depth=0.07)


D405 = _d405_model()  # the pick-place datasets' camera

# The real robot's camera: RealSense D435i, depth aligned to the colour stream, so the colour stream's intrinsics.
# Nominal 640 x 480 colour intrinsics (~55 x 42 deg); REPLACE with the robot's camera_info (K, width, height).
# The mount is a guess until measured: on the side of the gripper like the D405-like camera, a little further out
# (the D435i is bigger), looking at the same point on the approach axis. min_depth: the D435i's depth starts at
# ~0.28 m at 848 x 480 (less at lower depth resolutions); closer, the depth image has holes.
D435I_SENSOR = CameraModel("d435i_color", 640, 480, 615.0, 615.0, 319.5, 239.5, mount_pos=(0.0, 0.08, 0.02),
                           look_at=LOOK_AT, min_depth=0.28, max_depth=DEPTH_MAX)
D435I = D435I_SENSOR.scaled(128, 96)  # what the policy sees: the colour stream resized 5x, aspect ratio kept
