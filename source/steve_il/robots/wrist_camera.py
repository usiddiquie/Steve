"""The wrist RGB-D camera: a RealSense D405-like camera on the side of the Robotiq gripper (plain numpy).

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


def mount_rotation() -> np.ndarray:
    """3x3 rotation, columns = the camera's x (right), y (down), z (forward) axes in the tool0 frame."""
    p, t = np.asarray(MOUNT_POS, dtype=float), np.asarray(LOOK_AT, dtype=float)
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
