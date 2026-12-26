"""The tower camera (plain numpy): the left eye of the ZED 2i on the tower behind the arm, looking to the robot's
right (-y), ~29 deg down, on the robot since 2026-12-26.

``ZED_LEFT``: the *rectified* left image, 1280 x 720, as ``perception.zed_depth.Rectifier`` makes it (the depth is in
that camera too); its mount in ``camera_tower_link`` from the calibration of 2026-12-26 (ChArUco board in 6 places,
2 mm / 0.1 deg; ``steve_minimal.urdf`` has the unrectified eye, 0.46 deg turned from this).

``ZED``: what the policy sees: always the same part of that image (``VIEW``: x, y, width, height), shrunk to 256 x 144.
The 5 cm cube is 5 px wide at the start (3.2 with the whole image) and 12 at the stop; the cube never leaves it
(``tests/test_approach_pick_side.py``).
"""

from __future__ import annotations

from dataclasses import replace

from steve_il.robots.wrist_camera import CameraModel

MOUNT_LINK = "camera_tower_link"
MOUNT_POS = (0.04188, -0.03296, 0.44563)  # [m] in MOUNT_LINK
MOUNT_XYZW = (0.001158, 0.863686, -0.503966, 0.007944)  # optical frame, ROS order
# [m] the arm's own links are nearer than this at times; only the table's and the cube's depth is used
ZED_LEFT = CameraModel("zed2i_left_rect", 1280, 720, 534.907, 534.907, 616.521, 345.861, mount_pos=MOUNT_POS,
                       mount_wxyz=(MOUNT_XYZW[3], *MOUNT_XYZW[:3]), min_depth=0.35, max_depth=3.0)
VIEW = (102, 125, 768, 432)  # x, y, width, height in ZED_LEFT: 3 of its pixels are one of the policy's
WIDTH, HEIGHT = 256, 144


def cropped(cam: CameraModel, x: int, y: int, w: int, h: int) -> CameraModel:
    """The camera whose image is the part ``x .. x + w``, ``y .. y + h`` of ``cam``'s."""
    return replace(cam, name=f"{cam.name}[{x},{y},{w},{h}]", width=w, height=h, cx=cam.cx - x, cy=cam.cy - y)


ZED = cropped(ZED_LEFT, *VIEW).scaled(WIDTH, HEIGHT)
