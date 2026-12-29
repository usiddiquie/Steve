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


# since 2026-12-27 the tower is turned round: it looks to the robot's left (+y), 29.3 deg down; calibration of that day
# (board in 3 places + 1 to check: 2.3 mm). The policies for the cabinet use this one, ``ZED`` above is the right side's
LEFT_MOUNT_POS = (-0.07427, 0.03936, 0.43606)  # [m] in MOUNT_LINK
LEFT_MOUNT_XYZW = (0.862865, 0.006298, 0.004947, -0.505370)  # the rectified left eye
ZED_LEFT_SIDE = replace(ZED_LEFT, name="zed2i_left_rect_left_side", mount_pos=LEFT_MOUNT_POS,
                        mount_wxyz=(LEFT_MOUNT_XYZW[3], *LEFT_MOUNT_XYZW[:3]))
FOOT_Z = 0.35 + 0.416  # [m] MOUNT_LINK above base_link, i.e. the floor (steve_minimal.urdf: cabinet_joint, camera_tower_joint)
WIDE_TASKS = ("cabinet_full", "close_door")  # with ``FULL_VIEW`` (and ``policy.data.FULL_DEPTH``)
FULL_VIEW = (210, 60, 1024, 576)  # cabinet_full: handle, opening and the box on top from every start (0.40 .. 1.15 m away)
LEFT_VIEW = (400, 170, 768, 432)  # the closed door's handle, the opening and the shelf, from 0.45 to 0.79 m away


def cropped(cam: CameraModel, x: int, y: int, w: int, h: int) -> CameraModel:
    """The camera whose image is the part ``x .. x + w``, ``y .. y + h`` of ``cam``'s."""
    return replace(cam, name=f"{cam.name}[{x},{y},{w},{h}]", width=w, height=h, cx=cam.cx - x, cy=cam.cy - y)


ZED = cropped(ZED_LEFT, *VIEW).scaled(WIDTH, HEIGHT)
ZED_CABINET = cropped(ZED_LEFT_SIDE, *LEFT_VIEW).scaled(WIDTH, HEIGHT)
ZED_FULL = cropped(ZED_LEFT_SIDE, *FULL_VIEW).scaled(WIDTH, HEIGHT)


def cabinet_camera(task: str) -> CameraModel:
    """The tower camera's picture of a cabinet task."""
    return ZED_FULL if task in WIDE_TASKS else ZED_CABINET


def centred(cam: CameraModel) -> tuple[CameraModel, tuple[int, int]]:
    """Isaac's renderer puts the principal point in the image's middle and ignores any offset (found 2026-12-27: the
    tower images of ``approach_pick_side_v1`` are 44 px of 256 off to the side). So: the smallest camera with its
    principal point in the middle (to 1/4 px) whose image contains ``cam``'s, and where ``cam``'s begins in it (x, y)."""
    def pad(c, size):  # pixels to add before / after
        extra = round(2 * (c + 0.5) - size)
        return (0, extra) if extra >= 0 else (-extra, 0)

    (l, r), (t, b) = pad(cam.cx, cam.width), pad(cam.cy, cam.height)
    return replace(cam, name=f"{cam.name}_centred", width=l + cam.width + r, height=t + cam.height + b, cx=cam.cx + l,
                   cy=cam.cy + t), (l, t)
