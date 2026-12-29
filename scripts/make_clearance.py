#!/usr/bin/env python3
"""Write ``real/clearance.npz``: the shapes with which the robot program watches the wrist camera and the hand
(``real/clearance.py``), from the arm's, the hand's and the camera's collision shapes in the URDF."""
import re
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "real"), str(ROOT / "source")]
from kinematics import Chain, _rpy  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402

URDF = ROOT / "assets/steve/urdf/steve_minimal.urdf"
GRID = 0.006  # [m] between the points kept

xml = URDF.read_text()


def pose(link, root):
    return Chain(xml, root, link).fk({})


def shapes(link):
    """The link's collision shapes: (its pose in the link, a mesh or a box's sizes)."""
    out = []
    for c in re.findall(r"<collision>.*?</collision>", re.search(rf'<link name="{link}">.*?</link>', xml, re.S)[0], re.S):
        o = re.search(r'rpy="([^"]*)" xyz="([^"]*)"', c)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rpy(*map(float, o[1].split())), [float(v) for v in o[2].split()]
        box = re.search(r'<box size="([^"]*)"', c)
        if box:
            out.append((T, np.array([float(v) for v in box[1].split()])))
        else:
            mesh = trimesh.load(URDF.parent / re.search(r'<mesh filename="([^"]*)"', c)[1], force="mesh")
            if np.abs(mesh.vertices).max() > 5:  # [mm]
                mesh.apply_scale(0.001)
            out.append((T, mesh))
    return out


def points(link, root):
    """Points on the link's surface about ``GRID`` apart, in ``root``."""
    out = []
    for T, s in shapes(link):
        p = (s if isinstance(s, trimesh.Trimesh) else trimesh.creation.box(s)).sample(60000)
        p = p @ T[:3, :3].T + T[:3, 3]
        out.append(p[np.unique(np.floor(p / GRID).astype(int), axis=0, return_index=True)[1]])
    T = pose(link, root)
    return np.concatenate(out) @ T[:3, :3].T + T[:3, 3]


def boxes(link, root):
    T = pose(link, root)
    return [(T @ B, s / 2) for B, s in shapes(link)]


def around(link):
    """One box around the link, in base_link."""
    p = points(link, "base_link")
    T = np.eye(4)
    T[:3, 3] = (p.min(0) + p.max(0)) / 2
    return T, (p.max(0) - p.min(0)) / 2


np.random.seed(0)
WRIST = "ur5e_wrist_3_link"
frames, _ = Chain(xml, "base_link", WRIST).frames({})
at = {name: F for name, F, _ in frames}
F = [np.eye(4)] + [at[j] for j in n.ARM_JOINTS]
camera = boxes("droid_camera_mount", WRIST) + boxes("droid_d435i", WRIST)
body, tower = around("cabinet_link"), around("camera_tower_link")
np.savez_compressed(
    ROOT / "real/clearance.npz",
    origins=np.array([np.linalg.inv(a) @ b for a, b in zip(F, F[1:])]),
    forearm=points("ur5e_forearm_link", "ur5e_forearm_link").astype(np.float32),
    wrist1=points("ur5e_wrist_1_link", "ur5e_wrist_1_link").astype(np.float32),
    wrist2=points("ur5e_wrist_2_link", "ur5e_wrist_2_link").astype(np.float32),
    hand=np.concatenate([points(l, WRIST) for l in (WRIST, "droid_camera_mount", "droid_d435i", "robotiq_arg2f_base_link")]).astype(np.float32),
    camera_pose=np.array([b[0] for b in camera]), camera_half=np.array([b[1] for b in camera]),
    body_pose=body[0], body_half=body[1], tower_pose=tower[0], tower_half=tower[1])
