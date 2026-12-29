"""How close the wrist camera comes to the arm, and the arm to the robot's own body and the camera tower (numpy only).

On 2026-12-26 the forearm pushed the wrist camera round on its mount: the arm's driver does not know the camera and lets it
happen. The shapes are in ``clearance.npz`` (``scripts/make_clearance.py``): surface points of the arm's links against boxes.
"""
import os

import numpy as np

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clearance.npz')
# The demonstrations' smallest (2026-12-29): the camera 2.6 cm from the forearm and 2.2 cm from wrist 1, the body 2.1 cm
# (cabinet_full_v1, 600); 3.9, 3.3, 4.1 cm (open_door_v4, 300); shelf_pick_v2 (250) 2.3 cm, the body 1.9 cm from a gap of 0.48 m
CAMERA_MIN = 0.018  # [m]
BODY_MIN = 0.010  # [m]
LINKS = {'forearm': 2, 'wrist1': 3, 'wrist2': 4, 'hand': 5}  # the joint that moves it; the hand: with the camera, without the fingers


def _to_box(points, box):
    """Distance [m] of the nearest of ``points`` [n, 3] to ``box`` (its pose [4, 4] and half sizes); negative: inside."""
    pose, half = box
    x = np.abs((points - pose[:3, 3]) @ pose[:3, :3]) - half
    return float((np.linalg.norm(np.maximum(x, 0), axis=1) + np.minimum(x.max(axis=1), 0)).min())


class Clearance:
    def __init__(self, path=FILE):
        with np.load(path) as f:
            self.origins = f['origins']  # [6, 4, 4] each arm joint's frame in the link before (the first: in base_link)
            self.points = {k: f[k].astype(float) for k in LINKS}  # each in its link
            self.camera = list(zip(f['camera_pose'], f['camera_half']))  # in wrist 3
            self.fixed = {k: (f[k + '_pose'], f[k + '_half']) for k in ('body', 'tower')}  # in base_link

    def links(self, q):
        T, out = np.eye(4), []
        for origin, a in zip(self.origins, q):
            c, s = np.cos(a), np.sin(a)
            T = T @ origin @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            out.append(T)
        return out

    def distances(self, q):
        """{'forearm', 'wrist1': from the camera; 'body', 'tower': from the forearm, the wrist or the hand} [m] at the arm's joints q."""
        L = self.links(q)
        out = {}
        for name in ('forearm', 'wrist1'):
            M = np.linalg.inv(L[5]) @ L[LINKS[name]]
            p = self.points[name] @ M[:3, :3].T + M[:3, 3]
            out[name] = min(_to_box(p, b) for b in self.camera)
        p = np.concatenate([self.points[k] @ L[j][:3, :3].T + L[j][:3, 3] for k, j in LINKS.items()])
        for name, box in self.fixed.items():
            out[name] = _to_box(p, box)
        return out

    def problem(self, path):
        """Why the arm may not go through the joint positions [n, 6], or None."""
        for q in path:
            for name, d in self.distances(q).items():
                camera = name in ('forearm', 'wrist1')
                if d < (CAMERA_MIN if camera else BODY_MIN):
                    return f'the {"wrist camera" if camera else "arm"} would come {100 * d:.1f} cm from the {name}'
        return None
