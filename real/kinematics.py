"""Forward kinematics of a URDF chain in plain numpy (for the robot, which has no torch or KDL bindings we rely on).

    chain = Chain(urdf_xml, "base_link", "gripper_tcp")
    T = chain.fk({"ur5eshoulder_pan_joint": q0, ...})   # 4 x 4, tip in root
    J = chain.jacobian(q_dict, names)                   # 6 x n: linear, angular velocity in root per joint

Joints not given are at 0 (the fixed joints of the gripper mount; the chain base_link -> gripper_tcp has only the six
arm joints moving).
"""

import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


class Chain:
    def __init__(self, urdf_xml: str, root: str, tip: str):
        joints = {j.find("child").get("link"): j for j in ET.fromstring(urdf_xml).findall("joint")}
        self.joints = []  # root -> tip: (name, type, origin 4x4, axis)
        link = tip
        while link != root:
            j = joints[link]
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = _rpy(*rpy), xyz
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [1.0, 0.0, 0.0]
            self.joints.append((j.get("name"), j.get("type"), T, np.array(axis)))
            link = j.find("parent").get("link")
        self.joints.reverse()

    def frames(self, q: dict):
        """Per joint: (name, its frame in root after the origin, before the motion; axis in root), and the tip."""
        T = np.eye(4)
        out = []
        for name, typ, origin, axis in self.joints:
            T = T @ origin
            out.append((name, T.copy(), T[:3, :3] @ axis))
            if typ in ("revolute", "continuous"):
                M = np.eye(4)
                M[:3, :3] = _axis_angle(axis, q.get(name, 0.0))
                T = T @ M
            elif typ == "prismatic":
                M = np.eye(4)
                M[:3, 3] = axis * q.get(name, 0.0)
                T = T @ M
        return out, T

    def fk(self, q: dict) -> np.ndarray:
        return self.frames(q)[1]

    def jacobian(self, q: dict, names: list[str]) -> np.ndarray:
        frames, T = self.frames(q)
        p = T[:3, 3]
        J = np.zeros((6, len(names)))
        for name, F, w in frames:
            if name in names:
                i = names.index(name)
                J[:3, i] = np.cross(w, p - F[:3, 3])
                J[3:, i] = w
        return J
