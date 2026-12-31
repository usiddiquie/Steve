"""The arm's forward and inverse kinematics from the URDF (numpy only): base_link -> TCP."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from steve_il import URDF_PATH
from steve_il.robots import steve_names as n


def _rpy(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _about(axis, a) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def _chain() -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """[(fixed transform to the joint's frame, its axis)] for the arm's joints, and joint 6 -> TCP."""
    joints = {j.find("child").get("link"): j for j in ET.parse(URDF_PATH).getroot().findall("joint")}
    link, path = n.EE_LINK, []
    while link != n.BASE_LINK:
        path.append(joints[link])
        link = joints[link].find("parent").get("link")
    out, t = [], np.eye(4)
    for j in reversed(path):
        o, f = j.find("origin"), np.eye(4)
        if o is not None:
            f[:3, :3] = _rpy(*(float(v) for v in (o.get("rpy") or "0 0 0").split()))
            f[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
        t = t @ f
        if j.get("name") in n.ARM_JOINTS:
            out.append((t, np.array([float(v) for v in j.find("axis").get("xyz").split()])))
            t = np.eye(4)
    tcp = np.eye(4)
    tcp[:3, 3] = n.TCP_OFFSET
    return out, t @ tcp


_JOINTS, _TOOL = _chain()


def fk(q) -> np.ndarray:
    """TCP pose [4, 4] in base_link."""
    t = np.eye(4)
    for (f, axis), a in zip(_JOINTS, q):
        t = t @ f
        t[:3, :3] = t[:3, :3] @ _about(axis, a)
    return t @ _TOOL


def _fk_jacobian(q) -> tuple[np.ndarray, np.ndarray]:
    t, axes, points = np.eye(4), [], []
    for (f, axis), a in zip(_JOINTS, q):
        t = t @ f
        axes.append(t[:3, :3] @ axis)
        points.append(t[:3, 3].copy())
        t[:3, :3] = t[:3, :3] @ _about(axis, a)
    t = t @ _TOOL
    return t, np.vstack([np.stack([np.cross(z, t[:3, 3] - p) for z, p in zip(axes, points)], 1), np.stack(axes, 1)])


def rotation_vector(r: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(r) - 1) / 2, -1, 1)
    a = np.arccos(c)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return w / 2 if a < 1e-6 else w * a / (2 * np.sin(a))


def ik(goal: np.ndarray, q0, steps: int = 20, damping: float = 1e-3, tol: float = 1e-5) -> tuple[np.ndarray, float]:
    """Joints near ``q0`` with the TCP at ``goal`` [4, 4] (base_link), and what is left of the error (m + rad)."""
    q = np.asarray(q0, dtype=float).copy()
    err = np.inf
    for _ in range(steps):
        t, j = _fk_jacobian(q)
        e = np.r_[goal[:3, 3] - t[:3, 3], rotation_vector(goal[:3, :3] @ t[:3, :3].T)]
        err = float(np.linalg.norm(e))
        if err < tol:
            break
        dq = j.T @ np.linalg.solve(j @ j.T + damping ** 2 * np.eye(6), e)
        q += dq * min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
    return q, err


def along_tool(q, d: float) -> np.ndarray:
    """The joints [..., 6] with the hand ``d`` [m] further along its approach axis, turned the same way."""
    q = np.asarray(q, dtype=float)
    out = np.empty_like(q)
    for i in np.ndindex(q.shape[:-1]):
        goal = fk(q[i])
        goal[:3, 3] += d * goal[:3, 2]
        out[i], err = ik(goal, q[i])
        if err > 1e-3:
            raise ValueError(f"no joints for the hand {d * 1000:.0f} mm along its axis")
    return out


def keep_off(q, point, heading: float, gap: float, tip: float) -> np.ndarray:
    """The joints [n, 6] with the fingertips (``tip`` [m] past the TCP) at least ``gap`` [m] in front of a door: the hand moved
    straight back from it where it would be closer, turned the same way, untouched elsewhere. ``point``: x, y on the door's face,
    ``heading``: its direction inwards, [rad] from base_link's y towards -x (``tower_view.cabinet_front``)."""
    q = np.array(q, dtype=float)
    n = np.array([-np.sin(heading), np.cos(heading)])
    for i in range(len(q)):
        goal = fk(q[i])
        short = gap - float(n @ (np.asarray(point, float) - goal[:2, 3] - tip * goal[:2, 2]))
        if short > 1e-4:
            goal[:2, 3] -= short * n
            q[i], err = ik(goal, q[i])
            if err > 1e-3:
                raise ValueError(f"no joints for the hand {short * 1000:.0f} mm back from the door")
    return q
