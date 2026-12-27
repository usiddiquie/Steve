"""How far the base's footprint is from the table edge, from one wrist-camera depth image (numpy only, runs on the robot).

The depth image (aligned to the colour image, metres) is turned into points in base_link with the colour camera's
pose (``T_cam``, base_link <- colour optical frame) and intrinsics ``K``. Table points: within ``TABLE_TOL`` of the
table top's height. Across the robot's width the points are cut into strips along y; in each strip the nearest table
point is the edge, but only where the camera also sees past it (points well below the table top: the floor under
and behind the edge): a strip whose nearest table point is just the bottom of the image tells nothing. A line through the strips' edge
points gives the table's yaw relative to the base and base_link's distance to the edge; the footprint's front reach
at that yaw (``BASE_FRONT_X``, ``BASE_HALF_WIDTH``, as Steve_il ``pick_lift_scene``) is taken off.
"""
from __future__ import annotations

import numpy as np

BASE_FRONT_X = 0.35  # [m] Steve_il pick_lift_scene.BASE_FRONT_X: the cabinet's front in base_link
BASE_HALF_WIDTH = 0.29  # [m] Steve_il pick_lift_scene.BASE_HALF_WIDTH: the scanners at the corners
TABLE_TOL = 0.02  # [m] table points: within this of the table top's height
BELOW = 0.10  # [m] "past the edge": points at least this far below the table top (the floor seen past the edge)
STRIP = 0.05  # [m] strip width along y
STRIPS_Y = 0.35  # [m] strips cover |y| up to this
MIN_POINTS = 15  # per strip, table points and points past the edge each
MIN_STRIPS = 4
FIT_TOL = 0.03  # [m] strips further than this from the edge line are dropped (worst first) and the line refitted


def points(depth_m: np.ndarray, K: np.ndarray, T_cam: np.ndarray) -> np.ndarray:
    """Depth [H, W] (0: none) -> [H, W, 3] points in base_link (NaN where there is no depth)."""
    h, w = depth_m.shape
    v, u = np.mgrid[0:h, 0:w]
    d = np.where(depth_m > 0, depth_m, np.nan)
    P = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
    return P @ T_cam[:3, :3].T + T_cam[:3, 3]


def scale_K(K: np.ndarray, from_wh: tuple[int, int], to_wh: tuple[int, int]) -> np.ndarray:
    """Intrinsics for the image resized from ``from_wh`` to ``to_wh`` (pixel centres kept)."""
    sx, sy = to_wh[0] / from_wh[0], to_wh[1] / from_wh[1]
    out = K.astype(float).copy()
    out[0, 0], out[1, 1] = K[0, 0] * sx, K[1, 1] * sy
    out[0, 2], out[1, 2] = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
    return out


def front_reach(yaw: float, front_x: float = BASE_FRONT_X, half_width: float = BASE_HALF_WIDTH) -> float:
    return front_x * float(np.cos(yaw)) + half_width * abs(float(np.sin(yaw)))


def gap_after(dist: float, yaw: float, moved, front_x: float = BASE_FRONT_X,
              half_width: float = BASE_HALF_WIDTH) -> float:
    """[m] footprint to the edge line after the base moved: ``dist``, ``yaw`` as ``measure`` gave them at the start,
    ``moved`` = (x, y [m], turn [rad]) since then, in the frame measured in. Driving along the table brings the base no
    closer, turning moves the footprint's corner (2026-12-27: taking the distance driven off instead was 5 cm wrong)."""
    x, y, turn = moved
    return dist - (x * float(np.cos(yaw)) - y * float(np.sin(yaw))) - front_reach(yaw + turn, front_x, half_width)


def measure(depth_m: np.ndarray, K: np.ndarray, T_cam: np.ndarray, table_z: float,
            front_x: float = BASE_FRONT_X, half_width: float = BASE_HALF_WIDTH) -> dict:
    """{'ok', 'gap' [m] footprint to the edge, 'yaw' [rad] of the edge line, 'dist' [m] base_link to the edge line,
    'strips' used, 'why' if not ok}. Another side of the robot towards the table: ``T_cam`` in a frame whose x points
    there, and the footprint's reach (``front_x``) and half width in that frame."""
    W = points(depth_m, K, T_cam)
    x, y, z = W[..., 0], W[..., 1], W[..., 2]
    ok = np.isfinite(z)
    table = ok & (np.abs(z - table_z) < TABLE_TOL) & (x > 0.2)
    below = ok & (z < table_z - BELOW)
    edge_y, edge_x = [], []
    for y0 in np.arange(-STRIPS_Y, STRIPS_Y, STRIP):
        s = (y >= y0) & (y < y0 + STRIP)
        tx = x[table & s]
        if tx.size < MIN_POINTS:
            continue
        e = float(np.percentile(tx, 1))
        past = x[below & s]
        if np.count_nonzero(past > e - 0.05) < MIN_POINTS:
            continue  # the camera does not see past the edge here: the table may go on below the image
        edge_y.append(y0 + STRIP / 2)
        edge_x.append(e)
    if len(edge_y) < MIN_STRIPS:
        return {'ok': False, 'strips': len(edge_y),
                'why': f'table edge seen in {len(edge_y)} strips (need {MIN_STRIPS})'}
    # a strip whose nearest "table" point is something else (on the robot 2026-12-19: about 1 frame in 4, 0.47 m
    # off the line) must not bend the line. The line through each pair of strips; the one most strips lie within
    # FIT_TOL of wins (fewer: the smaller mean distance), refitted to those strips. (Dropping the worst strip one at
    # a time instead settled on the wrong subset in 7 frames of 20: -18 deg against the others' 0 deg.)
    edge_y, edge_x = np.array(edge_y), np.array(edge_x)
    best = None
    for i in range(len(edge_y)):
        for j in range(i + 1, len(edge_y)):
            bb = (edge_x[j] - edge_x[i]) / (edge_y[j] - edge_y[i])
            err = np.abs(edge_x[i] + bb * (edge_y - edge_y[i]) - edge_x)
            ins = err <= FIT_TOL
            key = (int(ins.sum()), -float(err[ins].mean()))
            if best is None or key > best[0]:
                best = (key, ins)
    ins = best[1]
    if ins.sum() < MIN_STRIPS:
        return {'ok': False, 'strips': int(ins.sum()),
                'why': f'no straight edge: at most {int(ins.sum())} strips on one line (need {MIN_STRIPS})'}
    b, a = np.polyfit(edge_y[ins], edge_x[ins], 1)  # edge: x = a + b y
    resid = float(np.abs(np.polyval([b, a], edge_y[ins]) - edge_x[ins]).max())
    edge_y = edge_y[ins]
    yaw = float(np.arctan(b))
    dist = float(a * np.cos(yaw))  # base_link to the edge line
    return {'ok': True, 'gap': dist - front_reach(yaw, front_x, half_width), 'yaw': yaw, 'dist': dist, 'strips': len(edge_y),
            'resid': resid}
