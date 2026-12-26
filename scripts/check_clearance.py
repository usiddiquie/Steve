"""How close the arm came to itself, the camera tower and the table in recorded episodes, and the base to the table.
No Isaac Sim: the planner's collision spheres (``steve_whole_body.yml``) on the recorded joints, every 3rd row.

    python scripts/check_clearance.py --data data/approach_pick_side_v1 [--limit 200]

The forearm once pushed the real wrist camera round on its mount (2026-12-26): hand to forearm must stay >= 3 cm.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "real")]

from kinematics import Chain  # noqa: E402

from steve_il.envs import approach_pick_side_scene as ss  # noqa: E402
from steve_il.envs import pick_lift_scene as pls  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--limit", type=int, default=100)
args = p.parse_args()

URDF = (ROOT / "assets/steve/urdf/steve_minimal.urdf").read_text()
SPH = yaml.safe_load((ROOT / "assets/steve/curobo/steve_whole_body.yml").read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
HAND = ["droid_camera_mount", "droid_d435i", "robotiq_arg2f_base_link", "ur5e_wrist_3_link"]
CAMERA = ["droid_camera_mount", "droid_d435i"]
ARM = ["ur5e_upper_arm_link", "ur5e_forearm_link", "ur5e_wrist_1_link", "ur5e_wrist_2_link"]
LINKS = sorted({*HAND, *ARM, "camera_tower_link", "cabinet_link"})
CHAINS = {l: Chain(URDF, "base_link", l) for l in LINKS}
C = {l: np.array([s["center"] for s in SPH[l]]) for l in LINKS}
R = {l: np.array([s["radius"] for s in SPH[l]]) for l in LINKS}
PAIRS = {"wrist camera - forearm": (CAMERA, ["ur5e_forearm_link"]), "wrist camera - wrist 1": (CAMERA, ["ur5e_wrist_1_link"]),
         "gripper - forearm": (["robotiq_arg2f_base_link"], ["ur5e_forearm_link"]),
         "arm and hand - tower": (HAND + ARM, ["camera_tower_link"]), "arm and hand - cabinet": (HAND + ARM[1:], ["cabinet_link"])}

files = sorted((args.data / "episodes").glob("seed_*.h5"))[: args.limit]
names = json.loads((args.data / "meta.json").read_text())["joint_names"]
idx = [names.index(j) for j in n.ARM_JOINTS]
best = {k: (np.inf, "") for k in PAIRS}
gaps, lows, qmin, qmax = [], [], np.full(6, np.inf), np.full(6, -np.inf)
for f in files:
    with h5py.File(f) as h:
        q, base = h["state/joint_pos"][:, idx], h["obs/privileged/base_pose"][()]
        top = float(h.attrs["scenario/table_top_z"])
    gaps.append(min(ss.edge_gap(b) for b in base))
    qmin, qmax = np.minimum(qmin, q.min(0)), np.maximum(qmax, q.max(0))
    for k in range(0, len(q), 3):
        d = dict(zip(n.ARM_JOINTS, q[k]))
        W = {}
        for l in LINKS:
            T = CHAINS[l].fk(d)
            W[l] = C[l] @ T[:3, :3].T + T[:3, 3]
        for name, (a, b) in PAIRS.items():
            A, B = np.concatenate([W[l] for l in a]), np.concatenate([W[l] for l in b])
            g = (np.linalg.norm(A[:, None] - B[None], axis=-1) - np.concatenate([R[l] for l in a])[:, None]
                 - np.concatenate([R[l] for l in b])[None]).min()
            if g < best[name][0]:
                best[name] = (g, f"{f.stem} t={k / 30:.1f} s joints {np.round(q[k], 2).tolist()}")
        lows.append((W["droid_d435i"][:, 2] - R["droid_d435i"]).min() - top)
print(f"{len(files)} episodes")
for name, (g, where) in best.items():
    print(f"  {name}: closest {100 * g:.1f} cm ({where})")
print(f"  wrist camera above the table: at least {100 * min(lows):.1f} cm")
print(f"  footprint to the table: closest {min(gaps):.3f} m, median {np.median(gaps):.3f} (stop {ss.STOP_GAP})")
print("  arm joints from ARM_LOOK: min", np.round(qmin - ss.ARM_LOOK, 2).tolist(), "max", np.round(qmax - ss.ARM_LOOK, 2).tolist())
