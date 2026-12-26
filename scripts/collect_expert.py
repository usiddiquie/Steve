"""Collect expert episodes of a task (``collect.tasks``: pick_place, pick_lift): N sub-envs in parallel, one cuRobo controller each (``collect.parallel``),
every step the expert acts in recorded; successful episodes written to HDF5 (``collect.dataset``). No cameras: the
wrist images are rendered later from the recorded states (render pass).

    OMNI_KIT_ACCEPT_EULA=YES python scripts/collect_expert.py --headless --episodes 100
    OMNI_KIT_ACCEPT_EULA=YES python scripts/collect_expert.py --headless --episodes 300   # tops the same set up to 300
    OMNI_KIT_ACCEPT_EULA=YES python scripts/collect_expert.py --headless --task pick_lift --episodes 1000

``--episodes`` is the number of successful episodes wanted in ``--out``; seeds already in its ``index.jsonl``
(success or fail) are skipped, so a run can be stopped and started again, or extended. Seeds count up from
``--seed``. A planner server that fails is restarted; the episodes it was running are tried again later.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--task", default="pick_place", choices=["pick_place", "pick_lift", "approach_pick", "approach_pick_side", "approach_stack"])
parser.add_argument("--out", type=Path, default=None, help="default: data/pick_place_v1, data/pick_lift_v1")
parser.add_argument("--episodes", type=int, default=100, help="successful episodes wanted in --out")
parser.add_argument("--envs", type=int, default=64, help="sub-envs (one expert each)")
parser.add_argument("--servers", type=int, default=4, help="planner server processes")
parser.add_argument("--no-mps", action="store_true", help="servers without CUDA MPS")
parser.add_argument("--seed", type=int, default=0, help="first seed")
parser.add_argument("--keep-failures", action="store_true", help="also write failed episodes (to failed/)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il import PROJECT_ROOT  # noqa: E402
from steve_il.collect import dataset as ds  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.collect.parallel import PHASES, ParallelExpertRunner  # noqa: E402
from steve_il.envs.steve_env_cfg import ARM, BASE, GRIPPER  # noqa: E402
from steve_il.planning.client import ExpertPool  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                           capture_output=True, text=True).stdout.strip()
    return out.stdout.strip() + ("-dirty" if dirty else "")


def write_meta(root: Path, runner: ParallelExpertRunner, task: tasks.Task) -> None:
    """meta.json: what the files mean; refuses a directory written with a different robot or layout."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / ds.META
    meta = {
        "joint_names": runner.joint_names,
        "phases": list(PHASES),
        "control_dt": runner.dt,
        "action_layout": {"base": [BASE.start, BASE.stop], "arm": [ARM.start, ARM.stop],
                          "gripper": [GRIPPER, GRIPPER + 1]},
        "base_action_scale": list(lim.SIM_MAX_SPEED),
        "success": task.success_info,
        "task": task.name,
    }
    runs = []
    if path.exists():
        old = json.loads(path.read_text())
        old.setdefault("task", "pick_place")  # written before there were tasks
        runs = old.pop("runs", [])
        if old != json.loads(json.dumps(meta)):
            raise SystemExit(f"{path} describes a different robot / layout; use another --out")
    runs.append({"started": datetime.now().isoformat(timespec="seconds"), "commit": git_commit(),
                 "args": {k: str(v) for k, v in vars(args).items()
                          if k in ("task", "episodes", "envs", "servers", "seed", "no_mps")}})
    path.write_text(json.dumps({**meta, "runs": runs}, indent=1))


def main() -> int:
    task = tasks.get(args.task)
    root = args.out or PROJECT_ROOT / "data" / f"{args.task}_v1"
    index = ds.Index(root)
    if index.successes >= args.episodes:
        print(f"{root} already has {index.successes} successful episodes (>= {args.episodes})")
        return 0
    seeds = ds.SeedSource(index, args.seed, args.episodes)
    print(f"{root}: {index.successes} successful episodes so far, collecting up to {args.episodes}", flush=True)
    cfg = task.env_cfg()
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    env = ManagerBasedRLEnv(cfg)
    with ExpertPool(args.envs, args.servers, mps=not args.no_mps, client_cls=task.client_cls()) as pool:
        runner = ParallelExpertRunner(env, pool, seeds, record=True, task=task)
        write_meta(root, runner, task)
        start = last_report = time.perf_counter()
        counts = {"success": 0, "fail": 0, "aborted": 0}
        while runner.active:
            for r in runner.step():
                seeds.finished(r)
                counts[r["status"]] += 1
                file = None
                if r["status"] == "success" or (r["status"] == "fail" and args.keep_failures):
                    file = ds.episode_path(root, r["seed"], failed=r["status"] == "fail")
                    ds.write_episode(file, r)
                index.add(r, file.relative_to(root) if file else None)
                if r["status"] != "success":
                    print(f"[{r['status'].upper()}] seed {r['seed']} (env {r['env']}): ended in {r['phase']} after "
                          f"{r['time']:.1f} s" + ("" if r["status"] == "aborted" else
                                                  ("" if r.get("place_err") is None else
                                                   f", cube {r['place_err'] * 1000:.0f} mm off") + ", lifted "
                                                  f"{'-' if r['lifted'] is None else round(r['lifted'] * 100, 1)} cm"),
                          flush=True)
            now = time.perf_counter()
            if now - last_report > 60:
                last_report = now
                rate = counts["success"] / (now - start) * 3600
                eta = f"; {rate:.0f}/h, about {(args.episodes - index.successes) / rate * 60:.0f} min to go" if rate else ""
                print(f"  {index.successes}/{args.episodes} successful ({counts['fail']} failed, {counts['aborted']} "
                      f"aborted this run){eta}", flush=True)
        wall = time.perf_counter() - start
        t = runner.timing
        restarts = pool.restarts
    ms = {k: 1000 * t[k] / max(t["steps"], 1) for k in ("env_step", "expert_act", "record")}
    print(f"\ndone: {index.successes} successful episodes in {root} ({counts['success']} new, {counts['fail']} failed, "
          f"{counts['aborted']} aborted, {restarts} server restarts) in {wall / 60:.1f} min = "
          f"{counts['success'] / wall * 3600:.0f}/h; per step [ms] env.step {ms['env_step']:.1f}, expert "
          f"{ms['expert_act']:.1f}, recording {ms['record']:.1f}", flush=True)
    lengths = [e["time"] for e in index.entries.values() if e["status"] == "success"]
    print(f"episode length (successes): median {np.median(lengths):.1f} s, max {max(lengths):.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # Kit's close() can hang; the pool is closed above
