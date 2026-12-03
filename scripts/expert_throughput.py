"""How many expert pick-place episodes per hour: N sub-envs in one Isaac Sim process, one cuRobo controller each,
spread over K planner server processes (``collect.parallel``, ``planning.client.ExpertPool``). No cameras, no
recording: the pass that would produce the states, timed.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/expert_throughput.py --headless --envs 16 --servers 4
    OMNI_KIT_ACCEPT_EULA=YES python scripts/expert_throughput.py --headless --envs 16 --servers 1 --no-mps

Runs endless seeds (from ``--seed``); the first ``--warmup`` seconds are not counted (all sub-envs start together,
so the start is not typical), then measures for ``--minutes``. Prints a line per finished episode and a summary:
where the wall time of a control step goes, simulated env-seconds per wall-second, episodes per hour (counted, and
estimated from the env-seconds and the mean episode length, which is steadier over a short window), success rate.
"""

import argparse
import itertools
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--envs", type=int, default=16, help="sub-envs (one expert each)")
parser.add_argument("--servers", type=int, default=4, help="planner server processes")
parser.add_argument("--no-mps", action="store_true", help="servers without CUDA MPS (their solves do not overlap)")
parser.add_argument("--seed", type=int, default=0, help="first seed")
parser.add_argument("--warmup", type=float, default=90.0, help="[s] wall time not counted")
parser.add_argument("--minutes", type=float, default=5.0, help="wall time measured")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il.collect import episode as epi  # noqa: E402
from steve_il.collect.parallel import ParallelExpertRunner  # noqa: E402
from steve_il.envs.pick_place_env_cfg import PickPlaceEnvCfg  # noqa: E402
from steve_il.planning.client import ExpertPool  # noqa: E402


def gpu_memory_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0]) if out.strip() else -1


def main() -> int:
    cfg = PickPlaceEnvCfg()
    cfg.scene.num_envs = args.envs
    cfg.seed = args.seed
    env = ManagerBasedRLEnv(cfg)
    t0 = time.perf_counter()
    print(f"starting {args.servers} planner server(s) for {args.envs} envs ...", flush=True)
    with ExpertPool(args.envs, args.servers, mps=not args.no_mps) as pool:
        print(f"planners ready in {time.perf_counter() - t0:.0f} s", flush=True)
        runner = ParallelExpertRunner(env, pool, itertools.count(args.seed).__next__)
        start = time.perf_counter()
        measuring, snap, results, env_seconds = False, None, [], 0.0
        while True:
            now = time.perf_counter()
            if not measuring and now - start >= args.warmup:
                measuring, t_meas, snap = True, now, dict(runner.timing)
                print(f"--- measuring for {args.minutes:.1f} min", flush=True)
            if measuring and now - t_meas >= 60 * args.minutes:
                break
            active = sum(s is not None for s in runner.slots)
            finished = runner.step()
            if measuring:
                env_seconds += active * runner.dt
            for r in finished:
                if measuring:
                    results.append(r)
                print(f"[{'PASS' if r['success'] else 'FAIL'}] seed {r['seed']} (env {r['env']}): ended in {r['phase']} "
                      f"after {r['time']:.1f} s, cube {r['place_err'] * 1000:.0f} mm off, lifted "
                      f"{'-' if r['lifted'] is None else round(r['lifted'] * 100, 1)} cm at the carry start; "
                      f"{r['wall']:.0f} s wall", flush=True)
        wall = time.perf_counter() - t_meas
        timing = {k: runner.timing[k] - snap[k] for k in runner.timing}
        memory = gpu_memory_mib()
    steps = timing["steps"]
    ms = {k: 1000 * timing[k] / steps for k in ("env_step", "expert_act", "expert_reset", "env_reset")}
    other = 1000 * wall / steps - sum(ms.values())
    ok = sum(r["success"] for r in results)
    length = np.mean([r["time"] for r in results]) + epi.SETTLE_TIME + epi.FINAL_SETTLE_TIME if results else np.nan
    speed = env_seconds / wall
    print(f"\nTHROUGHPUT envs={args.envs} servers={args.servers} mps={not args.no_mps}: "
          f"{steps / wall:.2f} control steps/s; per step [ms] env.step {ms['env_step']:.1f}, expert act "
          f"{ms['expert_act']:.1f}, expert reset {ms['expert_reset']:.1f}, env reset {ms['env_reset']:.1f}, other "
          f"{other:.1f}; {speed:.2f} env-s per wall-s; {len(results)} episodes in {wall / 60:.1f} min = "
          f"{len(results) / wall * 3600:.0f}/h counted, {speed * 3600 / length:.0f}/h from env-s (mean episode "
          f"{length:.1f} s); success {ok}/{len(results)}; GPU memory {memory} MiB", flush=True)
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
