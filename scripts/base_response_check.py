"""Check the swerve base response model inside Isaac Sim, with 16 differently randomised bases side by side.

    OMNI_KIT_ACCEPT_EULA=YES python scripts/base_response_check.py --headless   # pass/fail, exit code, plot

Every env gets its own draw of ``BaseResponseCfg()`` (delay, ramps, steering rate, ...; velocity noise off so the
result is deterministic). All envs get the same command sequence, the kind of test that will later be run on the
real robot with motion capture:

    parked 1 s | forward 0.3 m/s 2 s | sideways 0.3 m/s 2 s | (0.2, -0.2 m/s, 0.5 rad/s) 2 s | 5 mm/s 1.5 s | stop 1 s

Checks: (1) the simulated base (virtual joints) moves exactly as a stand-alone copy of the model with the same
parameters predicts, so the action term is wired correctly and the virtual drive follows it; (2) the odometry starts at
the pose a script writes after ``env.reset()`` and matches the model's odometry; (3) responses are consistent with each
env's parameters (nothing moves before the delay, the 5 mm/s command moves exactly the envs whose deadband is below
it); (4) a parked base does not move. Writes ``logs/base_response_check.png``: true vx / vy of every env against the
command, so the spread that domain randomisation creates is visible.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from steve_il import PROJECT_ROOT  # noqa: E402
from steve_il.envs.steve_env_cfg import ACTION_DIM, ARM, BASE, GRIPPER, SteveEnvCfg  # noqa: E402
from steve_il.robots import steve_names as n  # noqa: E402
from steve_il.robots.base_response import BaseResponseCfg, SwerveBaseResponse  # noqa: E402
from steve_il.robots.gripper import GRIP_OPEN  # noqa: E402

FAILURES: list[str] = []
START_POSE = (1.0, -0.5, 0.3)  # written after env.reset(), like the demo scripts do
SMALL = 0.005  # [m/s] the deadband probe
SEGMENTS = [  # (name, body twist, seconds)
    ("parked", (0.0, 0.0, 0.0), 1.0),
    ("forward", (0.3, 0.0, 0.0), 2.0),
    ("sideways", (0.0, 0.3, 0.0), 2.0),
    ("arc", (0.2, -0.2, 0.5), 2.0),
    ("small", (SMALL, 0.0, 0.0), 1.5),
    ("stop", (0.0, 0.0, 0.0), 1.0),
]


def report(ok: bool, what: str, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {what}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILURES.append(what)


def integrate(pose: torch.Tensor, twist: torch.Tensor, dt: float) -> None:
    yaw = pose[:, 2] + 0.5 * twist[:, 2] * dt
    c, s = torch.cos(yaw), torch.sin(yaw)
    pose[:, 0] += dt * (c * twist[:, 0] - s * twist[:, 1])
    pose[:, 1] += dt * (s * twist[:, 0] + c * twist[:, 1])
    pose[:, 2] += dt * twist[:, 2]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main() -> int:
    N = args.num_envs
    cfg = SteveEnvCfg()
    cfg.scene.num_envs = N
    cfg.seed = args.seed
    cfg.actions.base.response = BaseResponseCfg(vel_noise=(0.0, 0.0, 0.0))
    env = ManagerBasedRLEnv(cfg)
    dev = env.device
    term = env.action_manager.get_term("base")
    robot = env.scene["robot"]
    decimation, pdt = cfg.decimation, env.physics_dt
    scale = torch.tensor(cfg.actions.base.scale, device=dev)

    obs, _ = env.reset()
    ids = robot.find_joints(list(n.BASE_PLANAR_JOINTS), preserve_order=True)[0]
    q = torch.tensor([START_POSE], device=dev).repeat(N, 1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)

    # stand-alone copy of the model with the parameters every env drew
    ref = SwerveBaseResponse(cfg.actions.base.response, N, pdt, device="cpu", seed=0)
    m = term.response
    for k in ref.PARAMS:
        ref.params[k] = m.params[k].cpu().clone()
    ref.delay_steps, ref.gain, ref.steer = m.delay_steps.cpu().clone(), m.gain.cpu().clone(), m.steer.cpu().clone()
    ref_true = torch.tensor([START_POSE]).repeat(N, 1)
    ref.set_odom_pose(None, ref_true.clone())
    params = {k: v.cpu().numpy() for k, v in m.params.items()}

    log = {k: [] for k in ("t", "cmd", "true_pose", "true_vel", "odom_pose", "odom_vel", "ref_pose", "ref_odom")}
    t = 0.0
    for name, twist, seconds in SEGMENTS:
        cmd = torch.tensor(twist, device=dev).repeat(N, 1)
        action = torch.zeros(N, ACTION_DIM, device=dev)
        action[:, BASE] = cmd / scale
        action[:, ARM] = torch.tensor(n.ARM_READY, device=dev)  # the arm holds its ready pose
        action[:, GRIPPER] = GRIP_OPEN
        for _ in range(round(seconds / env.step_dt)):
            obs, *_ = env.step(action)
            for _ in range(decimation):
                integrate(ref_true, ref.step(cmd.cpu()), pdt)
            t += env.step_dt
            p = obs["policy"]
            log["t"].append(t)
            log["cmd"].append(twist)
            for key, src in (("true_pose", "base_pose"), ("true_vel", "base_vel"), ("odom_pose", "base_odom_pose"),
                             ("odom_vel", "base_odom_vel")):
                log[key].append(p[src].cpu().numpy().copy())
            log["ref_pose"].append(ref_true.numpy().copy())
            log["ref_odom"].append(ref.odom_pose.numpy().copy())
    L = {k: np.asarray(v) for k, v in log.items()}  # [T, N, 3] (cmd [T, 3])
    tt = L["t"]

    def seg_mask(name):
        t0 = sum(s for _, _, s in SEGMENTS[: [s[0] for s in SEGMENTS].index(name)])
        dur = dict((s[0], s[2]) for s in SEGMENTS)[name]
        return (tt > t0 + 1e-9) & (tt <= t0 + dur + 1e-9), t0

    # (1) simulated base == stand-alone model
    d = L["true_pose"] - L["ref_pose"]
    pos_err = np.hypot(d[..., 0], d[..., 1]).max()
    yaw_err = np.abs(wrap(d[..., 2])).max()
    report(pos_err < 0.005 and yaw_err < 0.005, "sim base follows the stand-alone model (all envs, whole run)",
           f"max {pos_err * 1000:.2f} mm, {math.degrees(yaw_err):.2f} deg; travelled up to "
           f"{np.hypot(*(L['true_pose'][-1, :, :2] - START_POSE[:2]).T).max():.2f} m")

    # (2) odometry
    d0 = np.abs(L["odom_pose"][0] - np.array(START_POSE)).max()
    report(d0 < 1e-3, "odometry starts at the pose written after env.reset()", f"max {d0 * 1000:.2f} mm / rad x1000")
    do = np.abs(L["odom_pose"] - L["ref_odom"]).max()
    report(do < 1e-3, "env odometry == stand-alone model odometry", f"max {do * 1000:.3f} mm")
    drift = np.hypot(*(L["odom_pose"][-1, :, :2] - L["true_pose"][-1, :, :2]).T)
    report(drift.max() > 1e-3, "odometry drifts from the true pose (gain error)",
           f"final drift {drift.min() * 100:.1f} - {drift.max() * 100:.1f} cm after ~{L['true_pose'].shape[0] * env.step_dt:.0f} s")

    # (4) parked
    mask, _ = seg_mask("parked")
    moved = np.abs(L["true_pose"][mask] - np.array(START_POSE)).max()
    report(moved < 1e-4, "parked base does not move", f"max {moved * 1000:.3f} mm")

    # (3) delay: nothing moves before it (control-step resolution of the log)
    onset = {}
    for name, axis in (("forward", 0), ("sideways", 1)):
        mask, t0 = seg_mask(name)
        v = np.abs(L["true_vel"][mask][..., axis])
        first = np.array([tt[mask][np.argmax(v[:, e] > 1e-3)] - t0 if (v[:, e] > 1e-3).any() else np.nan for e in range(N)])
        onset[name] = first
        early = first < params["delay"] - 1e-6
        report(not early.any(), f"{name}: no motion before each env's delay",
               f"onset {np.nanmin(first) * 1000:.0f} - {np.nanmax(first) * 1000:.0f} ms, delays "
               f"{params['delay'].min() * 1000:.0f} - {params['delay'].max() * 1000:.0f} ms")
    # sideways right after forward: the modules have to turn 90 deg. With the "wait for alignment" setting the
    # sideways speed reaches 90 % only after delay + (pi/2 - stop) / rate.
    mask, t0 = seg_mask("sideways")
    vy = L["true_vel"][mask][..., 1]
    t90 = np.array([tt[mask][np.argmax(vy[:, e] > 0.27)] - t0 for e in range(N)])
    lower = params["delay"] + np.maximum(0.0, (math.pi / 2 - params["steer_error_stop"])) / params["steer_rate"]
    report(bool((t90 >= lower - 1.5 * env.step_dt).all()), "sideways: 90 % speed not before delay + steering time",
           f"t90 {t90.min():.2f} - {t90.max():.2f} s (ideal base: 0.14 s)")

    mask, t0 = seg_mask("small")
    mask &= tt > t0 + 1.0  # the last 0.5 s: the ramp down from the arc and the delay are over
    small_moved = np.abs(L["true_vel"][mask][..., 0]).max(axis=0) > 1e-4
    expect = params["wheel_deadband"] <= SMALL
    report(bool((small_moved == expect).all()), f"{SMALL * 1000:.0f} mm/s moves exactly the envs with deadband below it",
           f"{small_moved.sum()} of {N} moved, deadbands {params['wheel_deadband'].min() * 1000:.1f} - "
           f"{params['wheel_deadband'].max() * 1000:.1f} mm/s")

    print("\n env  delay  lin_acc steer_rate stop   deadband gain_x  fwd_onset side_t90", flush=True)
    for e in range(N):
        print(f" {e:3d} {params['delay'][e] * 1000:4.0f}ms {params['lin_acc'][e]:5.2f}   {params['steer_rate'][e]:5.2f}    "
              f"{math.degrees(params['steer_error_stop'][e]):3.0f}deg {params['wheel_deadband'][e] * 1000:4.1f}mm/s "
              f"{m.gain[e, 0].item():.3f}  {onset['forward'][e] * 1000:5.0f}ms  {t90[e]:5.2f}s")

    plot(L, N)
    env.close()
    print(f"\n{'ALL PASSED' if not FAILURES else f'{len(FAILURES)} FAILED: ' + ', '.join(FAILURES)}", flush=True)
    return 1 if FAILURES else 0


def plot(L, N) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    tt = L["t"]
    for ax, i, label in zip(axes, range(3), ("vx [m/s]", "vy [m/s]", "wz [rad/s]")):
        for e in range(N):
            ax.plot(tt, L["true_vel"][:, e, i], lw=0.8, alpha=0.7)
        ax.plot(tt, L["cmd"][:, i], "k--", lw=1.2, label="command")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    t0 = 0.0
    for name, _, s in SEGMENTS:
        for ax in axes:
            ax.axvline(t0, color="0.7", lw=0.6)
        axes[0].text(t0 + 0.05, 0.33, name, fontsize=8)
        t0 += s
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"True base twist of {N} randomised swerve bases (one line per env) vs the command")
    fig.tight_layout()
    out = PROJECT_ROOT / "logs" / "base_response_check.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"plot: {out}", flush=True)


if __name__ == "__main__":
    import os
    import traceback

    code = 2
    try:
        code = main()
    except Exception:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # Kit's close() swallows the exit status
