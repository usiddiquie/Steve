"""Checks of the swerve base response model (``robots/base_response.py``). Needs torch, not Isaac Sim or a GPU;
skipped where torch is missing.

    python -m unittest tests.test_base_response -v
"""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

try:
    import torch
except ImportError:  # the plain system python has no torch
    torch = None

if torch is not None:
    from steve_il.robots.base_response import BaseResponseCfg, SwerveBaseResponse

DT = 1.0 / 120.0  # physics step of the envs


def run(model, cmd, seconds: float):
    """Hold ``cmd`` [3] (all envs) for ``seconds``; returns the true twists [steps, N, 3]."""
    c = torch.tensor(cmd, dtype=torch.float32).repeat(model.num_envs, 1)
    return torch.stack([model.step(c).clone() for _ in range(round(seconds / DT))])


def first_moving(twists, axis: int, threshold: float = 1e-4) -> int:
    idx = (twists[:, 0, axis].abs() > threshold).nonzero()
    return int(idx[0]) if len(idx) else -1


@unittest.skipIf(torch is None, "needs torch")
class TestSwerveBaseResponse(unittest.TestCase):
    def make(self, cfg, n=1, seed=0):
        return SwerveBaseResponse(cfg, n, DT, seed=seed)

    def test_ideal_tracks_any_twist_after_the_ramp(self):
        m = self.make(BaseResponseCfg.ideal(), n=64)
        cmd = (torch.rand(64, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1) * torch.tensor([0.5, 0.5, 0.8])
        for _ in range(120):  # 1 s: the ramps (2 m/s^2, 3 rad/s^2) are done
            out = m.step(cmd)
        torch.testing.assert_close(out, cmd, atol=1e-5, rtol=0)
        torch.testing.assert_close(m.odom_twist, cmd, atol=1e-5, rtol=0)

    def test_ideal_ramp_matches_old_behaviour(self):
        m = self.make(BaseResponseCfg.ideal())
        tw = run(m, (0.8, 0.0, 0.0), 0.2)
        self.assertAlmostEqual(float(tw[-1, 0, 0]), 2.0 * 0.2, places=4)  # v = a * t, like the old ramp

    def test_delay_is_exact_in_physics_steps(self):
        m = self.make(BaseResponseCfg.nominal(delay=(0.1, 0.1), wheel_deadband=(0.0, 0.0)))
        tw = run(m, (0.3, 0.0, 0.0), 0.5)
        self.assertEqual(first_moving(tw, 0), 12)  # 0.1 s / (1/120 s) = 12 steps of nothing

    def test_sideways_after_forward_waits_for_steering(self):
        """Modules pointing forward, command sideways: ~ (pi/2) / steer_rate before full sideways speed."""
        rate = 3.0
        m = self.make(BaseResponseCfg.nominal(delay=(0.0, 0.0), steer_rate=(rate, rate), steer_error_stop=(0.05, 0.05),
                                              wheel_deadband=(0.0, 0.0), lin_acc=(100.0, 100.0)))
        tw = run(m, (0.0, 0.3, 0.0), 1.5)
        steer_time = (math.pi / 2 - 0.05) / rate
        self.assertAlmostEqual(first_moving(tw, 1) * DT, steer_time, delta=2 * DT)
        self.assertAlmostEqual(float(tw[-1, 0, 1]), 0.3, places=4)
        onset = first_moving(tw, 1)
        self.assertLess(float(tw[:onset, 0].abs().max()), 1e-6)  # nothing at all while the modules turn
        # then the wheels drive while still <= 0.05 rad off: a little forward motion until they are aligned
        self.assertLessEqual(float(tw[onset:, 0, 0].abs().max()), 0.3 * math.sin(0.05) + 1e-6)
        torch.testing.assert_close(m.steer[0], torch.full((4,), math.pi / 2), atol=1e-4, rtol=0)

    def test_drive_while_steering_moves_part_way(self):
        """With steer_error_stop = pi/2 the wheels push along their current direction while turning."""
        m = self.make(BaseResponseCfg.nominal(delay=(0.0, 0.0), wheel_deadband=(0.0, 0.0), lin_acc=(100.0, 100.0)))
        tw = run(m, (0.0, 0.3, 0.0), 0.05)
        self.assertGreater(float(tw[-1, 0, 1]), 0.0)
        self.assertLess(float(tw[-1, 0, 1]), 0.3)

    def test_reverse_needs_no_steering(self):
        m = self.make(BaseResponseCfg.nominal(delay=(0.0, 0.0), wheel_deadband=(0.0, 0.0), lin_acc=(100.0, 100.0)))
        tw = run(m, (-0.3, 0.0, 0.0), 0.1)
        self.assertAlmostEqual(float(tw[1, 0, 0]), -0.3, places=4)  # modules flip their drive direction instead
        torch.testing.assert_close(m.steer[0], torch.zeros(4), atol=1e-6, rtol=0)

    def test_no_reverse_turns_half_a_circle(self):
        m = self.make(BaseResponseCfg.nominal(delay=(0.0, 0.0), allow_reverse=False, steer_error_stop=(0.05, 0.05),
                                              wheel_deadband=(0.0, 0.0), lin_acc=(100.0, 100.0)))
        tw = run(m, (-0.3, 0.0, 0.0), 1.2)
        self.assertGreater(first_moving(tw, 0) * DT, 0.8)  # pi / 3.5 rad/s ~ 0.9 s

    def test_pure_rotation_steers_tangentially(self):
        m = self.make(BaseResponseCfg.nominal(delay=(0.0, 0.0), wheel_deadband=(0.0, 0.0)))
        tw = run(m, (0.0, 0.0, 0.5), 2.0)
        self.assertAlmostEqual(float(tw[-1, 0, 2]), 0.5, places=4)
        self.assertLess(float(tw[-1, 0, :2].abs().max()), 1e-5)
        for (x, y), a in zip(m.cfg.module_positions, m.steer[0].tolist()):
            tangent = math.atan2(x, -y)  # direction of (-y, x)
            d = math.remainder(a - tangent, math.pi)  # forwards or backwards
            self.assertAlmostEqual(d, 0.0, places=4)

    def test_modules_hold_their_angle_when_stopped(self):
        m = self.make(BaseResponseCfg.nominal(delay=(0.0, 0.0), wheel_deadband=(0.0, 0.0)))
        run(m, (0.0, 0.3, 0.0), 1.0)
        run(m, (0.0, 0.0, 0.0), 1.0)
        torch.testing.assert_close(m.steer[0], torch.full((4,), math.pi / 2), atol=1e-4, rtol=0)

    def test_wheel_speed_limit_keeps_direction(self):
        m = self.make(BaseResponseCfg.ideal(wheel_max_speed=(0.5, 0.5)))
        cmd = (0.8, 0.0, 1.0)
        tw = run(m, cmd, 2.0)[-1, 0]
        self.assertAlmostEqual(float(m.wheel_speed.abs().max()), 0.5, places=4)
        self.assertAlmostEqual(float(tw[2] / tw[0]), 1.0 / 0.8, places=4)  # same ratio as commanded

    def test_deadband(self):
        cfg = BaseResponseCfg.ideal(wheel_deadband=(0.01, 0.01))
        self.assertEqual(float(run(self.make(cfg), (0.008, 0.0, 0.0), 1.0).abs().max()), 0.0)
        self.assertAlmostEqual(float(run(self.make(cfg), (0.012, 0.0, 0.0), 1.0)[-1, 0, 0]), 0.012, places=5)

    def test_odometry_misses_the_gain_error(self):
        m = self.make(BaseResponseCfg.ideal(gain_error=0.05), n=32)
        run(m, (0.3, 0.2, 0.1), 1.0)
        ratio = m.true_twist / m.odom_twist
        torch.testing.assert_close(ratio, m.gain, atol=1e-5, rtol=0)
        self.assertTrue(bool(((m.gain >= 0.95) & (m.gain <= 1.05)).all()))
        self.assertGreater(float(m.gain.std()), 0.01)  # actually different per env

    def test_odometry_integrates_the_wheel_twist(self):
        m = self.make(BaseResponseCfg.ideal())
        m.set_odom_pose(None, torch.tensor([[1.0, 2.0, 0.5]]))
        run(m, (0.0, 0.0, 0.0), 0.1)
        torch.testing.assert_close(m.odom_pose[0], torch.tensor([1.0, 2.0, 0.5]))
        m2 = self.make(BaseResponseCfg.ideal(lin_acc=(1e6, 1e6)))
        run(m2, (0.4, 0.0, 0.0), 1.0)  # straight ahead at 0.4 m/s for 1 s
        self.assertAlmostEqual(float(m2.odom_pose[0, 0]), 0.4, delta=0.004)

    def test_parked_base_does_not_drift_with_noise(self):
        m = self.make(BaseResponseCfg(), n=16)
        for _ in range(60):
            m.sample_noise()
            for _ in range(4):
                out = m.step(torch.zeros(16, 3))
        self.assertEqual(float(out.abs().max()), 0.0)

    def test_noise_while_moving(self):
        m = self.make(BaseResponseCfg.ideal(vel_noise=(0.01, 0.01, 0.01)))
        m.sample_noise()
        run(m, (0.3, 0.0, 0.0), 0.5)
        self.assertGreater(float((m.true_twist - m.odom_twist).abs().max()), 0.0)

    def test_reset_draws_parameters_within_the_ranges_for_the_given_envs_only(self):
        cfg = BaseResponseCfg()
        m = self.make(cfg, n=256)
        for k in m.PARAMS:
            lo, hi = getattr(cfg, k)
            v = m.params[k]
            self.assertTrue(bool(((v >= lo - 1e-6) & (v <= hi + 1e-6)).all()), k)
        before = {k: v.clone() for k, v in m.params.items()}
        run(m, (0.3, 0.0, 0.0), 0.2)
        m.reset(torch.tensor([3, 7]))
        for k in ("delay", "steer_rate"):
            changed = (m.params[k] != before[k]).nonzero().squeeze(-1).tolist()
            self.assertEqual(changed, [3, 7], k)
        self.assertEqual(float(m.ramped[[3, 7]].abs().max()), 0.0)
        self.assertGreater(float(m.ramped[0].abs().max()), 0.0)

    def test_same_seed_same_parameters(self):
        a, b = self.make(BaseResponseCfg(), n=8, seed=5), self.make(BaseResponseCfg(), n=8, seed=5)
        for k in a.PARAMS:
            torch.testing.assert_close(a.params[k], b.params[k])
        torch.testing.assert_close(a.steer, b.steer)

    def test_reseed_reproduces_one_episode_on_its_own(self):
        a = self.make(BaseResponseCfg(), seed=0)
        for _ in range(5):  # a long run: several episodes before this one
            a.reset()
        a.reseed(16)
        b = self.make(BaseResponseCfg(), seed=99)
        b.reseed(16)
        for k in a.PARAMS:
            torch.testing.assert_close(a.params[k], b.params[k])
        torch.testing.assert_close(a.gain, b.gain)
        self.assertIn("delay", a.describe())


if __name__ == "__main__":
    unittest.main()
