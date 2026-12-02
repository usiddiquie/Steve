"""Checks of the wrist camera mount (plain numpy, no Isaac Sim).

    python -m unittest tests.test_wrist_camera -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il import CUROBO_WHOLE_BODY_PATH  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.robots import gripper  # noqa: E402
from steve_il.robots import steve_names as names  # noqa: E402
from steve_il.robots import wrist_camera as cam  # noqa: E402


def rot_from_quat(q) -> np.ndarray:
    return np.stack([geo.quat_rotate(q, e) for e in np.eye(3)], axis=1)


class QuatFromMatrixTest(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(0)
        qs = [rng.normal(size=4) for _ in range(200)]
        qs += [np.array([0.0, 1, 0, 0]), np.array([0.0, 0, 1, 0]), np.array([0.0, 0, 0, 1]), np.array([1.0, 0, 0, 0])]
        for q in qs:
            q = q / np.linalg.norm(q)
            q = q if q[0] >= 0 else -q
            back = geo.quat_from_matrix(rot_from_quat(q))
            # w = 0 leaves the sign free: compare rotations, not quaternions
            np.testing.assert_allclose(rot_from_quat(back), rot_from_quat(q), atol=1e-9)
            if q[0] > 1e-6:
                np.testing.assert_allclose(back, q, atol=1e-9)


class WristCameraTest(unittest.TestCase):
    def test_frame_is_a_rotation_looking_at_the_target(self):
        r = cam.mount_rotation()
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1.0)
        np.testing.assert_allclose(rot_from_quat(cam.mount_quat()), r, atol=1e-12)
        u, v, d = cam.project(cam.LOOK_AT)
        self.assertAlmostEqual(u, cam.WIDTH / 2)
        self.assertAlmostEqual(v, cam.HEIGHT / 2)
        self.assertGreater(d, 0)

    def test_fingertips_in_view_near_the_bottom(self):
        half_open = gripper.pad_distance(gripper.GRIP_OPEN) / 2 + 0.01  # outer side of the open fingers
        tips_z = names.TCP_OFFSET_Z + 0.02  # the fingertips reach ~2 cm past the TCP (grasps.TIP_CLEARANCE)
        for p in ([0, 0, names.TCP_OFFSET_Z], [half_open, 0, tips_z], [-half_open, 0, tips_z]):
            u, v, d = cam.project(p)
            self.assertTrue(10 < u < cam.WIDTH - 10 and cam.HEIGHT / 2 < v < cam.HEIGHT - 5, (p, u, v))
            self.assertGreater(d, 0.05)  # beyond the near clipping plane, with room to spare

    def test_image_down_points_at_the_gripper(self):
        down = cam.mount_rotation()[:, 1]
        self.assertLess(down[1] * np.sign(cam.MOUNT_POS[1]), 0)

    def test_camera_outside_the_gripper(self):
        import yaml

        spheres = yaml.safe_load(CUROBO_WHOLE_BODY_PATH.read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
        # the coupling is turned 90 deg about z on tool0, the gripper base 8.5 mm further along z (steve_minimal.urdf)
        q = geo.quat_from_yaw(np.pi / 2)
        for link, dz in (("robotiq_coupling", 0.0), ("robotiq_arg2f_base_link", 0.0085)):
            for s in spheres[link]:
                c = geo.quat_rotate(q, np.add(s["center"], [0, 0, dz]))
                self.assertGreater(np.linalg.norm(np.subtract(cam.MOUNT_POS, c)) - s["radius"], 0.01, link)

    def test_aperture_gives_the_field_of_view(self):
        f, a = cam.focal_and_aperture()
        self.assertAlmostEqual(np.degrees(2 * np.arctan(a / 2 / f)), cam.HFOV_DEG)


if __name__ == "__main__":
    unittest.main()
