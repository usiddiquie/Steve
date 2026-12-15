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
        x0 = names.GRIPPER_OFFSET_X
        for p in (list(names.TCP_OFFSET), [x0 + half_open, 0, tips_z], [x0 - half_open, 0, tips_z]):
            u, v, d = cam.project(p)
            self.assertTrue(10 < u < cam.WIDTH - 10 and cam.HEIGHT / 2 < v < cam.HEIGHT - 5, (p, u, v))
            self.assertGreater(d, 0.05)  # beyond the near clipping plane, with room to spare

    def test_image_down_points_at_the_gripper(self):
        down = cam.mount_rotation()[:, 1]
        self.assertLess(down[1] * np.sign(cam.MOUNT_POS[1]), 0)

    def test_camera_outside_the_gripper(self):
        import yaml

        spheres = yaml.safe_load(CUROBO_WHOLE_BODY_PATH.read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
        # the coupling is turned 90 deg about z on tool0, 9.5 mm out (the DROID mount) and 4 mm along -x, the gripper
        # base 8.5 mm further along z (steve_minimal.urdf)
        q = geo.quat_from_yaw(np.pi / 2)
        for link, dz in (("robotiq_coupling", 0.0095), ("robotiq_arg2f_base_link", 0.018)):
            for s in spheres[link]:
                c = geo.quat_rotate(q, np.add(s["center"], [0, 0, dz])) + [names.GRIPPER_OFFSET_X, 0, 0]
                self.assertGreater(np.linalg.norm(np.subtract(cam.MOUNT_POS, c)) - s["radius"], 0.01, link)

    def test_aperture_gives_the_field_of_view(self):
        f, a = cam.focal_and_aperture()
        self.assertAlmostEqual(np.degrees(2 * np.arctan(a / 2 / f)), cam.HFOV_DEG)


class D435iTest(unittest.TestCase):
    """The real robot's camera: the calibrated mount, the factory intrinsics."""

    def test_mount_is_the_urdf_camera_frame(self):
        import xml.etree.ElementTree as ET

        from steve_il import URDF_PATH

        joint = ET.parse(URDF_PATH).getroot().find("joint[@name='droid_d435i_joint']")
        self.assertEqual(joint.find("parent").get("link"), cam.MOUNT_LINK)
        o = joint.find("origin")
        np.testing.assert_allclose([float(v) for v in o.get("xyz").split()], cam.D435I_SENSOR.mount_pos)
        r, p, y = (float(v) for v in o.get("rpy").split())
        rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        np.testing.assert_allclose(rz @ ry @ rx, cam.D435I_SENSOR.mount_rotation(), atol=1e-5)

    def test_intrinsics(self):
        c = cam.D435I_SENSOR
        self.assertEqual((c.width, c.height), (640, 480))
        self.assertAlmostEqual(c.hfov_deg, 55.8, places=1)
        self.assertAlmostEqual(c.vfov_deg, 43.4, places=1)
        s = cam.D435I  # the policy's image: the same field of view, 5x smaller
        self.assertEqual((s.width, s.height), (128, 96))
        self.assertAlmostEqual(s.hfov_deg, c.hfov_deg, places=6)
        # a point lands on the same spot of the image at either size
        u, v, _ = c.project([0.0, 0.0, 0.4])
        us, vs, _ = s.project([0.0, 0.0, 0.4])
        self.assertAlmostEqual((us + 0.5) * 5, u + 0.5, places=6)
        self.assertAlmostEqual((vs + 0.5) * 5, v + 0.5, places=6)

    def test_fingers_low_in_the_image(self):
        """As in the real images: the -x finger near the bottom left, the +x one at the right edge, the approach
        axis right of the middle (the camera sits 3.7 cm towards -x)."""
        c = cam.D435I_SENSOR
        tips_z = names.TCP_OFFSET_Z + 0.02
        half_open = gripper.pad_distance(gripper.GRIP_OPEN) / 2 + 0.01
        x0 = names.GRIPPER_OFFSET_X
        u, v, d = c.project([x0 - half_open, 0, tips_z])
        self.assertTrue(200 < u < 330 and v > 300 and d > c.min_depth, (u, v, d))
        u, v, _ = c.project([x0 + half_open, 0, tips_z])
        self.assertTrue(u > 600 and v > 300, (u, v))
        u, v, _ = c.project([0, 0, 0.5])
        self.assertTrue(c.width / 2 < u < c.width - 150 and v < c.height / 2, (u, v))


if __name__ == "__main__":
    unittest.main()
