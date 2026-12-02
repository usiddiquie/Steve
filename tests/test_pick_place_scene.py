"""Checks of the pick-and-place scene and its scenario sampler (plain numpy, no Isaac Sim / cuRobo / GPU).

    python -m unittest tests.test_pick_place_scene -v
"""

import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from steve_il import CUROBO_WHOLE_BODY_PATH, URDF_PATH  # noqa: E402
from steve_il.envs import pick_place_scene as pps  # noqa: E402
from steve_il.envs import whole_body_scene as ws  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.robots import steve_names as names  # noqa: E402

SEEDS = range(500)
MPC_MAX_CUBOIDS = 8  # WholeBodyMpc's default obstacle slots (planning/whole_body_mpc.py)


def footprint(p) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) corners in xy of an axis-aligned box prim."""
    assert abs(p.yaw) < 1e-9, p.name
    half = np.asarray(p.size[:2]) / 2
    return p.pose[:2] - half, p.pose[:2] + half


def circle_clearance(xy, radius, p) -> float:
    """Gap between a circle and an axis-aligned box prim in xy (negative = they overlap)."""
    lo, hi = footprint(p)
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - xy, xy - hi)))) - radius


def square_corners(x, y, yaw, side) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * side / 2
    return local @ np.array([[c, s], [-s, c]]) + [x, y]


def inside(points, p, margin=0.0) -> bool:
    lo, hi = footprint(p)
    return bool(np.all(points >= lo + margin) and np.all(points <= hi - margin))


class RoomTest(unittest.TestCase):
    def test_walls_enclose_the_room(self):
        for w in pps.WALLS:
            lo, hi = footprint(w)
            inner = np.min(np.abs(np.concatenate([lo, hi])))  # the face towards the middle of the room
            self.assertAlmostEqual(inner, pps.ROOM_HALF)
            self.assertAlmostEqual(w.pose[2], pps.WALL_HEIGHT / 2)
        # together (corners included) they cover the room plus the wall thickness on every side
        lo = np.min([footprint(w)[0] for w in pps.WALLS], axis=0)
        hi = np.max([footprint(w)[1] for w in pps.WALLS], axis=0)
        np.testing.assert_allclose([lo, hi], [[-2.6, -2.6], [2.6, 2.6]])

    def test_tables_against_opposite_walls(self):
        for t, back in ((pps.PICK_TABLE, 1), (pps.PLACE_TABLE, 0)):
            # the table the pick expert was tuned on, turned so its depth is along y
            self.assertEqual(t.size, (ws.TABLE.size[1], ws.TABLE.size[0], ws.TABLE.size[2]))
            lo, hi = footprint(t)
            self.assertAlmostEqual(pps.ROOM_HALF - abs((lo, hi)[back][1]), pps.WALL_GAP)  # back edge to the wall
            self.assertTrue(np.all(np.abs(lo) < pps.ROOM_HALF) and np.all(np.abs(hi) < pps.ROOM_HALF))
            self.assertAlmostEqual(t.pose[2] + t.size[2] / 2, pps.TABLE_TOP_Z)
            self.assertAlmostEqual(t.pose[0], 0.0)
        self.assertAlmostEqual(footprint(pps.PICK_TABLE)[0][1], pps.PICK_NEAR_EDGE_Y)
        self.assertAlmostEqual(footprint(pps.PLACE_TABLE)[1][1], pps.PLACE_NEAR_EDGE_Y)

    def test_headings_avoid_the_yaw_seam(self):
        """The planner's yaw joint stops at +-pi: facing either table, and the turn between them, stay off it."""
        for h, t in ((pps.PICK_HEADING, pps.PICK_TABLE), (pps.PLACE_HEADING, pps.PLACE_TABLE)):
            self.assertAlmostEqual(np.arctan2(t.pose[1], t.pose[0]), h)  # the table is straight ahead
            self.assertLess(abs(h), np.pi - 0.5)

    def test_planner_world(self):
        prims = pps.sample_scenario(np.random.default_rng(0)).prims()
        nm = [p.name for p in prims]
        self.assertEqual(len(set(nm)), len(nm))
        self.assertLessEqual(len(prims), MPC_MAX_CUBOIDS)
        self.assertEqual(nm[-1], ws.CUBE.name)
        self.assertNotIn(pps.MARKER.name, nm)  # drawn only


class ScenarioTest(unittest.TestCase):
    def test_deterministic_per_seed(self):
        rng = lambda: np.random.default_rng(5)  # noqa: E731
        self.assertEqual(pps.sample_scenario(rng()), pps.sample_scenario(rng()))
        self.assertNotEqual(pps.sample_scenario(rng()), pps.sample_scenario(np.random.default_rng(6)))

    def test_cube_region_is_the_one_the_pick_expert_was_tuned_on(self):
        near = ws.TABLE.pose[0] - ws.TABLE.size[0] / 2  # whole_body_scene: the table's edge facing the robot
        np.testing.assert_allclose(np.subtract(ws.CUBE_X, near), pps.CUBE_DEPTH)
        np.testing.assert_allclose(pps.CUBE_Y, (pps.PICK_NEAR_EDGE_Y + 0.15, pps.PICK_NEAR_EDGE_Y + 0.40))
        self.assertEqual(pps.CUBE_X, ws.CUBE_Y)  # sideways along the table

    def test_cube_on_the_pick_table(self):
        for seed in SEEDS:
            sc = pps.sample_scenario(np.random.default_rng(seed))
            cube = sc.cube_prim()
            x, y, yaw = sc.cube_xy_yaw
            self.assertTrue(pps.CUBE_X[0] <= x <= pps.CUBE_X[1] and pps.CUBE_Y[0] <= y <= pps.CUBE_Y[1])
            self.assertTrue(0.0 <= yaw < np.pi / 2)
            self.assertAlmostEqual(cube.pose[2], pps.TABLE_TOP_Z + cube.height / 2)
            self.assertAlmostEqual(geo.wrap_angle(cube.yaw - yaw), 0.0)
            self.assertTrue(inside(square_corners(x, y, yaw, ws.CUBE.size[0]), pps.PICK_TABLE, margin=0.05))

    def test_place_pose_on_the_place_table(self):
        place = pps.PickPlaceScenario.place_prim()
        x, y, yaw = pps.PLACE_XY_YAW
        np.testing.assert_allclose(place.pose[:2], (x, y))
        np.testing.assert_allclose((x, y), pps.PLACE_TABLE.pose[:2])  # the middle of the table
        self.assertAlmostEqual(place.pose[2], pps.TABLE_TOP_Z + place.height / 2)
        self.assertEqual(yaw, 0.0)  # edges along the table's
        # as far in from the near edge as the farthest cube on the pick table: within what the expert reaches
        depth = pps.PLACE_NEAR_EDGE_Y - y
        self.assertTrue(pps.CUBE_DEPTH[0] <= depth <= pps.CUBE_DEPTH[1] + 1e-9)
        marker = pps.MARKER.size[0]
        self.assertGreater(marker, ws.CUBE.size[0])  # a border shows around the placed cube
        self.assertTrue(inside(square_corners(x, y, yaw, marker), pps.PLACE_TABLE, margin=0.05))

    def test_place_waypoint_faces_the_place_pose_clear_of_the_table(self):
        x, y, yaw = pps.PLACE_WAYPOINT
        self.assertAlmostEqual(np.arctan2(pps.PLACE_XY_YAW[1] - y, pps.PLACE_XY_YAW[0] - x), yaw)
        # clear even with the swerve modules turned the worst way (BASE_RADIUS)
        self.assertGreater(circle_clearance((x, y), pps.BASE_RADIUS, pps.PLACE_TABLE), 0.1)
        self.assertLess(abs(yaw), np.pi - 0.5)  # off the planner's yaw seam

    def test_base_starts_clear_of_everything_facing_the_pick_table(self):
        reach = np.hypot(*names.READY_TCP_POS[:2]) + 0.15  # arm in the ready pose, gripper included
        for seed in SEEDS:
            sc = pps.sample_scenario(np.random.default_rng(seed))
            x, y, yaw = sc.base_start
            self.assertTrue(pps.START_X[0] <= x <= pps.START_X[1] and pps.START_Y[0] <= y <= pps.START_Y[1])
            self.assertTrue(0.1 - 1e-9 <= yaw <= np.pi - 0.1 + 1e-9)  # off the planner's yaw limits
            self.assertLessEqual(abs(yaw - pps.PICK_HEADING), np.pi / 2)
            for t in pps.TABLES:
                self.assertGreater(circle_clearance((x, y), pps.BASE_RADIUS, t), 0.15, (seed, t.name))
            for w in pps.WALLS:  # walls are tall: the arm must clear them too
                self.assertGreater(circle_clearance((x, y), reach, w), 0.3, (seed, w.name))

    def test_arm_start_near_ready(self):
        for seed in SEEDS:
            q = pps.sample_scenario(np.random.default_rng(seed)).arm_start
            self.assertEqual(len(q), 6)
            self.assertLessEqual(np.abs(np.subtract(q, names.ARM_READY)).max(), pps.ARM_START_NOISE)

    def test_samples_cover_the_ranges(self):
        s = [pps.sample_scenario(np.random.default_rng(seed)) for seed in SEEDS]
        yaw_off = np.array([sc.base_start[2] - pps.PICK_HEADING for sc in s])
        cube_yaw = np.array([sc.cube_xy_yaw[2] for sc in s])
        self.assertLess(yaw_off.min(), -1.3)
        self.assertGreater(yaw_off.max(), 1.3)
        self.assertLess(cube_yaw.min(), 0.1)
        self.assertGreater(cube_yaw.max(), np.pi / 2 - 0.1)


class RobotExtentTest(unittest.TestCase):
    def test_base_radius_covers_the_chassis(self):
        """BASE_RADIUS bounds cuRobo's spheres of the chassis and of the swerve modules at any steering / wheel angle."""
        import yaml

        spheres = yaml.safe_load(CUROBO_WHOLE_BODY_PATH.read_text())["robot_cfg"]["kinematics"]["collision_spheres"]
        joints = {j.find("child").get("link"): j for j in ET.parse(URDF_PATH).getroot().findall("joint")}

        def xyz(link):
            return np.array(joints[link].find("origin").get("xyz").split(), dtype=float)

        def reach(link, offset=np.zeros(3)):  # farthest sphere of `link` from base_link's z axis
            return max(np.hypot(*(np.add(s["center"], offset)[:2])) + s["radius"] for s in spheres[link])

        far = [reach(names.BASE_LINK), reach("cabinet_link", xyz("cabinet_link"))]
        for caster in (c for c in names.CASTER_WHEEL_LINKS if "caster" in c):
            # module frame: z = the steering axis; the wheel spins about its x axle
            wheel = caster.replace("caster", "wheel")
            pivot = np.hypot(*xyz(caster)[:2])
            sweep = [np.hypot(*s["center"][:2]) + s["radius"] for s in spheres[caster]]
            o = xyz(wheel)
            sweep += [np.hypot(o[0] + c[0], np.hypot(c[1], c[2]) + abs(o[1])) + s["radius"]
                      for s in spheres[wheel] for c in [s["center"]]]
            far.append(pivot + max(sweep))
        self.assertLessEqual(max(far), pps.BASE_RADIUS)
        self.assertGreater(max(far), pps.BASE_RADIUS - 0.05)  # not much bigger than needed


if __name__ == "__main__":
    unittest.main()
