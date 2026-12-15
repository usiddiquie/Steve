"""Checks of the planning helpers that need neither Isaac Sim nor cuRobo nor a GPU.

    python -m unittest discover -s tests -v
"""

import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))

from steve_il import CUROBO_WHOLE_BODY_PATH, HOLONOMIC_URDF_PATH, WHOLE_BODY_PLANNING_URDF_PATH  # noqa: E402
from steve_il.envs import whole_body_scene as ws  # noqa: E402
from steve_il.planning import geometry as geo  # noqa: E402
from steve_il.planning import grasps  # noqa: E402
from steve_il.planning import whole_body_control as wbc  # noqa: E402
from steve_il.planning.world import Prim, prims_to_scene_dict  # noqa: E402
from steve_il.robots import base_limits as lim  # noqa: E402
from steve_il.robots import gripper  # noqa: E402
from steve_il.robots import steve_names as names  # noqa: E402


def random_pose(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return np.concatenate([rng.uniform(-1, 1, 3), q / np.linalg.norm(q)])


class GeometryTest(unittest.TestCase):
    def test_pose_inverse_roundtrip(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = random_pose(rng)
            ident = geo.pose_mul(p, geo.pose_inv(p))
            np.testing.assert_allclose(ident[:3], 0, atol=1e-9)
            self.assertAlmostEqual(abs(ident[3]), 1.0, places=9)

    def test_world_base_roundtrip(self):
        rng = np.random.default_rng(1)
        base = (1.3, -0.7, 2.1)
        for _ in range(20):
            p = random_pose(rng)
            back = geo.base_to_world(geo.world_to_base(p, base), base)
            np.testing.assert_allclose(back[:3], p[:3], atol=1e-9)
            self.assertAlmostEqual(abs(np.dot(back[3:], p[3:])), 1.0, places=9)

    def test_world_to_base_known_case(self):
        # base at (1, 2) turned 90 deg: a point 1 m ahead of the base (world +y) has base x = 1
        p_world = np.array([1.0, 3.0, 0.5, 1, 0, 0, 0])
        p_base = geo.world_to_base(p_world, (1.0, 2.0, np.pi / 2))
        np.testing.assert_allclose(p_base[:3], [1.0, 0.0, 0.5], atol=1e-9)
        self.assertAlmostEqual(geo.quat_to_yaw(p_base[3:]), -np.pi / 2, places=9)

    def test_yaw_and_tilt(self):
        for yaw in (-3.0, -0.5, 0.0, 1.2, 3.0):
            q = geo.quat_from_yaw(yaw)
            self.assertAlmostEqual(geo.quat_to_yaw(q), yaw, places=9)
            self.assertAlmostEqual(geo.quat_tilt(q), 0.0, places=9)
        flipped = geo.quat_mul(np.array([0.0, 1.0, 0.0, 0.0]), geo.quat_from_yaw(0.4))
        self.assertAlmostEqual(geo.quat_tilt(flipped), np.pi, places=9)


class CubeTiltTest(unittest.TestCase):
    def test_any_face_down_is_flat(self):
        for q in ([1, 0, 0, 0], [np.sqrt(0.5), np.sqrt(0.5), 0, 0], [np.sqrt(0.5), 0, np.sqrt(0.5), 0], [0, 1, 0, 0]):
            self.assertAlmostEqual(geo.cube_tilt(np.array(q, dtype=float)), 0.0, places=9)

    def test_edge_down_is_tilted_45(self):
        q = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8), 0.0, 0.0])  # 45 deg about x
        self.assertAlmostEqual(geo.cube_tilt(q), np.pi / 4, places=9)


class GripperTest(unittest.TestCase):
    def test_angle_width_roundtrip(self):
        for w in (0.02, 0.05, 0.07):
            theta = gripper.finger_angle_for_width(w)
            self.assertAlmostEqual(gripper.pad_distance(theta) - gripper.PAD_THICKNESS, w, places=6)

    def test_narrower_objects_need_more_closing(self):
        self.assertGreater(gripper.finger_angle_for_width(0.03), gripper.finger_angle_for_width(0.06))

    def test_out_of_range_width_raises(self):
        with self.assertRaises(ValueError):
            gripper.finger_angle_for_width(0.12)

    def test_cube_closes_far_from_fully_closed(self):
        # the reason for this module: a 5 cm cube blocks the pads around 0.4 rad, not at the 0.75 rad "closed" command
        self.assertAlmostEqual(gripper.finger_angle_for_width(0.05), 0.39, delta=0.05)


class GraspTest(unittest.TestCase):
    def test_grasp_width_across_the_right_side(self):
        brick = Prim("brick", "box", (0.04, 0.065, 0.08), [0.6, 0, 0.5, *geo.quat_from_yaw(0.3)])
        along_x = grasps.topdown_quat(0.3)  # closing axis along the brick's x side
        along_y = grasps.topdown_quat(0.3 + np.pi / 2)
        self.assertAlmostEqual(grasps.grasp_width(brick, along_x), 0.04)
        self.assertAlmostEqual(grasps.grasp_width(brick, along_y), 0.065)
        can = Prim("can", "cylinder", (0.0275, 0.1), [0.6, 0, 0.5, 1, 0, 0, 0])
        self.assertAlmostEqual(grasps.grasp_width(can, along_x), 0.055)


    def test_topdown_orientation_is_ready_pose_at_zero_yaw(self):
        np.testing.assert_allclose(grasps.topdown_quat(0.0), names.READY_TCP_QUAT, atol=1e-12)

    def test_tool_axes(self):
        for yaw in (0.0, 0.7, -2.0):
            q = grasps.topdown_quat(yaw)
            approach = geo.quat_rotate(q, np.array([0.0, 0.0, 1.0]))
            closing = geo.quat_rotate(q, np.array([1.0, 0.0, 0.0]))
            np.testing.assert_allclose(approach, [0, 0, -1], atol=1e-9)  # tool z points down
            np.testing.assert_allclose(closing, [np.cos(yaw), np.sin(yaw), 0], atol=1e-9)

    def test_cube_candidates(self):
        cube = ws.CUBE.prim(0.65, 0.1, 0.4)
        c = grasps.topdown_grasps(cube, ws.TABLE_TOP_Z)
        self.assertEqual(len(c), 4)  # 2 closing axes x both directions
        np.testing.assert_allclose(c[:, :2], [[0.65, 0.1]] * 4)
        # the closing axis lines up with a cube side
        for pose in c:
            axis = geo.quat_rotate(pose[3:], np.array([1.0, 0.0, 0.0]))
            rel = geo.wrap_angle(np.arctan2(axis[1], axis[0]) - 0.4)
            self.assertAlmostEqual(abs(np.sin(2 * rel)), 0.0, places=6)

    def test_grasp_height_limits(self):
        cube = ws.CUBE.prim(0.65, 0.0, 0.0)
        top = cube.pose[2] + cube.height / 2
        for pose in grasps.topdown_grasps(cube, ws.TABLE_TOP_Z):
            z = pose[2]
            self.assertGreaterEqual(z, ws.TABLE_TOP_Z + grasps.TIP_CLEARANCE - 1e-9)  # fingertips clear the table
            self.assertGreaterEqual(z, top - grasps.PALM_OFFSET + grasps.PALM_CLEARANCE - 1e-9)  # palm clears the top
            self.assertLessEqual(z, top - grasps.PAD_OVERLAP + 1e-9)  # pads still overlap the cube

    def test_too_wide_object_has_no_grasp(self):
        wide = Prim("wide", "box", (0.12, 0.12, 0.05), [0.6, 0, 0.475, 1, 0, 0, 0])
        self.assertEqual(len(grasps.topdown_grasps(wide, ws.TABLE_TOP_Z)), 0)

    def test_cylinder_candidates(self):
        can = Prim("can", "cylinder", (0.0275, 0.1), [0.6, 0, 0.5, 1, 0, 0, 0])
        self.assertEqual(len(grasps.topdown_grasps(can, ws.TABLE_TOP_Z, num_yaw=8)), 8)

class WorldTest(unittest.TestCase):
    def test_scene_dict_is_in_base_frame(self):
        base = (1.0, 2.0, np.pi / 2)
        cube = ws.CUBE.prim(1.0, 3.0, np.pi / 2)  # 1 m ahead of the base, same heading
        scene = prims_to_scene_dict([cube], base, margin=0.01)["cuboid"][cube.name]
        np.testing.assert_allclose(scene["pose"][:3], [1.0, 0.0, cube.pose[2]], atol=1e-9)
        np.testing.assert_allclose(scene["dims"], [0.07, 0.07, 0.07])
        self.assertAlmostEqual(abs(scene["pose"][3]), 1.0, places=9)  # same heading as the base: identity rotation

    def test_cylinder_becomes_bounding_cuboid(self):
        can = Prim("can", "cylinder", (0.03, 0.1), [0.6, 0, 0.5, 1, 0, 0, 0])
        dims = prims_to_scene_dict([can], (0, 0, 0))["cuboid"]["can"]["dims"]
        np.testing.assert_allclose(dims, [0.06, 0.06, 0.1])

    def test_prim_validation(self):
        with self.assertRaises(ValueError):
            Prim("x", "sphere", (0.1,))
        with self.assertRaises(ValueError):
            Prim("x", "box", (0.1, 0.1))


class BaseLimitsTest(unittest.TestCase):
    def test_planner_stays_below_the_simulator(self):
        for plan, sim in zip((*lim.PLAN_SPEED, *lim.PLAN_ACC), (*lim.SIM_MAX_SPEED, *lim.SIM_MAX_ACC)):
            self.assertLessEqual(plan, sim * lim.PLAN_FRACTION + 1e-9)

    def test_any_heading_stays_within_the_body_frame_limits(self):
        # a base moving at the world-axis limits in x and y at once, at the worst heading (45 deg)
        for i in range(2):
            worst_body_component = np.hypot(lim.PLAN_SPEED[0], lim.PLAN_SPEED[1])
            self.assertLessEqual(worst_body_component, lim.SIM_MAX_SPEED[i] * lim.PLAN_FRACTION + 1e-9)


class WholeBodyUrdfTest(unittest.TestCase):
    """steve_whole_body_planning.urdf is what tools/make_whole_body_planning_urdf.py derives from steve_holonomic."""

    @classmethod
    def setUpClass(cls):
        import make_whole_body_planning_urdf as tool

        cls.tool = tool
        cls.robot = ET.parse(WHOLE_BODY_PLANNING_URDF_PATH).getroot()
        cls.joints = {j.get("name"): j for j in cls.robot.findall("joint")}

    def test_matches_generator(self):
        derived = self.tool.derive(HOLONOMIC_URDF_PATH)
        ET.indent(derived, space="  ")
        self.assertEqual(ET.tostring(derived.getroot(), encoding="unicode"), ET.tostring(self.robot, encoding="unicode"),
                         "regenerate with tools/make_whole_body_planning_urdf.py")

    def test_base_and_arm_move_in_curobo_order(self):
        movable = [j.get("name") for j in self.robot.findall("joint") if j.get("type") != "fixed"]
        self.assertEqual(movable, list(names.WHOLE_BODY_JOINTS))

    def test_keeps_every_link(self):
        self.assertEqual({l.get("name") for l in self.robot.findall("link")}, set(names.HOLONOMIC_LINKS))

    def test_root_is_the_anchor(self):
        children = {j.find("child").get("link") for j in self.robot.findall("joint")}
        self.assertEqual({l.get("name") for l in self.robot.findall("link")} - children, {names.ANCHOR_LINK})

    def test_base_joint_limits_are_the_planners(self):
        for i, name in enumerate(names.BASE_PLANAR_JOINTS):
            limit = self.joints[name].find("limit")
            self.assertAlmostEqual(float(limit.get("velocity")), lim.PLAN_SPEED[i], places=3)
        for name in (names.BASE_X_JOINT, names.BASE_Y_JOINT):
            limit = self.joints[name].find("limit")
            self.assertEqual((float(limit.get("lower")), float(limit.get("upper"))), (-lim.WORKSPACE_HALF_EXTENT, lim.WORKSPACE_HALF_EXTENT))

    def test_yaw_has_one_copy_of_every_heading(self):
        yaw = self.joints[names.BASE_YAW_JOINT]
        self.assertEqual(yaw.get("type"), "revolute")  # cuRobo gives a continuous joint +-2 pi: it turned the base 300 degrees
        self.assertAlmostEqual(float(yaw.find("limit").get("upper")), np.pi, places=5)
        self.assertAlmostEqual(float(yaw.find("limit").get("lower")), -np.pi, places=5)

    def test_wheels_casters_and_gripper_are_fixed(self):
        for name in (*names.BASE_JOINTS, *names.GRIPPER_JOINTS):
            self.assertEqual(self.joints[name].get("type"), "fixed", name)
            self.assertIsNone(self.joints[name].find("mimic"))


class WholeBodyRobotYamlTest(unittest.TestCase):
    """The committed cuRobo model agrees with the URDF and the limits (it is rebuilt by tools/build_curobo_robot.py)."""

    @classmethod
    def setUpClass(cls):
        import yaml

        cls.kin = yaml.safe_load(CUROBO_WHOLE_BODY_PATH.read_text())["robot_cfg"]["kinematics"]

    def test_frames_and_joints(self):
        self.assertEqual(self.kin["base_link"], names.ANCHOR_LINK)
        self.assertEqual(self.kin["tool_frames"], ["tcp"])
        self.assertEqual(self.kin["cspace"]["joint_names"], list(names.WHOLE_BODY_JOINTS))
        self.assertEqual(self.kin["urdf_path"], f"urdf/{WHOLE_BODY_PLANNING_URDF_PATH.name}")

    def test_base_limits(self):
        cs = self.kin["cspace"]
        for i in range(3):
            self.assertEqual(cs["velocity_scale"][i], 1.0)  # the URDF already carries the planner's speed limit
            self.assertAlmostEqual(cs["max_acceleration"][i], lim.PLAN_ACC[i])
            self.assertAlmostEqual(cs["max_jerk"][i], lim.PLAN_JERK[i])

    def test_held_object_slots_and_chassis_spheres(self):
        self.assertEqual(self.kin["extra_collision_spheres"], {"attached_object": 32})
        for link in (names.BASE_LINK, "cabinet_link", *names.CASTER_WHEEL_LINKS):
            self.assertIn(link, self.kin["collision_spheres"], link)


class WholeBodyScenarioTest(unittest.TestCase):
    def test_deterministic_per_seed(self):
        self.assertEqual(ws.sample_scenario(np.random.default_rng(5)), ws.sample_scenario(np.random.default_rng(5)))

    def test_cube_on_the_table_and_base_away_from_it(self):
        table_near_edge = ws.TABLE.pose[0] - ws.TABLE.size[0] / 2
        for seed in range(200):
            sc = ws.sample_scenario(np.random.default_rng(seed))
            cube = sc.cube_prim()
            self.assertAlmostEqual(cube.pose[2], ws.TABLE_TOP_Z + cube.height / 2)
            self.assertTrue(ws.CUBE_X[0] <= cube.pose[0] <= ws.CUBE_X[1] and ws.CUBE_Y[0] <= cube.pose[1] <= ws.CUBE_Y[1])
            self.assertLess(sc.base_start[0] + 0.35, table_near_edge - 0.4)  # chassis front is >= 0.4 m from the table
            self.assertEqual([p.name for p in sc.prims()], ["table", "cube_red"])


class WholeBodyControlTest(unittest.TestCase):
    GRASP = np.array([0.8, 0.1, 0.48, *grasps.topdown_quat(0.3)])

    def test_back_extrapolation_lands_on_the_state(self):
        rng = np.random.default_rng(0)
        q, v, a = rng.normal(size=(3, 9))
        dt = 0.1
        q0, v0, a0 = wbc.back_extrapolate(q, v, a, dt)
        np.testing.assert_allclose(q0 + v0 * dt + 0.5 * a0 * dt * dt, q, atol=1e-12)
        np.testing.assert_allclose(v0 + a0 * dt, v, atol=1e-12)

    def test_body_twist(self):
        # base heading +y: moving along world +y is forward, along world -x is to the left
        np.testing.assert_allclose(wbc.body_twist(np.array([0.0, 0.3, 0.2]), np.pi / 2), [0.3, 0.0, 0.2], atol=1e-12)
        np.testing.assert_allclose(wbc.body_twist(np.array([-0.3, 0.0, 0.0]), np.pi / 2), [0.0, 0.3, 0.0], atol=1e-12)

    def test_heading_error(self):
        self.assertAlmostEqual(wbc.heading_error((0.0, 0.0, 0.0), (1.0, 0.0)), 0.0)
        self.assertAlmostEqual(wbc.heading_error((0.0, 0.0, np.pi), (1.0, 0.0)), np.pi)
        self.assertAlmostEqual(wbc.heading_error((1.0, 1.0, 0.0), (1.0, 2.0)), np.pi / 2)

    def test_choose_grasp_closes_along_the_line_to_the_base(self):
        cube = ws.CUBE.prim(0.8, 0.0, 0.4)
        cands = grasps.topdown_grasps(cube, ws.TABLE_TOP_Z)
        for base in [(-1.0, 0.0, 0.0), (-0.5, 0.8, -0.5), (0.0, -1.0, 1.2)]:
            k = wbc.choose_grasp(cands, base)
            bearing = np.arctan2(-base[1], 0.8 - base[0])
            err = abs(geo.wrap_angle(grasps.closing_yaw_of(cands[k][3:]) - bearing))
            self.assertLessEqual(err, np.pi / 4 + 1e-9)  # 4 grasps 90 degrees apart: the best is within 45 degrees

    def test_nearest_grasp_turns_the_wrist_least(self):
        cube = ws.CUBE.prim(0.8, 0.0, 0.4)
        cands = grasps.topdown_grasps(cube, ws.TABLE_TOP_Z)
        for now in (-np.pi / 2, 0.0, 0.3, 2.5):
            k = wbc.nearest_grasp(cands, grasps.topdown_quat(now))
            err = abs(geo.wrap_angle(grasps.closing_yaw_of(cands[k][3:]) - now))
            self.assertLessEqual(err, np.pi / 4 + 1e-9)

    def test_funnel_goal_comes_down_as_the_gripper_gets_over_the_grasp(self):
        f = wbc.Funnel()
        above = np.array([*self.GRASP[:2], 0.7, *self.GRASP[3:]])
        heights = []
        for lateral in (0.2, f.outer, 0.02, f.inner, 0.0):
            tcp = above.copy()
            tcp[0] += lateral
            heights.append(f.goal(tcp, self.GRASP)[2] - self.GRASP[2])
        self.assertAlmostEqual(heights[0], f.height)
        self.assertAlmostEqual(heights[1], f.height)
        self.assertTrue(0.0 < heights[2] < f.height)
        self.assertAlmostEqual(heights[3], 0.0)
        self.assertAlmostEqual(heights[4], 0.0)
        # turned 30 degrees off the grasp: the fingers stay up even right above the cube
        turned = np.array([*self.GRASP[:3], *grasps.topdown_quat(0.3 + np.radians(30))])
        self.assertAlmostEqual(f.goal(turned, self.GRASP)[2] - self.GRASP[2], f.height)

    def test_weight_schedule_ends(self):
        s = wbc.WeightSchedule()
        far, near = s(1.0), s(0.0)
        self.assertEqual((far["comfort"], far["base_hold"], far["position"]), (s.comfort_far, s.base_hold_far, s.position_far))
        self.assertEqual((near["comfort"], near["base_hold"], near["position"]), (s.comfort_near, s.base_hold_near, s.position_near))
        self.assertAlmostEqual(s(s.hold_far)["base_hold"], s.base_hold_far)  # the hold only starts close to the grasp
        self.assertAlmostEqual(s(s.d_far)["non_terminal"], s.non_terminal_far)
        mid = s(0.5 * (s.d_near + s.d_far))
        self.assertTrue(s.comfort_near < mid["comfort"] < s.comfort_far)

    def test_pick_task_events(self):
        dt = 1 / 30
        task = wbc.PickTask(self.GRASP)
        far = np.array([0.3, 0.1, 0.8, *self.GRASP[3:]])
        goal = task.step(far, 0.3, dt)
        self.assertEqual(task.phase, wbc.APPROACH)
        self.assertAlmostEqual(goal[2], self.GRASP[2] + task.funnel.height)
        self.assertTrue(task.contact_collision)
        # right above the cube: contact collision off; moving away again: back on only past the hysteresis
        above = np.array([*self.GRASP[:2], 0.6, *self.GRASP[3:]])
        task.step(above, 0.1, dt)
        self.assertFalse(task.contact_collision)
        off = above.copy()
        off[0] += 0.5 * (task.contact_off + task.contact_on)
        task.step(off, 0.1, dt)
        self.assertFalse(task.contact_collision)
        off[0] = above[0] + task.contact_on + 0.01
        task.step(off, 0.1, dt)
        self.assertTrue(task.contact_collision)
        # at the grasp but still moving: no close; still: close, hold the grasp, then lift
        task.step(self.GRASP, 0.1, dt)
        self.assertEqual(task.phase, wbc.APPROACH)
        np.testing.assert_allclose(task.step(self.GRASP, 0.0, dt), self.GRASP)
        self.assertEqual(task.phase, wbc.CLOSING)
        self.assertTrue(task.gripper_closed)
        for _ in range(int(task.close_time / dt) + 2):
            goal = task.step(self.GRASP, 0.0, dt)
        self.assertEqual(task.phase, wbc.LIFT)
        np.testing.assert_allclose(goal[:3], self.GRASP[:3] + [0, 0, task.lift_height])
        task.step(task.lift_pose, 0.0, dt)
        self.assertEqual(task.phase, wbc.DONE)

    def test_place_poses_put_the_held_object_at_the_target(self):
        rng = np.random.default_rng(3)
        for _ in range(50):
            tcp = np.array([*rng.uniform(-1, 1, 2), 0.7, *grasps.topdown_quat(rng.uniform(-np.pi, np.pi))])
            # an object held a little off the TCP, turned against the closing line
            obj_yaw = grasps.closing_yaw_of(tcp[3:]) + rng.uniform(-0.3, 0.3)
            obj_pos = tcp[:3] + geo.quat_rotate(tcp[3:], rng.uniform(-0.01, 0.01, 3) + [0, 0, 0.005])
            offset, yaw_off = wbc.held_offset(tcp, np.array([*obj_pos, *geo.quat_from_yaw(obj_yaw)]))
            target, target_yaw = np.array([0.2, -2.0, 0.478]), rng.uniform(-np.pi, np.pi)
            cands = wbc.place_tcp_poses(target, target_yaw, offset, yaw_off)
            self.assertEqual(cands.shape, (4, 7))
            for c in cands:  # where the object ends up with the TCP at the candidate
                np.testing.assert_allclose(c[:3] + geo.quat_rotate(c[3:], offset), target, atol=1e-9)
                yaw = grasps.closing_yaw_of(c[3:]) + yaw_off
                self.assertAlmostEqual(np.cos(4 * (yaw - target_yaw)), 1.0)  # same heading, up to the cube's symmetry
                self.assertAlmostEqual(geo.quat_tilt(c[3:]), np.pi)  # tool pointing straight down
            yaws = sorted(geo.wrap_angle(grasps.closing_yaw_of(c[3:]) - grasps.closing_yaw_of(cands[0][3:])) for c in cands)
            np.testing.assert_allclose(np.diff(yaws), np.pi / 2, atol=1e-9)  # four headings 90 degrees apart

    PLACE = np.array([0.0, -2.05, 0.48, *grasps.topdown_quat(-np.pi / 2)])
    CARRY_TCP = np.array([0.6, 0.0, 0.75, *names.READY_TCP_QUAT])

    def test_carry_carrot_runs_ahead_of_the_base(self):
        c = wbc.Carry((0.0, -0.95, -np.pi / 2), self.CARRY_TCP)
        base = np.array([0.0, 1.0, np.pi / 2])  # at the pick table, facing it: the waypoint is 1.95 m behind
        carrot = c.carrot(base)
        self.assertAlmostEqual(np.hypot(*(carrot[:2] - base[:2])), c.step)
        self.assertAlmostEqual(carrot[1], 1.0 - c.step)
        self.assertAlmostEqual(carrot[2], np.pi / 2 - c.turn)  # turns through 0, not through +-pi
        goal = c.goal(base)
        np.testing.assert_allclose(goal, geo.base_to_world(self.CARRY_TCP, carrot))
        self.assertLess(np.hypot(*(goal[:2] - base[:2])), 0.6 + c.step + 1e-9)  # never far from the base
        self.assertFalse(c.arrived(base))
        # close to the waypoint: the carrot is the waypoint itself
        near = np.array([0.05, -0.90, -np.pi / 2 + 0.1])
        np.testing.assert_allclose(c.carrot(near), c.waypoint)
        self.assertTrue(c.arrived(near))
        self.assertFalse(c.arrived(np.array([0.05, -0.90, -np.pi / 2 + c.arrive_yaw + 0.05])))  # not turned to it yet

    def test_carry_never_turns_across_the_yaw_seam(self):
        c = wbc.Carry((0.0, -0.95, -np.pi / 2), self.CARRY_TCP)
        for yaw in np.linspace(-np.pi + 0.01, np.pi - 0.01, 50):
            b = np.array([0.0, 0.0, yaw])
            for _ in range(20):  # follow the carrot's heading all the way
                nxt = c.carrot(b)[2]
                self.assertTrue(-np.pi < nxt < np.pi)
                self.assertLessEqual(abs(nxt - b[2]), c.turn + 1e-9)  # plain difference: no wrap through +-pi
                b[2] = nxt
            self.assertAlmostEqual(b[2], -np.pi / 2)

    def test_place_task_events(self):
        dt = 1 / 30
        place = self.PLACE
        carry = wbc.Carry((0.0, -0.95, -np.pi / 2), self.CARRY_TCP)
        task = wbc.PlaceTask(place, carry)
        tcp = np.array([0.5, 0.0, 0.7, *place[3:]])
        far_base = np.array([0.0, 1.0, np.pi / 2])
        goal = task.step(far_base, tcp, 0.4, dt)
        self.assertEqual(task.phase, wbc.CARRY)
        np.testing.assert_allclose(goal, carry.goal(far_base))
        self.assertFalse(task.gripper_open)
        at_waypoint = np.array(carry.waypoint)
        goal = task.step(at_waypoint, tcp, 0.2, dt)
        self.assertEqual(task.phase, wbc.PLACE)
        self.assertAlmostEqual(goal[2], place[2] + task.funnel.height)  # above the table until over the place pose
        task.step(far_base, tcp, 0.2, dt)
        self.assertEqual(task.phase, wbc.PLACE)  # does not fall back to carry
        task.step(at_waypoint, place, 0.1, dt)  # there, but still moving: hold on
        self.assertEqual(task.phase, wbc.PLACE)
        np.testing.assert_allclose(task.step(at_waypoint, place, 0.0, dt), place)
        self.assertEqual(task.phase, wbc.OPENING)
        self.assertTrue(task.gripper_open)
        for _ in range(int(task.open_time / dt) + 2):
            goal = task.step(at_waypoint, place, 0.0, dt)
        self.assertEqual(task.phase, wbc.RETREAT)
        np.testing.assert_allclose(goal[:3], place[:3] + [0, 0, task.retreat_height])
        task.step(at_waypoint, task.retreat_pose, 0.0, dt)
        self.assertEqual(task.phase, wbc.DONE)
        self.assertTrue(task.gripper_open)

    def test_place_needs_the_heading_too(self):
        place = self.PLACE
        task = wbc.PlaceTask(place, phase=wbc.PLACE)
        turned = np.array([*place[:3], *grasps.topdown_quat(-np.pi / 2 + np.radians(30))])
        goal = task.step((0.0, -1.0, -np.pi / 2), turned, 0.0, 1 / 30)
        self.assertEqual(task.phase, wbc.PLACE)
        self.assertGreater(goal[2], place[2])  # the funnel keeps the cube up until it is turned


class StallDetectorTest(unittest.TestCase):
    def test_fires_only_after_a_run_of_stuck_solves(self):
        d = wbc.StallDetector()
        fired = [d.update(0.3, 0.299, 0.0) for _ in range(d.solves)]
        self.assertEqual(fired, [False] * (d.solves - 1) + [True])
        self.assertFalse(d.update(0.3, 0.299, 0.0))  # starts counting again

    def test_progress_or_closeness_is_not_a_stall(self):
        d = wbc.StallDetector()
        for _ in range(3 * d.solves):
            self.assertFalse(d.update(0.3, 0.1, 0.0))  # the plan gets closer
            self.assertFalse(d.update(0.01, 0.01, 0.0))  # at the goal
            self.assertFalse(d.update(0.3, 0.3, 0.2))  # moving


if __name__ == "__main__":
    unittest.main()
