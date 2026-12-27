#!/usr/bin/env python3
"""Run the approach-and-pick policy on the real robot: the robot ~1 m from the table drives up, stops, picks the
cube and lifts it. The policy server (``scripts/serve_policy.py`` with an approach_pick run, on the workstation, reached
through ``ssh -R 5555:127.0.0.1:5555 steve``) masks the wrist images and runs the policy.

    python3 approach_bridge.py --dry                  # stream frames, ask the policy, print; nothing moves
    python3 approach_bridge.py --log RUN_DIR          # the real thing: arm in the look pose (ARM_LOOK)
    python3 approach_bridge.py --stack --log RUN_DIR  # approach_stack: put the green cube on the red one

Runs on the robot (ROS 2 Humble, rclpy, numpy, cv2; no torch), next to ``wire.py`` and ``kinematics.py``. The ROS
callbacks run in a background thread, so three things go on at once:

* frames: every 0.1 s the newest colour image (640 x 480, JPEG) and the depth aligned to it (shrunk to 128 x 96,
  nearest), with the arm joints, the gripper reading and the /odom twist (base_link frame) of that moment, go to the
  server; it masks every frame (SAM 2 tracks the cube and the table from frame to frame), also while the robot moves;
* /cmd_vel at 20 Hz: the running chunk's twist of the current 0.1 s step; after the chunk's last step that twist is
  held for ``HOLD`` s (in simulation time stands still while the policy thinks; the next chunk usually comes in
  0.1-0.4 s), then zero. The base driver stops by itself 0.2 s after the last /cmd_vel (``cmd_timeout``);
* the main loop: act -> chunk (``n_action_steps`` steps of 0.1 s: arm targets, gripper, base twist) -> one arm
  trajectory and the base twists at once -> act ... The arm stops briefly between chunks (as in pick_lift).

The base stops for good once the gripper is told to close (the expert picks standing still). Gripper, table floor and
lift stop: as ``policy_bridge.py`` (pick_lift). ``--stack``: no lift stop (the expert lifts only 10 cm before it
places); the run ends once the gripper, having held the cube (its reading in ``HOLDING``), opens again and the TCP is
``RELEASE_UP`` above where it opened (the expert retreats 10 cm); the joint range is the stacking demos'.

Safety (stops at once: the arm's trajectory cancelled, the base at zero):
* the arm must start within ``START_TOL`` of ``ARM_LOOK`` on every joint, the gripper open;
* every arm target within the demos' range around ``ARM_LOOK`` (``MIN_FROM_LOOK`` .. ``MAX_FROM_LOOK``) and within
  ``MAX_STEP`` of the one before; every twist within ``APPROACH_SPEED`` (+5%);
* before anything moves, the gap from the base's footprint to the table edge is measured in the wrist camera's depth
  (``table_gap.py``) and must be in ``--min-start-gap`` .. ``--max-start-gap`` (the demos started 0.90-1.10 m away),
  the table turned at most ``--max-start-yaw``. (2026-12-18: started 0.66 m away, the policy drove into the table.)
* the base stops for good (the arm goes on) once the gap left (the measured edge line, the odometry's pose), less what it
  covers in ``--lead`` s at its current speed, is ``--stop-gap`` (with ``--cap``: its speed capped by the gap left
  instead, base_cap.py, and stopped for good ``base_cap.LOCK`` from it); the whole run stops at ``--hard-gap`` or after
  ``--max-drive``; it also stops for good when a laser scanner sees anything within ``--scan-stop`` ahead of the
  footprint (the scanners are low: they see the table's legs, not its top);
* the policy's twists are scaled by ``--speed-scale`` (direction kept) and held at most ``HOLD`` s after a chunk;
* /odom, the scanners and the camera must keep coming, and the base must follow /cmd_vel (``NOT_FOLLOWING``);
* a server error or no answer within ``--server-timeout``; at most ``--max-time`` seconds; Ctrl-C.
``--side`` (approach_pick_side): the robot's right side goes to the table. The tower's ZED 2i is read here
(``zed_sender.Camera``; the image sensors' exposure fixed for the run, ``zed_exposure.py``;
the wrist camera's colour exposure too) and its newest stereo image goes
along with every frame; the start gap comes from its depth, measured by the server. While the base drives, the server's
gap of the newest frame is compared with the odometry's at that frame: more than ``GAP_DISAGREE`` apart, or
closer than ``--hard-gap``, and the base stops for good.
The real base's laser scanners also safety-stop it close to the table (the policy was trained to stop 22 cm short).
Run it with someone at the E-stop and the teach pendant's speed slider low for the first runs.
"""
import argparse
import atexit
import json
import os
import signal
import socket
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import base_cap  # noqa: E402  (on the robot: copied next to this file)
    import smooth_chunk  # noqa: E402
except ImportError:  # in the repository: source/steve_il/policy/
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'source', 'steve_il', 'policy'))
    import base_cap  # noqa: E402
    import smooth_chunk  # noqa: E402
import table_gap  # noqa: E402
import wire  # noqa: E402
from kinematics import Chain  # noqa: E402

NAMES = ['ur5eshoulder_pan_joint', 'ur5eshoulder_lift_joint', 'ur5eelbow_joint',
         'ur5ewrist_1_joint', 'ur5ewrist_2_joint', 'ur5ewrist_3_joint']
GRIPPER_JOINT = 'robotiq_85_left_knuckle_joint'
ARM_LOOK = [-2.215, -2.174, 1.830, -2.177, -1.019, -0.351]  # Steve_il approach_pick_scene.ARM_LOOK
START_TOL = 0.02
# [rad] per joint, target - ARM_LOOK: the 0.01 / 99.99 percentiles of the 3000 demos of data/approach_pick_v1
# (1.7 M rows) plus 0.1 (638 rows fall outside; one demo's lift straightens the elbow through 0 and is left out)
MIN_FROM_LOOK = np.array([-0.56, -0.41, -1.74, -1.16, -1.34, -1.06])
MAX_FROM_LOOK = np.array([1.21, 1.54, 1.05, 1.62, 0.36, 1.61])
# --stack: from the 3000 demos of data/approach_stack_v2: the 0.5 / 99.5 percentiles of each demo's extremes + 0.15
# (98.5% of the demos stay inside). v1 (approach_stack_v1) had the elbow to -0.6 and wrist 1 to +0.81 (v2: -0.91,
# +1.2), the last joint to -2.32 / +2.67 (v2: -1.17 / +1.45)
STACK_MIN_FROM_LOOK = np.array([-0.41, -0.29, -0.91, -0.76, -1.17, -1.17])
STACK_MAX_FROM_LOOK = np.array([1.1, 1.4, 0.86, 1.2, 0.29, 1.45])
# --side: Steve_il approach_pick_side_scene.ARM_LOOK; the ranges: from the 3000 demos of
# data/approach_pick_side_v1 the 0.5 / 99.5 percentiles of each demo's extremes + 0.1 (a few swing the elbow far round)
SIDE_ARM_LOOK = [-3.649, -2.018, 1.769, -2.313, -1.132, -0.263]
SIDE_MIN_FROM_LOOK = np.array([-0.32, -0.26, -1.46, -0.65, -1.05, -0.98])
SIDE_MAX_FROM_LOOK = np.array([0.79, 1.53, 0.74, 1.43, 0.33, 1.22])
SIDE_REACH, SIDE_HALF_WIDTH = 0.29, 0.35  # [m] the footprint, seen from the table
ZED_EXPOSURE, ZED_GAIN = 496, 102  # raw; on automatic the desk is overexposed and swallows the cube (2026-12-26)
WRIST_EXPOSURE, WRIST_GAIN = 80, 64  # on automatic the dark carpet makes the desk and the cube's white side burn out
GAP_DISAGREE = 0.10  # [m]
NOT_FOLLOWING = 0.25  # [m] sent to the base while it has not moved (up to 0.14 while the casters turn; 2026-12-27: after an E-stop it got no /cmd_vel at all)
TOO_FAR = 0.40  # [m] the base stopped for good farther than this from the table: the arm cannot reach, end the run
RELEASE_UP = 0.08  # [m] --stack: done once the TCP is this far above where the gripper let go
MAX_STEP = 0.2  # [rad] per joint and 0.1 s (the demos' targets: 0.08 at the 99th percentile, at most 0.15)
APPROACH_SPEED = np.array([0.25, 0.25, 0.5])  # [m/s, m/s, rad/s] Steve_il approach_pick_scene.APPROACH_SPEED
HOLD = 0.15  # [s] the last twist held after a chunk while the next one is on its way (0.3 until 2026-12-18)
DT = 0.1
SMOOTH_DT = 0.05  # [s] --smooth: the trajectory's point spacing
IMAGE = (640, 480)  # sent to the server (masks at full resolution)
SIZE = (128, 96)  # the policy's depth, Steve_il wrist_camera.D435I
JPEG_QUALITY = 90
CLOSED, FORCE = 0.7929, 20.0
HOLDING = (0.15, 0.65)  # [rad] gripper reading when closed on something (empty: 0.712; the 5 cm cube: 0.32)
OPEN_MAX = 0.1  # [rad] gripper reading at the start: open
STALE = 0.5  # [s] camera images / odometry older than this: stop
GAP_FRAMES = 10  # depth frames measured for the start gap
GAP_MIN_OK = 6  # of them measured, at least
GAP_SPREAD = 0.04  # [m] the measured gaps' 20-80 % spread, at most
CAM = '/gripper_camera/camera'

p = argparse.ArgumentParser()
p.add_argument('--dry', action='store_true', help='stream and ask, move nothing (no /cmd_vel either)')
p.add_argument('--log', default=None, help='save every frame (JPEG + state) and every chunk here')
p.add_argument('--max-time', type=float, default=60.0)
p.add_argument('--max-drive', type=float, default=1.0, help='[m] farthest the base may get from where it started')
p.add_argument('--min-start-gap', type=float, default=0.88, help='[m] footprint to the table edge at the start')
p.add_argument('--max-start-gap', type=float, default=1.12, help='[m]')
p.add_argument('--max-start-yaw', type=float, default=22.0, help='[deg] the table edge turned from square at the start')
p.add_argument('--stop-gap', type=float, default=0.20, help='[m] the base stops for good this close (predicted)')
p.add_argument('--lead', type=float, default=0.8,
               help='[s] the gap is predicted this far ahead at the current speed (0.4 until 2026-12-19: the base '
                    'went on 0.12 m after the lock and stopped 0.16 m from the table)')
p.add_argument('--cap', action='store_true',
               help='instead of the --lead lock: the base\'s speed capped by the gap left to --stop-gap (base_cap: '
                    'it can still stop even if it gets its twists base_cap.DELAY s late), stopped for good '
                    'base_cap.LOCK from it')
p.add_argument('--hard-gap', type=float, default=0.12, help='[m] the whole run stops this close (odometry)')
p.add_argument('--scan-stop', type=float, default=0.15, help='[m] a scanner point this close ahead: the base stops')
p.add_argument('--speed-scale', type=float, default=0.6, help='policy twists times this (direction kept)')
p.add_argument('--smooth', action='store_true',
               help='each chunk\'s arm as one smooth rest-to-rest motion (smooth_chunk), longer where it must be')
p.add_argument('--v-max', type=float, default=smooth_chunk.V_MAX, help='[rad/s] --smooth: per joint')
p.add_argument('--a-max', type=float, default=smooth_chunk.A_MAX, help='[rad/s^2] --smooth: per joint')
p.add_argument('--server-timeout', type=float, default=3.0, help='[s]')
p.add_argument('--port', type=int, default=5555)
p.add_argument('--table-z', type=float, default=0.717, help='[m] table top in base_link (twin check 2026-12-15)')
p.add_argument('--clearance', type=float, default=0.020, help='[m] lowest TCP height above the table top')
p.add_argument('--lift', type=float, default=0.10, help='[m] stop once the held cube is this far up (not --stack)')
p.add_argument('--stack', action='store_true', help='an approach_stack policy (see above)')
p.add_argument('--side', action='store_true', help='an approach_pick_side policy (see above)')
args = p.parse_args()
if args.side and args.stack:
    p.error('--side or --stack')
FROM_LOOK = (STACK_MIN_FROM_LOOK, STACK_MAX_FROM_LOOK) if args.stack else (MIN_FROM_LOOK, MAX_FROM_LOOK)
REACH, HALF_WIDTH = table_gap.BASE_FRONT_X, table_gap.BASE_HALF_WIDTH
if args.side:
    ARM_LOOK, FROM_LOOK = SIDE_ARM_LOOK, (SIDE_MIN_FROM_LOOK, SIDE_MAX_FROM_LOOK)
    REACH, HALF_WIDTH = SIDE_REACH, SIDE_HALF_WIDTH

# rclpy's own SIGINT handler shuts the context down at once, before the finally below can send the base a zero
# twist and write run.json (2026-12-18); without it Ctrl-C is a KeyboardInterrupt in the main loop, and SIGTERM too
rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
signal.signal(signal.SIGTERM, signal.default_int_handler)
node = rclpy.create_node('approach_pick_policy_bridge')
lock, send_lock = threading.Lock(), threading.Lock()
latest = {}  # joints, images (with their arrival time), odom
# shared with the ROS thread: the chunk the base follows, the base stopped for good, frames, an error to stop on
S = {'cmd_log': [], 'drive_log': [], 'lock_t': None, 'chunk': None, 'base_locked': False, 'streaming': False, 'frame': 0, 'error': None, 'odom_start': None,
     'last_rgb': None, 'sock': None, 'goal': None, 'gap': None, 'edge': None, 'poses': {}, 'sent': 0.0, 'lock_why': None, 'scan_T': None, 'scan_min': {},
     'spin': True}
sensor = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def on_joints(m):
    with lock:
        for n, q in zip(m.name, m.position):
            if n in NAMES or n == GRIPPER_JOINT:
                latest[n] = q


def on_odom(m):
    t, pos, r = m.twist.twist, m.pose.pose.position, m.pose.pose.orientation
    yaw = 2 * float(np.arctan2(r.z, r.w))
    with lock:
        latest['odom'] = (np.array([t.linear.x, t.linear.y, t.angular.z]), np.array([pos.x, pos.y]), time.monotonic(), yaw)


def keep(key):
    def cb(m):
        with lock:
            latest[key] = (m, time.monotonic())
    return cb


def img_to_np(msg):
    if msg.encoding in ('16UC1', 'mono16'):
        a = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
        return a[:, :msg.width].copy()
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    a = a.reshape(msg.height, msg.width, 3)
    return a.copy() if msg.encoding == 'rgb8' else a[:, :, ::-1].copy()  # -> RGB


node.create_subscription(JointState, '/joint_states', on_joints, 10)
node.create_subscription(Odometry, '/odom', on_odom, 10)
node.create_subscription(Image, f'{CAM}/color/image_raw', keep('rgb'), sensor)
node.create_subscription(Image, f'{CAM}/aligned_depth_to_color/image_raw', keep('depth'), sensor)
node.create_subscription(CameraInfo, f'{CAM}/color/camera_info', keep('info'), sensor)


def on_scan(name):
    """Closest scanner point ahead of the footprint (within its width): [m] ahead of the front, with its time."""
    def cb(m):
        T = (S['scan_T'] or {}).get(name)
        if T is None:
            return
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + m.angle_increment * np.arange(r.size)
        ok = np.isfinite(r) & (r > max(m.range_min, 0.05)) & (r < m.range_max)
        p = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], -1)[ok] @ T[:3, :3].T + T[:3, 3]
        if args.side:  # x to the robot's right
            p = np.stack([-p[:, 1], p[:, 0], p[:, 2]], -1)
        ahead = p[(p[:, 0] > REACH - 0.02) & (np.abs(p[:, 1]) < HALF_WIDTH + 0.05)]
        d = float(np.min(ahead[:, 0]) - REACH) if len(ahead) else np.inf
        with lock:
            S['scan_min'][name] = (d, time.monotonic())
    return cb


def on_drives(m):
    """The base driver's wheel commands (100 Hz): when it is told to stop, does it? (2026-12-19: the base went on
    0.5 s at full speed after the bridge's zero twists.)"""
    if S['streaming'] and m.points:
        v = [abs(x) for n, x in zip(m.joint_names, m.points[0].velocities) if 'wheel' in n]
        S['drive_log'].append((time.monotonic(), max(v) if v else np.nan))


node.create_subscription(JointTrajectory, '/drives/joint_trajectory', on_drives, 10)

for _name in ('lidar_1', 'lidar_2'):
    node.create_subscription(LaserScan, f'/{_name}/scan', on_scan(_name), sensor)
desc = []
node.create_subscription(String, '/robot_description', lambda m: desc.append(m.data),
                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                    reliability=ReliabilityPolicy.RELIABLE))
cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)
arm = ActionClient(node, FollowJointTrajectory, '/scaled_joint_trajectory_controller/follow_joint_trajectory')
grip = ActionClient(node, GripperCommand, '/gripper_controller/gripper_cmd')


class Tower(threading.Thread):
    """The ZED 2i's newest stereo image as a JPEG, encoded outside the ROS thread."""

    def __init__(self):
        super().__init__(daemon=True)
        import zed_exposure
        import zed_sender
        self.camera = zed_sender.Camera(zed_sender.DEVICE, 15)
        self.camera.start()
        self.newest, self.quit, self.sensors = None, threading.Event(), None
        if self.camera.newest(-1)[2] is None:
            raise RuntimeError('no image from the ZED')
        try:
            self.sensors = zed_exposure.Sensors()
            got = self.sensors.set(ZED_EXPOSURE, ZED_GAIN)
            if any(tuple(g) != (ZED_EXPOSURE, ZED_GAIN) for g in got):
                raise RuntimeError(f'ZED exposure not set: {got}')
        except Exception:
            self.close()
            raise
        time.sleep(0.5)  # the frames exposed before that
        self.start()

    def run(self):
        last = -1
        while not self.quit.is_set():
            last, stamp, raw = self.camera.newest(last)
            jpeg = cv2.imencode('.jpg', cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUYV), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            self.newest = (jpeg.reshape(-1), stamp)

    def get(self):
        """The newest JPEG, or None if there is none younger than STALE (``stamp``: capture time, wall clock)."""
        n = self.newest
        return None if n is None or time.time() - n[1] > STALE else n[0]

    def close(self):
        """The automatic exposure back on, the camera closed (before Python exits: zed_sender)."""
        self.quit.set()
        try:
            if self.sensors is not None:
                self.sensors.auto(True)
                self.sensors.close()
        finally:
            self.camera.stop.set()
            self.camera.join(timeout=12)


TOWER = None  # --side: a Tower, from main


def fail(msg):
    """From the ROS thread: the main loop stops on it."""
    with lock:
        if S['error'] is None:
            S['error'] = msg
        S['base_locked'] = True


def lock_base(why):
    """The base stops for good (the arm goes on)."""
    with lock:
        if not S['base_locked']:
            S['base_locked'], S['lock_why'], S['lock_t'] = True, why, time.monotonic()
            print(f'  base stopped for good: {why}', flush=True)


def pose():
    """The base's pose (x, y, yaw) in the odometry's frame now; None without odometry."""
    with lock:
        odom = latest.get('odom')
    return None if odom is None or len(odom) < 4 else (*odom[1], odom[3])


def gap_left(at=None):
    """[m] footprint to the measured edge line with the base at the odometry pose ``at`` (default: now); None before the
    measurement."""
    at = pose() if at is None else at
    if S['gap'] is None or (S['edge'] is None or at is None) and not args.dry:
        return None
    if S['edge'] is None or at is None:
        return S['gap']  # --dry without a base
    dist, yaw, (x0, y0, a0) = S['edge']
    dx, dy = at[0] - x0, at[1] - y0
    x, y = np.cos(a0) * dx + np.sin(a0) * dy, -np.sin(a0) * dx + np.cos(a0) * dy  # in base_link at the measurement
    if args.side:
        x, y = -y, x  # x to the robot's right, as measured
    turn = (at[2] - a0 + np.pi) % (2 * np.pi) - np.pi
    return table_gap.gap_after(dist, yaw, (x, y, turn), REACH, HALF_WIDTH)


def base_guard(now):
    """Every 0.05 s while the base may move: stop it near the table or near anything the scanners see."""
    with lock:
        odom, scans = latest.get('odom'), dict(S['scan_min'])
    if args.dry or S['gap'] is None or not S['streaming']:
        return
    left = gap_left()
    if left is None:
        return fail('no odometry pose: the gap to the table is unknown')
    if left <= args.hard_gap:
        return fail(f'{left:.2f} m from the table (--hard-gap {args.hard_gap})')
    speed = 0.0 if odom is None else float(np.linalg.norm(odom[0][:2]))
    if args.cap and left - args.stop_gap <= base_cap.LOCK:
        lock_base(f'{left:.2f} m from the table at {speed:.2f} m/s (--cap, --stop-gap {args.stop_gap})')
    elif not args.cap and left - speed * args.lead <= args.stop_gap:
        lock_base(f'{left:.2f} m from the table at {speed:.2f} m/s (--stop-gap {args.stop_gap})')
    for name in ('lidar_1', 'lidar_2'):
        d, t = scans.get(name, (None, 0.0))
        if d is None or now - t > STALE:
            return fail(f'{name} scan stopped')
        if d <= args.scan_stop:
            lock_base(f'{name} sees something {d:.2f} m ahead of the base (--scan-stop {args.scan_stop})')


def current_twist(now):
    """The twist the base should have now: the chunk's step, then the last one held for HOLD, else zero."""
    with lock:
        chunk, locked = S['chunk'], S['base_locked']
    if chunk is None or locked:
        return np.zeros(3)
    t0, twists, step = chunk  # step: [s] each twist's time (DT, longer for a stretched --smooth chunk)
    k = int((now - t0) // step)
    if 0 <= k < len(twists):
        return twists[k] * args.speed_scale
    if k >= len(twists) and now - t0 < len(twists) * step + HOLD:
        return twists[-1] * args.speed_scale
    return np.zeros(3)


def publish_twist(v):
    m = Twist()
    m.linear.x, m.linear.y, m.angular.z = float(v[0]), float(v[1]), float(v[2])
    cmd_pub.publish(m)


CAP = base_cap.BaseCap(0.05)  # cmd_tick's period


def cmd_tick():
    now = time.monotonic()
    base_guard(now)
    if not args.dry:
        v = current_twist(now)
        if args.cap and S['streaming']:
            left = gap_left()
            v = CAP(v, -1.0 if left is None else left - args.stop_gap)  # no measurement: no driving
        publish_twist(v)
        if S['streaming']:
            S['sent'] += 0.05 * float(np.hypot(v[0], v[1]))
            if S['sent'] > NOT_FOLLOWING and driven() < 0.02:
                fail(f'the base does not follow: {S["sent"]:.2f} m commanded, {driven():.2f} m driven')
            with lock:
                odom = latest.get('odom')
            S['cmd_log'].append((now, *v, *(odom[0][:3] if odom is not None else (np.nan,) * 3), driven()))


def frame_tick():
    """One frame to the server (every 0.1 s while streaming)."""
    with lock:
        if not S['streaming'] or S['error']:
            return
        rgb, depth, odom = latest.get('rgb'), latest.get('depth'), latest.get('odom')
        q = [latest.get(n) for n in NAMES]
        g = latest.get(GRIPPER_JOINT)
    now = time.monotonic()
    if rgb is None or depth is None or now - rgb[1] > STALE or now - depth[1] > STALE:
        return fail('camera images stopped')
    if rgb[0] is S['last_rgb']:
        return  # no new image since the last frame (the camera runs at 30 Hz: should not happen)
    if any(v is None for v in q) or g is None:
        return fail('no joint states')
    if odom is None or now - odom[2] > STALE:
        if not args.dry:
            return fail('/odom stopped (is the base running?)')
        odom = (np.zeros(3), np.zeros(2), now)
    S['last_rgb'] = rgb[0]
    if len(odom) > 3:
        S['poses'][S['frame']] = (*odom[1], odom[3])  # for check_tower_gap
    image = img_to_np(rgb[0])
    if image.shape[1::-1] != IMAGE:
        image = cv2.resize(image, IMAGE, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode('.jpg', image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    d = cv2.resize(img_to_np(depth[0]), SIZE, interpolation=cv2.INTER_NEAREST)
    i = S['frame']
    msg = {'kind': 'frame', 'index': np.int64(i), 'jpeg': jpeg.reshape(-1), 'depth_mm': d,
           'arm_q': np.array(q, dtype=float), 'gripper_reading': np.float64(g), 'odom': odom[0]}
    if args.side:
        msg['tower_jpeg'] = TOWER.get()
        if msg['tower_jpeg'] is None:
            return fail('the tower camera\'s images stopped')
        msg['cam_T'] = CAMERA.fk(dict(zip(NAMES, q)))  # the server keeps "table" only at the table's height
    try:
        with send_lock:
            wire.send(S['sock'], **msg)
    except OSError as e:
        return fail(f'server connection: {e}')
    S['frame'] = i + 1
    if args.log:
        jpeg.tofile(os.path.join(args.log, f'frame_{i:05d}.jpg'))
        if args.side:
            msg['tower_jpeg'].tofile(os.path.join(args.log, f'tower_{i:05d}.jpg'))
        np.savez(os.path.join(args.log, f'frame_{i:05d}.npz'), depth_mm=d, arm_q=msg['arm_q'], gripper_reading=g,
                 odom=odom[0], odom_xy=odom[1], odom_yaw=odom[3] if len(odom) > 3 else 0.0, t=now)


node.create_timer(0.05, cmd_tick)
node.create_timer(DT, frame_tick)
executor = SingleThreadedExecutor()
executor.add_node(node)


def spin():
    while S['spin']:
        executor.spin_once(timeout_sec=0.05)


def wrist_exposure(**values):
    """Set the wrist camera's rgb_camera.* parameters, in this order; True if the camera took them all."""
    client = node.create_client(SetParameters, CAM + '/set_parameters')
    if not client.wait_for_service(timeout_sec=3.0):
        return False
    ok = True
    for name, v in values.items():
        value = (ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=v) if isinstance(v, bool) else
                 ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=v))
        fut = client.call_async(SetParameters.Request(parameters=[Parameter(name='rgb_camera.' + name, value=value)]))
        ok = wait(fut, 3.0) and fut.result().results[0].successful and ok
    return ok


def wrist_exposure_auto():
    """Once, while the node still lives: at the end of the run, or at exit when it did not get that far."""
    if S.pop('wrist_fixed', False) and not wrist_exposure(enable_auto_exposure=True):
        print('wrist camera: automatic exposure NOT back on', flush=True)


def wait(fut, timeout):
    end = time.monotonic() + timeout
    while not fut.done() and time.monotonic() < end:
        time.sleep(0.005)
    return fut.done()


def joints():
    with lock:
        return np.array([latest[n] for n in NAMES]), float(latest[GRIPPER_JOINT])


def gripper_goal(closed):
    goal = GripperCommand.Goal()
    goal.command.position, goal.command.max_effort = (CLOSED if closed else 0.0), FORCE
    return grip.send_goal_async(goal)


def tcp_z(q):
    return CHAIN.fk(dict(zip(NAMES, q)))[2, 3]


def floor(targets):
    """Targets with the TCP at least FLOOR high (raised straight up where below); how many were raised."""
    out, n = [], 0
    for q in targets:
        q = np.array(q, dtype=float)
        for it in range(8):
            T = CHAIN.fk(dict(zip(NAMES, q)))
            dz = FLOOR - T[2, 3]
            if dz <= 1e-4:
                break
            J = CHAIN.jacobian(dict(zip(NAMES, q)), NAMES)
            q = q + np.linalg.pinv(J) @ np.array([0, 0, dz + 5e-4, 0, 0, 0])
            n += 1 if it == 0 else 0
        out.append(q)
    return np.array(out), n


def lifted(z_close):
    """While the gripper holds something: the TCP at least --lift above where it closed."""
    if z_close is None:
        return False
    q, g = joints()
    return HOLDING[0] < g < HOLDING[1] and tcp_z(q) - z_close >= args.lift


def check(targets, twists, q_now):
    prev = q_now
    lo, hi = FROM_LOOK
    for k, q in enumerate(targets):
        d = q - np.array(ARM_LOOK)
        out = (d < lo) | (d > hi)
        if out.any():
            j = int(np.argmax(out))
            return f'step {k}: joint {j} target {d[j]:+.2f} rad from the look pose, outside the demos\' range'
        jump = np.max(np.abs(q - prev))
        if jump > MAX_STEP:
            return f'step {k}: target jumps {jump:.3f} rad in 0.1 s'
        prev = q
    if (np.abs(twists) > APPROACH_SPEED * 1.05).any():
        return f'base twist {np.abs(twists).max(axis=0).round(3).tolist()} over the approach speed'
    return None


def path_problem(path):
    """Why a smoothed arm path [m, 6] may not run (outside the demos' joint range, the TCP under the floor), or None."""
    lo, hi = FROM_LOOK
    d = path - np.array(ARM_LOOK)
    if ((d < lo) | (d > hi)).any():
        return 'leaves the demos\' joint range'
    z = min(CHAIN.fk(dict(zip(NAMES, q)))[2, 3] for q in path[::2])
    if z < FLOOR - 0.003:
        return f'goes {100 * (FLOOR - z):.1f} cm under the table floor'
    return None


def driven():
    """[m] the base's distance from where it started (odometry)."""
    with lock:
        odom, start = latest.get('odom'), S['odom_start']
    return 0.0 if odom is None or start is None else float(np.linalg.norm(odom[1] - start))


def execute(targets, twists, q_now, stop_when):
    """One arm trajectory through the targets (a point every DT; --smooth: one smooth motion, a point every
    SMOOTH_DT) and the base twists alongside."""
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = NAMES
    duration, step, plan = DT * len(targets), DT, None
    if args.smooth:
        sc = smooth_chunk.SmoothChunk(q_now, targets, DT, args.v_max, args.a_max)
        t = np.append(np.arange(1, int(round(sc.duration / SMOOTH_DT))) * SMOOTH_DT, sc.duration)
        pq, pv, pa = sc.at(t)
        why = path_problem(pq)
        if why:
            print(f'  smooth path {why}: this chunk as it is', flush=True)
        else:
            plan = (t, pq, pv, pa)
            duration, step = sc.duration, DT * sc.stretch
            twists = np.asarray(twists) / sc.stretch  # the base covers the same ground in the longer time
            print(f'  smooth: {sc.duration:.1f} s (path within {sc.fit_err:.3f} rad of the targets)', flush=True)
    if plan is None:
        pts = np.vstack([q_now, targets])
        vs = [(pts[k + 1] - pts[k - 1]) / (2 * DT) if k + 1 < len(pts) else np.zeros(6) for k in range(1, len(pts))]
        plan = (DT * np.arange(1, len(pts)), pts[1:], np.array(vs), None)
    for k, t in enumerate(plan[0]):
        pt = JointTrajectoryPoint(positions=[float(x) for x in plan[1][k]], velocities=[float(x) for x in plan[2][k]])
        if plan[3] is not None:
            pt.accelerations = [float(x) for x in plan[3][k]]
        pt.time_from_start = Duration(sec=int(t), nanosec=int(round((t % 1) * 1e9)))
        goal.trajectory.points.append(pt)
    f = arm.send_goal_async(goal)
    if not wait(f, 2) or not f.result().accepted:
        raise RuntimeError('trajectory not accepted')
    start = time.monotonic()
    with lock:
        S['chunk'] = (start, np.array(twists), step)
    handle = f.result()
    S['goal'] = handle  # cancelled on the way out, whatever stops the run
    r = handle.get_result_async()
    end = start + duration + 3
    while not r.done() and time.monotonic() < end:
        why = stop_when()
        if why:
            handle.cancel_goal_async()
            time.sleep(0.3)
            return why
        time.sleep(0.005)
    if not r.done():
        handle.cancel_goal_async()
        raise RuntimeError('trajectory did not finish')
    if r.result().result.error_code != 0:
        raise RuntimeError(f'trajectory error {r.result().result.error_code} {r.result().result.error_string}')
    S['goal'] = None
    return None


def ask(sock, **msg):
    with send_lock:
        wire.send(sock, **msg)
    return wire.recv(sock)


def wrist_gaps(q0, desc):
    """``table_gap.measure`` of GAP_FRAMES wrist depth frames."""
    end = time.monotonic() + 3
    while not all(k in latest for k in ('depth', 'info')) and time.monotonic() < end:
        time.sleep(0.05)
    with lock:
        depth, info = latest.get('depth'), latest.get('info')
    if depth is None or info is None:
        sys.exit('no depth image or camera_info: not running')
    cam = Chain(desc, 'base_link', 'droid_d435i').fk(dict(zip(NAMES, q0)))  # colour optical frame (2026-12-15)
    # one frame can be off (2026-12-19: ~1 in 10 even after table_gap drops bad strips): the median of GAP_FRAMES
    out, seen, end = [], None, time.monotonic() + 4
    while len(out) < GAP_FRAMES and time.monotonic() < end:
        with lock:
            depth = latest.get('depth')
        if depth is None or depth[1] == seen:
            time.sleep(0.02)
            continue
        seen = depth[1]
        d = img_to_np(depth[0]).astype(float) / 1000.0
        K = np.array(info[0].k, dtype=float).reshape(3, 3)
        if d.shape[::-1] != (info[0].width, info[0].height):
            K = table_gap.scale_K(K, (info[0].width, info[0].height), d.shape[::-1])
        out.append(table_gap.measure(d, K, cam, args.table_z))
    return out


def tower_gaps(sock):
    """The same from GAP_FRAMES stereo images of the tower camera, measured by the server."""
    out, last, end = [], None, time.monotonic() + 8
    while len(out) < GAP_FRAMES and time.monotonic() < end:
        jpeg = TOWER.get()
        if jpeg is None or jpeg is last:
            time.sleep(0.02)
            continue
        last = jpeg
        a = ask(sock, kind='gap', tower_jpeg=jpeg)
        if str(a['kind']) != 'gap':
            sys.exit(f'server: {a.get("message", a["kind"])}')
        out.append({'ok': bool(a['ok']), 'why': str(a['why']), **{k: float(a[k]) for k in ('gap', 'yaw', 'dist')}})
    return out


def check_tower_gap(measured, frame):
    """The tower camera's gap in ``frame`` (some 0.3 s old): it must agree with the odometry's of that moment."""
    left = gap_left(S['poses'].get(frame))
    if left is None or S['base_locked'] or not np.isfinite(measured):
        return
    if measured <= args.hard_gap or abs(measured - left) > GAP_DISAGREE:
        lock_base(f'the tower camera measures {measured:.2f} m to the table, the odometry leaves {left:.2f} m')


def stopped_too_far():
    """Why the run is over although nothing failed: the base stopped for good out of the arm's reach; else None."""
    left = gap_left()
    if S['lock_why'] and left is not None and left > TOO_FAR:
        return f'the base stopped {left:.2f} m from the table, out of reach ({S["lock_why"]})'
    return None


def main():
    global CHAIN, FLOOR, TOWER, CAMERA
    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    atexit.register(lambda: (S.__setitem__('spin', False), spinner.join(timeout=1.0)))  # also on sys.exit
    if not args.dry and (not arm.wait_for_server(timeout_sec=5) or not grip.wait_for_server(timeout_sec=5)):
        sys.exit('arm or gripper action server missing')
    end = time.monotonic() + 5
    while (not desc or not all(n in latest for n in (*NAMES, GRIPPER_JOINT))) and time.monotonic() < end:
        time.sleep(0.05)
    if not desc:
        sys.exit('no /robot_description: no table floor, not running')
    CHAIN, FLOOR = Chain(desc[0], 'base_link', 'gripper_tcp'), args.table_z + args.clearance
    S['scan_T'] = {n: Chain(desc[0], 'base_link', f'{n}_link').fk({}) for n in ('lidar_1', 'lidar_2')}
    q0, g0 = joints()
    off = np.max(np.abs(q0 - np.array(ARM_LOOK)))
    print(f'arm {off:.3f} rad from the look pose, gripper reading {g0:.3f}', flush=True)
    if not args.dry and (off > START_TOL or g0 > OPEN_MAX):
        sys.exit('not in the look pose with the gripper open: not running')
    with lock:
        odom = latest.get('odom')
    if odom is None and not args.dry:
        sys.exit('no /odom: start the base (real_steve_bringup base.launch.py)')
    S['odom_start'] = None if odom is None else odom[1].copy()
    if args.side:
        CAMERA = Chain(desc[0], 'base_link', 'droid_d435i')
        atexit.register(wrist_exposure_auto)
        S['wrist_fixed'] = True
        if not wrist_exposure(enable_auto_exposure=False, exposure=WRIST_EXPOSURE, gain=WRIST_GAIN):
            sys.exit('wrist camera: exposure not set, not running')
        TOWER = Tower()
        atexit.register(TOWER.close)
    sock = socket.create_connection(('127.0.0.1', args.port), timeout=args.server_timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    meas_all = tower_gaps(sock) if args.side else wrist_gaps(q0, desc[0])
    good = [m for m in meas_all if m['ok']]
    meas = {'ok': False, 'why': f'the edge measured in {len(good)} of {len(meas_all)} frames (need {GAP_MIN_OK})'}
    if len(good) >= GAP_MIN_OK:
        gaps, yaws = np.array([m['gap'] for m in good]), np.array([m['yaw'] for m in good])
        meas = {'ok': True, 'gap': float(np.median(gaps)), 'yaw': float(np.median(yaws)),
                'dist': float(np.median([m['dist'] for m in good])), 'frames': len(good),
                'spread': float(np.percentile(gaps, 80) - np.percentile(gaps, 20))}
        if meas['spread'] > GAP_SPREAD:
            meas = {'ok': False, 'why': f'the frames disagree: gaps {np.round(np.sort(gaps), 3).tolist()}'}
    if not meas['ok']:
        print(f'table edge not measured: {meas["why"]}', flush=True)
        if not args.dry:
            sys.exit('no start gap: not running')
    else:
        print(f'table edge: footprint {meas["gap"]:.2f} m from it (base_link {meas["dist"]:.2f} m), turned '
              f'{np.degrees(meas["yaw"]):+.1f} deg, median of {meas["frames"]} frames (20-80 % spread '
              f'{meas["spread"] * 100:.1f} cm); allowed {args.min_start_gap:.2f}-{args.max_start_gap:.2f} m, '
              f'{args.max_start_yaw:.0f} deg', flush=True)
        bad = not (args.min_start_gap <= meas['gap'] <= args.max_start_gap) or abs(np.degrees(meas['yaw'])) > args.max_start_yaw
        if bad and not args.dry:
            sys.exit('start gap or yaw outside the demos\' range: not running')
        at = pose()
        # dist from the median gap, so that gap_left() starts at it
        S['edge'] = None if at is None else (meas['gap'] + table_gap.front_reach(meas['yaw'], REACH, HALF_WIDTH), meas['yaw'], at)
        S['gap'] = meas['gap']
        print(f'base: stops for good {args.stop_gap:.2f} m from the table (after ~{meas["gap"] - args.stop_gap:.2f} m), '
              f'run stops at {args.hard_gap:.2f} m or {args.max_drive:.2f} m driven; twists x {args.speed_scale}', flush=True)
    end = time.monotonic() + 3  # both scanners must have reported (2026-12-19: lidar_2 had not yet: run failed)
    while time.monotonic() < end:
        with lock:
            scans = dict(S['scan_min'])
        if all(n in scans and time.monotonic() - scans[n][1] < STALE for n in ('lidar_1', 'lidar_2')):
            break
        time.sleep(0.05)
    else:
        if not args.dry:
            sys.exit(f'scanners not both reporting ({sorted(scans)}): not running')
    print('scanners: nearest ahead of the footprint', {k: round(v[0], 2) for k, v in scans.items()}, flush=True)
    if args.log:
        os.makedirs(args.log, exist_ok=True)
    S['sock'] = sock
    if str(ask(sock, kind='reset')['kind']) != 'ready':
        sys.exit('server not ready')
    with lock:
        S['streaming'] = True
    t0, step, closed, z_close, chunks, why = time.monotonic(), 0, False, None, 0, None
    grip_state = {'held': False, 'z_open': None}  # --stack: the cube was held; where the gripper let go
    while S['frame'] < 1 and time.monotonic() - t0 < 2:
        time.sleep(0.01)
    try:
        while time.monotonic() - t0 < args.max_time:
            if S['error']:
                why = S['error']
                break
            ans = ask(sock, kind='act')
            if str(ans['kind']) != 'chunk':
                why = f'server: {ans.get("message", ans["kind"])}'
                break
            q_now, _ = joints()
            targets, raised = floor(ans['arm'])
            want, twists = ans['closed'], np.array(ans['twist'])
            if closed or want[0]:
                twists = np.zeros_like(twists)  # the base stands still for the pick
            if args.side:
                check_tower_gap(float(ans['tower_gap']), int(ans['frames'][-1]))
            err = check(targets, twists, q_now)
            print(f'[{time.monotonic() - t0:5.1f} s] chunk {chunks} (frames {ans["frames"].tolist()}): '
                  f'{float(ans["ms"]):.0f} ms, cube {int(ans["cube_state"])} table {int(ans["table_state"])}, '
                  f'twist {np.round(twists[0], 3).tolist()}, driven {driven():.2f} m, move '
                  f'{np.max(np.abs(targets[-1] - q_now)):.3f} rad, TCP {tcp_z(q_now) - args.table_z:.3f} m up'
                  f'{f" ({raised} raised to the floor)" if raised else ""}, closed {want.astype(int).tolist()}',
                  flush=True)
            if args.side:
                left = gap_left(S['poses'].get(int(ans['frames'][-1])))
                print(f'          tower: cube {int(ans["tower_cube_state"])} table {int(ans["tower_table_state"])}, gap '
                      f'{float(ans["tower_gap"]):.2f} m (odometry {-1 if left is None else left:.2f} m)', flush=True)
            if args.log:
                np.savez(os.path.join(args.log, f'chunk_{chunks:04d}.npz'), targets=targets, twists=twists,
                         closed=want, frames=ans['frames'], labels=ans['labels'], q_now=q_now,
                         ms=ans['ms'], skipped=ans['skipped'], **{k: v for k, v in ans.items() if k.startswith('tower_')})
            chunks += 1
            if err and not args.dry:
                why = err
                break
            if args.dry:
                if err:
                    print(f'  would stop here: {err}', flush=True)
                time.sleep(len(targets) * DT)
                step += len(targets)
                continue
            if bool(want[0]) != closed:  # the gripper follows the chunk's first step
                closed = bool(want[0])
                if closed:
                    with lock:
                        S['base_locked'] = True
                gripper_goal(closed)
                z_close = tcp_z(q_now) if closed else None
                if not closed and grip_state['held']:
                    grip_state['z_open'] = tcp_z(q_now)  # let go of the cube (on the red one, if all went well)
                print('  gripper', 'close (base stopped)' if closed else 'open', flush=True)
            # --stack: the policy lets go part-way through a chunk (the retreat follows in the same chunk), so the
            # gripper opens at that step, as in the simulation (2026-12-19: following the first step only, it never
            # opened and the arm took the cube back up four times)
            open_at = (int(np.argmin(want)) if args.stack and closed and not want.all() else None)

            def stop_when():
                nonlocal closed, z_close
                if open_at is not None and closed and S['chunk'] is not None:
                    c0, _, cstep = S['chunk']
                    if time.monotonic() >= c0 + open_at * cstep:
                        closed, z_close = False, None
                        gripper_goal(False)
                        if grip_state['held']:
                            grip_state['z_open'] = tcp_z(joints()[0])
                        print(f'  gripper open (step {open_at} of the chunk)', flush=True)
                if S['error'] or stopped_too_far():
                    return S['error'] or stopped_too_far()
                if driven() > args.max_drive:
                    return f'drove {driven():.2f} m (--max-drive {args.max_drive})'
                if not args.stack:
                    return 'lifted' if lifted(z_close) else None
                q, g = joints()
                if closed and HOLDING[0] < g < HOLDING[1]:
                    grip_state['held'] = True
                if grip_state['z_open'] is not None and tcp_z(q) - grip_state['z_open'] >= RELEASE_UP:
                    return 'placed'
                return None
            why = execute(targets, twists, q_now, stop_when) or stop_when()
            if why:
                break
            step += len(targets)
        else:
            why = f'time limit {args.max_time:.0f} s'
    except KeyboardInterrupt:
        why = 'Ctrl-C'
    except Exception as e:  # stop the base and the arm on anything
        why = f'{type(e).__name__}: {e}'
    finally:
        with lock:
            S['base_locked'], S['streaming'] = True, False
        if S['goal'] is not None:  # an arm trajectory still running: stop it
            S['goal'].cancel_goal_async()
            time.sleep(0.2)
        if not args.dry:
            for _ in range(3):
                publish_twist(np.zeros(3))
                time.sleep(0.02)
        if why == 'lifted':
            print(f'lifted: the cube {args.lift:.2f} m up, gripper reading {joints()[1]:.3f}; done', flush=True)
        elif why == 'placed':
            print(f'placed: the gripper let go and the arm is {RELEASE_UP:.2f} m up; done', flush=True)
        else:
            print('STOP:', why, flush=True)
        sock.close()
        if args.log:
            json.dump({'chunks': chunks, 'steps': step, 'frames': S['frame'], 'time': time.monotonic() - t0,
                       'end': why, 'driven': driven(), 'start_gap': S['gap'], 'base_stop': S['lock_why'],
                       'lock_t': None if S['lock_t'] is None else S['lock_t'] - t0},
                      open(os.path.join(args.log, 'run.json'), 'w'))
            if S['cmd_log']:  # every /cmd_vel sent while streaming: t (as run.json), twist, odom twist, driven
                c = np.array(S['cmd_log'], dtype=float)
                c[:, 0] -= t0
                np.save(os.path.join(args.log, 'cmd_vel.npy'), c)
            if S['drive_log']:  # the driver's wheel commands: t (as run.json), the largest wheel speed [rad/s]
                c = np.array(S['drive_log'], dtype=float)
                c[:, 0] -= t0
                np.save(os.path.join(args.log, 'drives.npy'), c)
        wrist_exposure_auto()
        S['spin'] = False
        spinner.join(timeout=1.0)
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
