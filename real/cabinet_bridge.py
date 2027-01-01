#!/usr/bin/env python3
"""Run an open_door, shelf_pick, cabinet_full or close_door policy on the real robot, its left side to the cabinet. open_door,
shelf_pick and close_door: the base stands still, only the arm and the gripper move, and nothing is sent to the base. cabinet_full: the base
first drives up to the cabinet (cabinet_drive.py), then stands still for the rest of the run. The policy server
(``scripts/serve_policy.py``, on the workstation, reached through ``ssh -R 5555:127.0.0.1:5555 steve``) masks both cameras'
images and runs the policy.

    python3 cabinet_bridge.py open_door --where           # only measure where the handle and the box are; nothing moves
    python3 cabinet_bridge.py open_door --dry             # stream frames, ask the policy, print; nothing moves
    python3 cabinet_bridge.py open_door --log RUN_DIR     # the real thing, the arm in ARM_REST, the gripper open

    python3 cabinet_bridge.py cabinet_full --max-drive 0.2 --log RUN_DIR   # already at the cabinet: only small corrections
    python3 cabinet_bridge.py cabinet_full --old --max-drive 0.2 --log RUN_DIR   # with cabinet_full_v2
    python3 cabinet_bridge.py close_door --log RUN_DIR    # the door open; from ARM_REST or right after cabinet_full

Runs on the robot (ROS 2 Humble, rclpy, numpy, cv2; no torch), next to ``wire.py``, ``kinematics.py``, ``smooth_chunk.py``,
``cabinet_drive.py``, ``base_cap.py``, ``clearance.py`` with ``clearance.npz``,
``zed_sender.py`` and ``zed_exposure.py``. Every 0.1 s the newest wrist image and depth, the tower's stereo image and the
arm's joints go to the server; the main loop asks for a chunk (0.8 s of joint targets), checks it and runs it as one smooth
trajectory. The gripper follows each chunk's first step.

Safety; every stop cancels the arm's trajectory, the gripper stays as it is:
* before anything moves the server measures the handle (open_door) or the box (shelf_pick) in the tower camera's image: it
  must be where the demonstrations had it (``Task.ref_lo`` / ``ref_hi``), else the robot stands wrong and nothing runs;
* the arm must start within ``START_TOL`` of ``ARM_REST`` (close_door: or where cabinet_full leaves it) with the gripper open;
* every target within the demonstrations' joint range, the TCP within their range around the handle or the box, at most
  ``MAX_STEP`` from the target before (``MAX_FIRST`` from the arm to the first); the smoothed path too;
* the wrist camera at least ``clearance.CAMERA_MIN`` from the arm, the arm ``BODY_MIN`` from the robot's body and the tower;
* the force at the wrist: more than ``--max-force`` away from its value at the start and the run stops (the door needs ~5 N);
* the base must not move (odometry, if there is any); camera images and joint states must keep coming; a server error or no
  answer within ``--server-timeout``; ``--max-time``; Ctrl-C.
cabinet_full also:
* the base goes only while the arm rests; it is locked for good once the policy moves the arm, and the arm may only start if the
  robot then stands where the demonstrations did it (``STOP_LO`` / ``STOP_HI``, measured by the tower camera);
* the base's speed is capped by the distance left, the run stops ``cabinet_drive.HARD_GAP`` from the cabinet, after
  ``--max-drive``, when the camera and the odometry disagree, or when the base does not follow;
* the gripper opens and closes at the chunk's step that says so, not at its start; the run stops if it carries nothing to the top.
Done: cabinet_full once the gripper has let go on top and the hand is back. open_door and
close_door once the policy has stopped moving with the TCP out of the door's way; shelf_pick once the held box is
``OUT`` m out of where it was gripped (it stays in the gripper).
Run it with someone at the E-stop and the teach pendant's speed slider low for the first runs.
"""
import argparse
import atexit
import json
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')  # before numpy: its helper threads spin and take the cameras' time
import signal
import socket
import sys
import threading
import time
from collections import deque, namedtuple

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import smooth_chunk  # noqa: E402  (on the robot: copied next to this file)
except ImportError:  # in the repository
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'source', 'steve_il', 'policy'))
    import smooth_chunk  # noqa: E402
import wire  # noqa: E402
import cabinet_drive  # noqa: E402
import clearance  # noqa: E402
from kinematics import Chain  # noqa: E402

NAMES = ['ur5eshoulder_pan_joint', 'ur5eshoulder_lift_joint', 'ur5eelbow_joint',
         'ur5ewrist_1_joint', 'ur5ewrist_2_joint', 'ur5ewrist_3_joint']
GRIPPER_JOINT = 'robotiq_85_left_knuckle_joint'
ARM_REST = np.array([-3.1402, -1.5698, -1.5703, -4.7300, -1.5667, -3.0655])  # Steve_il cabinet_scene.ARM_REST
START_TOL = 0.04  # [rad] (the demonstrations: 0.03)
JOINT_MARGIN = 0.08  # [rad] beyond the demonstrations' range
TCP_MARGIN = np.array([0.03, 0.015, 0.03])  # [m] base_link; y is into the cabinet
# where the robot may stand: inside the demonstrations (3 degrees; ``ref_lo`` / ``ref_hi``). open_door_v4 in 250 simulated runs:
# 249, also with the closed handle at base_link x 0.33 .. 0.40 m (57 of 57; there v2 often failed)
YAW_MAX = np.radians(2.5)
BOX_GAP = 0.49  # [m] shelf_pick: at least this far from the cabinet; closer the arm comes back within 1.5 cm of the robot's body
REF_MARGIN = np.array([-0.02, 0.0, 0.03])  # [m] beyond the demonstrations' range

# From the demonstrations of open_door_v4 (the hand turned 20 degrees: not for v1 .. v3), shelf_pick_v2 (2026-12-29; the 0.5 / 99.5 percentiles of each one's extremes): joints
# [rad]; ``tcp`` (x and y for the door up to 3.5 cm wider, for all 250 simulated runs): gripper_tcp minus the reference point (handle of the closed door, box) [m]; ``ref``: where that point was
# in base_link [m] (open_door's x from 0.360, not the demonstrations' 0.336: a door that is not quite closed is noticed)
Task = namedtuple('Task', 'ref joint_lo joint_hi tcp_lo tcp_hi ref_lo ref_hi')
TASKS = {
    'open_door': Task('handle', [-3.532, -2.637, -2.251, -4.759, -1.675, -3.295], [-2.125, -1.446, -1.212, -1.828, -0.206, -2.442],
                      [-0.500, -0.555, -0.024], [0.070, 0.024, 0.329], [0.360, 0.710, 0.780], [0.558, 0.844, 0.780]),
    'shelf_pick': Task('box', [-3.241, -3.170, -2.247, -4.759, -1.807, -3.249], [-2.498, -1.478, -0.392, -1.586, -0.783, -2.720],
                       [-0.042, -0.748, -0.013], [0.247, 0.008, 0.465], [0.059, 0.884, 0.642], [0.351, 1.056, 0.642]),
    # cabinet_full_v5 (2027-01-01: the open gripper at the door, then a look at the box; 3000 demonstrations)
    'cabinet_full': Task('handle', [-3.430, -3.059, -2.204, -4.760, -1.887, -3.277], [-2.259, -1.498, -0.641, -1.682, -0.214, -2.668],
                         [-0.526, -0.543, -0.148], [-0.001, 0.201, 0.330], [0.374, 0.780, 0.780], [0.524, 0.848, 0.780]),
    # close_door_v2 (2026-12-31: the open gripper; 1500 demonstrations)
    'close_door': Task('handle', [-3.496, -2.625, -2.221, -4.758, -1.794, -3.216], [-2.264, -1.457, -1.243, -1.923, -0.588, -2.445],
                       [-0.072, -0.569, -0.025], [0.523, 0.040, 0.329], [-0.133, 0.774, 0.780], [0.085, 0.855, 0.780]),
}  # (close_door's ref x is 2 cm wider than the demonstrations', which ``REF_MARGIN`` takes off again)
# ``--old``: the policies before those
OLD = {
    'cabinet_full': Task('handle', [-3.394, -3.112, -2.163, -4.759, -1.881, -3.249], [-2.243, -1.503, -0.519, -1.716, -0.337, -2.569],
                         [-0.500, -0.547, -0.148], [0.053, 0.213, 0.330], [0.377, 0.780, 0.780], [0.528, 0.849, 0.780]),  # v2
    'close_door': Task('handle', [-3.345, -2.654, -2.192, -4.759, -1.678, -3.225], [-2.158, -1.456, -1.175, -1.896, -0.419, -2.311],
                       [-0.072, -0.570, -0.025], [0.462, 0.023, 0.329], [-0.133, 0.774, 0.780], [0.085, 0.855, 0.780]),  # v1
}
# close_door also starts where cabinet_full leaves the arm (300 sampled ends: the joints' range)
AFTER_FULL = np.array([-3.328, -1.899, -2.182, -2.708, -1.758, -3.205]), np.array([-2.486, -1.574, -1.781, -2.412, -0.880, -3.060])
# cabinet_full: where the arm may start to work: the handle in base_link [m] and the front's heading (the demonstrations: +-5 cm,
# 0.52 .. 0.56 m from the cabinet, 2.5 degrees)
STOP_LO, STOP_HI, STOP_YAW = np.array([0.375, 0.76]), np.array([0.525, 0.86]), np.radians(4.0)
# ... and where the run may start: the distance to the cabinet, how far to the side of where it is to stop, the heading
START_GAP, START_SIDE, START_YAW, HANDLE_AHEAD = (0.49, 1.17), 0.27, np.radians(11.0), 0.45  # [m] (the handle's x when it stands there)
ARM_AWAY = 0.10  # [rad] a joint this far from ARM_REST: the arm works, the base is locked
BASE_STILL = 0.01  # [m/s], [rad/s]
RELEASE_BACK = 0.20  # [m] done: the TCP this far back from where it let go
BOX_BELOW = -0.07  # [m] the gripper closes this far below the handle's middle: on the box (its centre 0.14 m below)
TOP_UP, EMPTY = 0.15, 0.68  # [m] above the handle's middle with that gripper reading [rad]: it carries nothing
MAX_STEP = 0.15  # [rad] per joint and 0.1 s between two targets (the demonstrations: at most 0.11)
# [rad] from the arm to a chunk's first target: also the arm's lag behind its targets in the simulation (420 open_door demonstrations:
# at most 0.20, over 0.15 in half of them; a real run stopped on 0.16, 2026-12-31). The motion itself is slowed down to ``--v-max``
MAX_FIRST = 0.22
DT, SMOOTH_DT = 0.1, 0.05
IMAGE, SIZE, JPEG_QUALITY = (640, 480), (128, 96), 90
CLOSED, FORCE = 0.7929, 20.0
HOLDING = (0.15, 0.65)  # [rad] gripper reading when closed on something (empty: 0.712)
OPEN_MAX = 0.1
STALE = 0.5  # [s]
# [s] the wrist camera's images may be this late while only the arm moves: on USB 2, next to the ZED, its colour images stop for up to
# 2.7 s (robot, 2026-12-31). A chunk's motion does not use them; before each decision the arm stands and waits for a new one (``fresh``)
WRIST_STALE = 4.0
PAIRED = 0.3  # [s] a colour image is sent only with a depth image this new
BASE_MOVED = 0.02  # [m]
OUT = 0.24  # [m] shelf_pick: the TCP this far back from where it closed (the demonstrations: 0.28)
STILL, STILL_AFTER = 0.015, 6.0  # done: chunks that move no joint further than this [rad], after this time [s] ...
# ... so many in a row and the TCP this far [m] back from its deepest point. open_door: a run whose door stopped 1 cm before the end stood
# still for two chunks each time, 12 cm back, then went to the handle again until the time was up (robot, 2026-12-31)
STILL_BACK = {'open_door': (2, 0.10), 'close_door': (3, 0.05)}
WHERE_FRAMES = 5
CAM = '/gripper_camera/camera'
SCANNERS = ('lidar_1', 'lidar_2')
POLL = 0.01  # [s] the newest joint states and force are picked up this often: a callback for each of the arm's 1000 messages a second
# took a CPU core of its own (rehearsal of 2026-12-29), and the images came late


class Newest:
    """A raw subscription outside the executor; ``poll`` hands on the newest message of each size (the arm's and the gripper's
    joint states share a topic and differ in size)."""

    def __init__(self, node, msg_type, topic, qos, callback):
        from rclpy.serialization import deserialize_message

        self.type, self.callback, self.unpack = msg_type, callback, deserialize_message
        self.sub = node.create_subscription(msg_type, topic, callback, qos, raw=True)

    def poll(self):
        found = {}
        with self.sub.handle:
            while (m := self.sub.handle.take_message(self.type, True)) is not None:
                found[len(m[0])] = m[0]
        for raw in found.values():
            self.callback(self.unpack(raw, self.type))


class Limits:
    """The checks on where the arm may go; ``ref``: the handle or the box in base_link."""

    def __init__(self, task, chain, ref):
        self.chain, self.ref, self.clearance = chain, np.asarray(ref, float), clearance.Clearance()
        self.joint_lo, self.joint_hi = np.array(task.joint_lo) - JOINT_MARGIN, np.array(task.joint_hi) + JOINT_MARGIN
        self.tcp_lo, self.tcp_hi = np.array(task.tcp_lo) - TCP_MARGIN, np.array(task.tcp_hi) + TCP_MARGIN

    def tcp(self, q):
        return self.chain.fk(dict(zip(NAMES, q)))[:3, 3]

    def problem(self, path):
        """Why the arm may not go through the joint positions [n, 6], or None."""
        for q in path:
            out = (q < self.joint_lo) | (q > self.joint_hi)
            if out.any():
                j = int(np.argmax(out))
                return f'joint {j} at {q[j]:+.2f} rad, outside the demonstrations\' {self.joint_lo[j]:+.2f}..{self.joint_hi[j]:+.2f}'
            d = self.tcp(q) - self.ref
            out = (d < self.tcp_lo) | (d > self.tcp_hi)
            if out.any():
                k = int(np.argmax(out))
                return (f'TCP {"xyz"[k]} {d[k]:+.3f} m from the reference point, outside the demonstrations\' '
                        f'{self.tcp_lo[k]:+.3f}..{self.tcp_hi[k]:+.3f}')
        return self.clearance.problem(path)

    def check(self, targets, q_now):
        steps = np.abs(np.diff(np.vstack([q_now, targets]), axis=0)).max(axis=1)
        over = steps > np.where(np.arange(len(steps)) == 0, MAX_FIRST, MAX_STEP)
        if over.any():
            k = int(over.argmax())
            return f'step {k}: target jumps {steps[k]:.3f} rad in 0.1 s'
        return self.problem(targets)


def reference(task, found, front):
    """What the policy is told (Steve_il ``cabinet_scene.reference``): the door's face behind the handle, or the box's
    centre, and the heading of the cabinet's front; base_link."""
    return np.array([found[0], front[0] if task.ref == 'handle' else found[1], front[1]])


def placement_problem(task, found, front):
    """Why the robot does not stand as in the demonstrations, or None. ``found``: the reference point in base_link;
    ``front``: y of the cabinet's front [m] and its heading [rad]."""
    if not np.isfinite(found).all():
        return f'the {task.ref} was not found'
    if not np.isfinite(front).all():
        return "the cabinet's front was not found"
    if abs(front[1]) > YAW_MAX:
        return (f'turn the robot {np.degrees(abs(front[1])):.0f} degrees to the {"left" if front[1] > 0 else "right"} '
                '(its left side is not parallel to the cabinet)')
    gap = cabinet_drive.gap_to([found[0], front[0]], front[1])
    if task.ref == 'box' and gap < BOX_GAP:
        return f'move the robot {100 * (BOX_GAP + 0.02 - gap):.0f} cm away from the cabinet ({gap:.2f} m)'
    lo, hi = np.array(task.ref_lo) - REF_MARGIN, np.array(task.ref_hi) + REF_MARGIN
    names = ('forwards', 'backwards'), ('towards the cabinet', 'away from the cabinet'), ('up', 'down')
    why = []
    for k in range(3):
        if found[k] > hi[k]:
            why.append(f'move the robot {100 * (found[k] - (task.ref_lo[k] + task.ref_hi[k]) / 2):.0f} cm {names[k][0]}')
        elif found[k] < lo[k]:
            why.append(f'move the robot {100 * ((task.ref_lo[k] + task.ref_hi[k]) / 2 - found[k]):.0f} cm {names[k][1]}')
    if why and not lo[2] <= found[2] <= hi[2]:
        return f'the {task.ref} is measured at height {found[2]:.2f} m, expected {task.ref_lo[2]:.2f} m'
    if task in (TASKS['close_door'], OLD['close_door']) and found[0] > hi[0] + 0.15:  # a shut door's handle is 0.49 m further ahead
        return 'the door is not fully open'
    if why and task.ref == 'handle' and found[0] < lo[0] - 0.15:  # an open door's handle is up to 0.49 m further back
        why.insert(0, 'close the door and measure again, or')
    return '; '.join(why).replace('or;', 'or') or None


def full_start_problem(found, front):
    """Why cabinet_full may not start from here, or None."""
    if not (np.isfinite(found).all() and np.isfinite(front).all()):
        return "the handle or the cabinet's front was not found"
    if abs(front[1]) > START_YAW:
        return f'turn the robot {np.degrees(abs(front[1])):.0f} degrees to the {"left" if front[1] > 0 else "right"}'
    gap = cabinet_drive.gap_to([found[0], front[0]], front[1])
    if not START_GAP[0] <= gap <= START_GAP[1]:
        return f'{gap:.2f} m from the cabinet, the demonstrations started at {START_GAP[0]:.2f}..{START_GAP[1]:.2f}'
    side = np.cos(front[1]) * found[0] + np.sin(front[1]) * found[1] - HANDLE_AHEAD  # along the cabinet's front
    if abs(side) > START_SIDE:
        return f'move the robot {100 * abs(side):.0f} cm {"forwards" if side > 0 else "backwards"}'
    return None


def stop_problem(handle, front):
    """Why the arm may not start to work from here (cabinet_full, the base has stopped), or None."""
    out = (handle[:2] < STOP_LO) | (handle[:2] > STOP_HI)
    if out.any() or abs(front[1]) > STOP_YAW:
        return (f'the policy starts the arm with the handle at {np.round(handle[:2], 3).tolist()}, turned {np.degrees(front[1]):.1f} '
                f'degrees; the demonstrations: {STOP_LO.tolist()} .. {STOP_HI.tolist()}, {np.degrees(STOP_YAW):.0f} degrees')
    return None


def start_problem(name, q, gripper):
    """Why the arm may not start from the joints ``q``, or None."""
    at_rest = np.abs(q - ARM_REST).max() <= START_TOL
    after_full = name == 'close_door' and (q >= AFTER_FULL[0] - 0.1).all() and (q <= AFTER_FULL[1] + 0.1).all()
    return None if gripper <= OPEN_MAX and (at_rest or after_full) else 'not in the start pose with the gripper open'


def change_at(want, closed):
    """The chunk's first step where the gripper is to change, or None."""
    k = np.flatnonzero(np.asarray(want, bool) != closed)
    return int(k[0]) if len(k) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('task', choices=list(TASKS))
    p.add_argument('--old', action='store_true', help='the limits of cabinet_full_v2 and close_door_v1 (closed gripper at the door)')
    p.add_argument('--where', action='store_true', help='measure the handle and the box, then end; nothing moves')
    p.add_argument('--dry', action='store_true', help='stream and ask, move nothing')
    p.add_argument('--log', default=None, help='save every frame and every chunk here')
    p.add_argument('--max-time', type=float, default=None, help='[s] (60; cabinet_full 120)')
    p.add_argument('--max-drive', type=float, default=cabinet_drive.MAX_DRIVE, help='[m] cabinet_full: the base at most this far')
    p.add_argument('--max-force', type=float, default=35.0, help='[N] change of the force at the wrist')
    p.add_argument('--no-force', action='store_true', help='run without force readings')
    p.add_argument('--v-max', type=float, default=smooth_chunk.V_MAX, help='[rad/s] per joint')
    p.add_argument('--a-max', type=float, default=smooth_chunk.A_MAX, help='[rad/s^2] per joint')
    p.add_argument('--zed-exposure', type=int, nargs=2, default=None, metavar=('EXPOSURE', 'GAIN'),
                   help='fix the tower camera\'s (raw; default: automatic, on which box and handle were found 2026-12-27)')
    p.add_argument('--server-timeout', type=float, default=5.0)
    p.add_argument('--port', type=int, default=5555)
    args = p.parse_args()
    if args.old and args.task not in OLD:
        p.error(f'--old: only for {list(OLD)}')
    args.max_time = args.max_time or (120.0 if args.task == 'cabinet_full' else 60.0)
    run(args)


def run(args):  # noqa: C901
    import rclpy
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory, GripperCommand
    from geometry_msgs.msg import Twist, WrenchStamped
    from nav_msgs.msg import Odometry
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image, JointState, LaserScan
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectoryPoint

    task = (OLD if args.old else TASKS)[args.task]
    full = args.task == 'cabinet_full'
    drive = cabinet_drive.Drive(max_drive=args.max_drive) if full else None
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = rclpy.create_node('cabinet_policy_bridge')
    lock, send_lock = threading.Lock(), threading.Lock()
    latest, desc = {}, []
    S = {'streaming': False, 'frame': 0, 'error': None, 'last_rgb': None, 'goal': None, 'spin': True, 'force0': None,
         'odom0': None, 'force_max': 0.0, 'scan_T': {}, 'scan': {}, 'poses': {}, 'cmd_log': []}
    forces = deque(maxlen=5)
    track = deque(maxlen=200)  # (time, odometry pose), to know where the base was when a picture was taken
    sensor = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

    def fail(msg):
        with lock:
            S['error'] = S['error'] or msg

    def on_joints(m):
        with lock:
            latest.update({n: q for n, q in zip(m.name, m.position) if n in NAMES or n == GRIPPER_JOINT})
            if NAMES[0] in m.name:  # the arm's, not the gripper's
                latest['joints_t'] = time.monotonic()

    def on_odom(m):
        xy = np.array([m.pose.pose.position.x, m.pose.pose.position.y])
        r, t = m.pose.pose.orientation, m.twist.twist
        with lock:
            latest['odom'] = ((*xy, 2 * np.arctan2(r.z, r.w)), np.array([t.linear.x, t.linear.y, t.angular.z]), time.monotonic())
            track.append((latest['odom'][2], latest['odom'][0]))
        if full and drive.locked is None:
            S['odom0'] = None
        elif S['odom0'] is None:
            S['odom0'] = xy
        elif S['streaming'] and np.linalg.norm(xy - S['odom0']) > (2 * BASE_MOVED if full else BASE_MOVED):
            fail('the base moved')

    def on_wrench(m):
        f = m.wrench.force
        forces.append((f.x, f.y, f.z))
        latest['force_t'] = time.monotonic()
        if S['force0'] is not None and len(forces) == forces.maxlen:
            d = float(np.linalg.norm(np.median(np.array(forces), axis=0) - S['force0']))
            S['force_max'] = max(S['force_max'], d)
            if d > args.max_force:
                fail(f'{d:.0f} N at the wrist (--max-force {args.max_force:.0f})')

    def keep(key):
        def cb(m):
            with lock:
                latest[key] = (m, time.monotonic())
        return cb

    def to_np(msg):
        if msg.encoding in ('16UC1', 'mono16'):
            a = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
            return a[:, :msg.width].copy()
        a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        a = a.reshape(msg.height, msg.width, 3)
        return a.copy() if msg.encoding == 'rgb8' else a[:, :, ::-1].copy()  # -> RGB

    node.create_subscription(Odometry, '/odom', on_odom, 10)
    quiet = rclpy.create_node('cabinet_policy_bridge_arm')  # never spun: its messages wait until they are polled
    many = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
    arm_topics = [Newest(quiet, JointState, '/joint_states', many, on_joints),
                  Newest(quiet, WrenchStamped, '/force_torque_sensor_broadcaster/wrench', many, on_wrench)]

    def arm_tick():
        for t in arm_topics:
            t.poll()

    node.create_subscription(Image, f'{CAM}/color/image_raw', keep('rgb'), sensor)
    node.create_subscription(Image, f'{CAM}/aligned_depth_to_color/image_raw', keep('depth'), sensor)
    node.create_subscription(String, '/robot_description', lambda m: desc.append(m.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                        reliability=ReliabilityPolicy.RELIABLE))
    arm = ActionClient(node, FollowJointTrajectory, '/scaled_joint_trajectory_controller/follow_joint_trajectory')
    grip = ActionClient(node, GripperCommand, '/gripper_controller/gripper_cmd')
    tower, sock = None, None

    def pose():
        """The base's odometry pose, or None if it is missing or old."""
        with lock:
            o = latest.get('odom')
        return None if o is None or time.monotonic() - o[2] > STALE else o[0]

    def pose_at(t):
        """The base's odometry pose at the time ``t``, or None."""
        with lock:
            times, poses = [p[0] for p in track], [p[1] for p in track]
        if not times or t - times[-1] > STALE or times[0] - t > STALE:
            return None
        poses = np.array(poses)
        poses[:, 2] = np.unwrap(poses[:, 2])
        return tuple(float(np.interp(t, times, poses[:, k])) for k in range(3))

    def base_still():
        with lock:
            o = latest.get('odom')
        return o is not None and np.hypot(*o[1][:2]) < BASE_STILL and abs(o[1][2]) < BASE_STILL

    if full:
        def on_scan(name):
            def cb(m):
                T = S['scan_T'].get(name)
                if T is None:
                    return
                r = np.asarray(m.ranges, dtype=float)
                a = m.angle_min + m.angle_increment * np.arange(r.size)
                ok = np.isfinite(r) & (r > max(m.range_min, 0.05)) & (r < m.range_max)
                q = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], -1)[ok] @ T[:3, :3].T + T[:3, 3]
                left = q[(q[:, 1] > cabinet_drive.REACH - 0.02) & (np.abs(q[:, 0]) < cabinet_drive.HALF_LENGTH + 0.05), 1]
                S['scan'][name] = (float(left.min()) - cabinet_drive.REACH if len(left) else np.inf, time.monotonic())
            return cb

        for name in SCANNERS:
            node.create_subscription(LaserScan, f'/{name}/scan', on_scan(name), sensor)
    base = node.create_publisher(Twist, '/cmd_vel', 10) if full and not (args.dry or args.where) else None

    def send_twist(t):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = (float(v) for v in t)
        base.publish(m)

    def base_tick():
        """Every cabinet_drive.PERIOD s: the base's twist; zero whenever anything is wrong."""
        if not S['streaming'] or S['error']:
            return send_twist(np.zeros(3))
        now, scans = time.monotonic(), dict(S['scan'])
        if drive.locked is None and any(n not in scans or now - scans[n][1] > STALE for n in SCANNERS):
            send_twist(np.zeros(3))
            return fail('a laser scanner stopped')
        was, at = drive.locked, pose()
        t, why = drive.tick(now, at, min((s[0] for s in scans.values()), default=np.inf))
        send_twist(t)
        S['cmd_log'].append((now, *t, *(at or (np.nan,) * 3)))
        if why:
            fail(why)
        if drive.locked != was:
            print(f'  base stopped for good: {drive.locked}', flush=True)

    def frame_tick():
        if not S['streaming'] or S['error']:
            return
        with lock:
            rgb, depth, jt = latest.get('rgb'), latest.get('depth'), latest.get('joints_t', 0.0)
            q, g = [latest.get(n) for n in NAMES], latest.get(GRIPPER_JOINT)
        now = time.monotonic()
        late = STALE if full and not S.get('at_work') else WRIST_STALE  # cabinet_full: the base may be driving by them
        if rgb is None or depth is None or now - rgb[1] > late or now - depth[1] > late:
            return fail('wrist camera images stopped')
        if now - jt > STALE:
            return fail('joint states stopped')
        if not args.dry and not args.no_force and now - latest.get('force_t', 0.0) > STALE:
            return fail('force readings stopped')
        shot = tower.shot()
        if shot is None:
            return fail('the tower camera\'s images stopped')
        jpeg2, taken = shot
        if rgb[0] is S['last_rgb'] or now - depth[1] > PAIRED:
            return
        S['last_rgb'] = rgb[0]
        image = to_np(rgb[0])
        if image.shape[1::-1] != IMAGE:
            image = cv2.resize(image, IMAGE, interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode('.jpg', image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].reshape(-1)
        d, i = cv2.resize(to_np(depth[0]), SIZE, interpolation=cv2.INTER_NEAREST), S['frame']
        try:
            with send_lock:
                wire.send(sock, kind='frame', index=np.int64(i), jpeg=jpeg, depth_mm=d, arm_q=np.array(q, dtype=float),
                          gripper_reading=np.float64(g), odom=np.zeros(3), tower_jpeg=jpeg2, cam_T=np.eye(4))
        except OSError as e:
            return fail(f'server connection: {e}')
        if full:
            S['poses'][i] = pose_at(taken)
        S['frame'], S['seen_t'] = i + 1, rgb[1]
        if args.log:
            jpeg.tofile(os.path.join(args.log, f'frame_{i:05d}.jpg'))
            jpeg2.tofile(os.path.join(args.log, f'tower_{i:05d}.jpg'))
            np.savez(os.path.join(args.log, f'frame_{i:05d}.npz'), depth_mm=d, arm_q=q, gripper_reading=g, t=now,
                     force=np.array(forces[-1]) if forces else np.full(3, np.nan))

    node.create_timer(POLL, arm_tick)
    node.create_timer(DT, frame_tick)
    if base is not None:
        node.create_timer(cabinet_drive.PERIOD, base_tick)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        while S['spin']:
            executor.spin_once(timeout_sec=0.05)

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    atexit.register(lambda: (S.__setitem__('spin', False), spinner.join(timeout=1.0)))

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

    def ask(**msg):
        with send_lock:
            wire.send(sock, **msg)
        return wire.recv(sock)

    # -- before anything moves -------------------------------------------------------------------------------------
    moving = not (args.dry or args.where)
    end = time.monotonic() + 5
    while (not desc or not all(n in latest for n in (*NAMES, GRIPPER_JOINT))) and time.monotonic() < end:
        time.sleep(0.05)
    if not desc or not all(n in latest for n in (*NAMES, GRIPPER_JOINT)):
        sys.exit('no /robot_description or joint states: not running')
    chain = Chain(desc[0], 'base_link', 'gripper_tcp')
    q0, g0 = joints()
    off = float(np.max(np.abs(q0 - ARM_REST)))
    print(f'arm {off:.3f} rad from the start pose, gripper reading {g0:.3f}', flush=True)
    if moving:
        why = start_problem(args.task, q0, g0)
        if why:
            sys.exit(f'{why}: not running')
        if not arm.wait_for_server(timeout_sec=5) or not grip.wait_for_server(timeout_sec=5):
            sys.exit('arm or gripper action server missing')
        if full:
            S['scan_T'] = {n: Chain(desc[0], 'base_link', f'{n}_link').fk({}) for n in SCANNERS}
            end = time.monotonic() + 3
            while (pose() is None or len(S['scan']) < len(SCANNERS)) and time.monotonic() < end:
                time.sleep(0.02)
            if pose() is None or len(S['scan']) < len(SCANNERS):
                sys.exit(f'odometry {"missing" if pose() is None else "ok"}, scanners {sorted(S["scan"])}: not running')
            if base.get_subscription_count() < 1:
                sys.exit('nothing listens to /cmd_vel: not running')
        if not args.no_force:
            end = time.monotonic() + 3
            while len(forces) < forces.maxlen and time.monotonic() < end:
                time.sleep(0.02)
            if len(forces) < forces.maxlen:
                sys.exit('no force readings: not running (--no-force to run without)')
    from zed_view import Tower  # opens the camera: only now
    tower = Tower(args.zed_exposure)
    atexit.register(tower.close)
    sock = socket.create_connection(('127.0.0.1', args.port), timeout=args.server_timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    seen, fronts, last, end = [], [], None, time.monotonic() + 15
    while len(seen) < WHERE_FRAMES and time.monotonic() < end:
        jpeg = tower.get()
        if jpeg is None or jpeg is last:
            time.sleep(0.02)
            continue
        last, a = jpeg, ask(kind='where', tower_jpeg=jpeg)
        if str(a['kind']) != 'where':
            sys.exit(f'server: {a.get("message", a["kind"])}')
        seen.append([a['handle'], a['box']])
        fronts.append(a['front'])
    if len(seen) < WHERE_FRAMES:
        sys.exit('no tower camera images: not running')
    seen = np.array(seen, dtype=float)  # [frames, handle | box, 3]
    where = {}
    for k, name in enumerate(('handle', 'box')):
        ok = np.isfinite(seen[:, k]).all(axis=1)
        where[name] = np.median(seen[ok, k], axis=0) if ok.sum() * 2 > len(ok) else np.full(3, np.nan)
        print(f'{name}: seen in {ok.sum()} of {len(ok)} frames, base_link {np.round(where[name], 3).tolist()}', flush=True)
    fronts = np.array(fronts, dtype=float)
    ok = np.isfinite(fronts).all(axis=1)
    front = np.median(fronts[ok], axis=0) if ok.sum() * 2 > len(ok) else np.full(2, np.nan)
    print(f'cabinet front: y {front[0]:.3f} m at the handle, turned {np.degrees(front[1]):.1f} deg', flush=True)
    why = full_start_problem(where['handle'], front) if full else placement_problem(task, where[task.ref], front)
    if full and why is None:
        at = pose() or (0.0, 0.0, 0.0)
        drive.measured(where['handle'], front, at)
        print(f'{drive.gap(at):.2f} m from the cabinet; the base stops for good at {drive.stop_gap:.2f} m, the run at '
              f'{drive.hard_gap:.2f} m or after {drive.max_drive:.2f} m', flush=True)
    print(f'{args.task}: the robot stands ' + ('as in the demonstrations' if why is None else f'WRONG: {why}'), flush=True)
    if args.where or (why and moving):
        sys.exit(0 if args.where else 'not running')
    limits = Limits(task, chain, where[task.ref])
    why = None if full else limits.problem([q0])
    if why and moving:
        sys.exit(f'start pose: {why}: not running')
    if args.log:
        os.makedirs(args.log, exist_ok=True)
    if str(ask(kind='reset', reference=reference(task, where[task.ref], front))['kind']) != 'ready':
        sys.exit('server not ready')

    def execute(targets, q_now, stop_when, twists=None, resting=False):
        """One smooth arm trajectory through the targets; why it was stopped, or None."""
        sc = smooth_chunk.SmoothChunk(q_now, targets, DT, args.v_max, args.a_max)
        t = np.append(np.arange(1, int(round(sc.duration / SMOOTH_DT))) * SMOOTH_DT, sc.duration)
        path = sc.at(t)
        if resting:  # on the way to the cabinet its limits mean nothing yet
            problem = 'the arm leaves its rest' if np.abs(path[0] - ARM_REST).max() > ARM_AWAY + 0.02 else None
        else:
            problem = limits.problem(path[0])
        if problem:
            return f'smooth path: {problem}'
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = NAMES
        for k, s in enumerate(t):
            pt = JointTrajectoryPoint(**{n: [float(x) for x in v[k]] for n, v in
                                         zip(('positions', 'velocities', 'accelerations'), path)})
            pt.time_from_start = Duration(sec=int(s), nanosec=int(round((s % 1) * 1e9)))
            goal.trajectory.points.append(pt)
        f = arm.send_goal_async(goal)
        if not wait(f, 2) or not f.result().accepted:
            raise RuntimeError('trajectory not accepted')
        handle = S['goal'] = f.result()
        S['chunk_t'] = (time.monotonic(), DT * sc.stretch)
        if twists is not None:
            drive.run(S['chunk_t'][0], np.asarray(twists) / sc.stretch, DT * sc.stretch)
        r = handle.get_result_async()
        end = time.monotonic() + 4 * sc.duration + 3  # the speed slider may be low
        while not r.done() and time.monotonic() < end:
            why = S['error'] or stop_when()
            if why:
                return why
            time.sleep(0.005)
        if not r.done():
            raise RuntimeError('trajectory did not finish')
        if r.result().result.error_code != 0:
            raise RuntimeError(f'trajectory error {r.result().result.error_code} {r.result().result.error_string}')
        S['goal'] = None
        return None

    # -- the run ---------------------------------------------------------------------------------------------------
    if forces:
        S['force0'] = np.median(np.array(forces), axis=0)
    if args.no_force or args.dry:
        S['force0'] = None
    S['streaming'] = True
    t0, closed, y_close, deepest, still, chunks, why = time.monotonic(), False, None, -np.inf, 0, 0, None

    def stop_when():
        nonlocal deepest
        q, g = joints()
        y = limits.tcp(q)[1]
        deepest = max(deepest, y)
        if args.task == 'shelf_pick' and y_close is not None and HOLDING[0] < g < HOLDING[1] and y_close - y >= OUT:
            return 'box out'
        if full:
            nonlocal closed, released, grabbed
            if turn_at is not None and closed != want_after and time.monotonic() - S['chunk_t'][0] >= turn_at * S['chunk_t'][1]:
                closed = want_after
                gripper_goal(closed)
                print(f'  gripper {"close" if closed else "open"} (step {turn_at} of the chunk)', flush=True)
                grabbed = closed and limits.tcp(q)[2] - limits.ref[2] < BOX_BELOW  # not when it closes for the door
                if not closed and carried:
                    released = y
            if released is not None and released - y >= RELEASE_BACK:
                return 'placed'
        return None

    def fresh(since):
        """Waits until an image taken after ``since`` (the arm at rest) is with the server, or ``frame_tick`` gives up; how long [s]."""
        t = time.monotonic()
        while S.get('seen_t', 0.0) < since and not S['error'] and time.monotonic() - t < 2 * WRIST_STALE:
            time.sleep(0.005)
        if S.get('seen_t', 0.0) < since and not S['error']:
            fail('no new wrist camera image')
        return time.monotonic() - t

    rest_t = 0.0  # when the arm last came to rest
    turn_at, want_after, grabbed, carried, released = None, False, False, False, None
    while S['frame'] < 1 and time.monotonic() - t0 < 2:
        time.sleep(0.01)
    try:
        while why is None:
            if time.monotonic() - t0 > args.max_time:
                why = f'time limit {args.max_time:.0f} s'
                break
            if S['error']:
                why = S['error']
                break
            if not full or S.get('at_work'):  # the base stands: the arm waits for a new image
                late = fresh(rest_t)
                if late > STALE:
                    print(f'  waited {late:.1f} s for the wrist camera', flush=True)
                if S['error']:
                    continue
            ans = ask(kind='act')
            if str(ans['kind']) != 'chunk':
                why = f'server: {ans.get("message", ans["kind"])}'
                break
            q_now, g = joints()
            targets, want = np.array(ans['arm']), ans['closed']
            twists, away = None, False
            if full:
                i, at = int(ans['frames'][-1]), pose()
                if drive.locked is None or not S.get('at_work'):
                    err = drive.measured(ans['handle'], ans['front'], S['poses'].get(i) or at or (0.0, 0.0, 0.0))
                    S['poses'] = {k: v for k, v in S['poses'].items() if k >= i}
                    if err and not args.dry:
                        why = err
                        break
                    handle, face = drive.now(at or (0.0, 0.0, 0.0))
                    limits.ref = handle
                    away = max(np.abs(targets - ARM_REST).max(), np.abs(q_now - ARM_REST).max()) > ARM_AWAY
                twists = np.zeros_like(ans['twist']) if S.get('at_work') or away else np.array(ans['twist'])
                print(f'          base: {drive.gap(at) if at else np.nan:.3f} m from the cabinet, driven {drive.driven(at) if at else 0:.2f} m, '
                      f'twist {np.round(twists[0], 3).tolist()}, handle seen {np.round(ans["handle"], 3).tolist()}', flush=True)
                if not away:
                    S['stood'] = False
                elif not S.get('at_work') and not args.dry:  # the arm starts to work: the base must stand, in the right place
                    drive.run(time.monotonic(), np.zeros((1, 3)), DT)
                    end = time.monotonic() + 3
                    while not base_still() and time.monotonic() < end and not S['error']:
                        time.sleep(0.02)
                    if not base_still():
                        why = S['error'] or 'the base does not come to rest'
                        break
                    if not S.get('stood'):  # asked once more with pictures of the base at rest: it may still want to drive
                        S['stood'] = True
                        time.sleep(0.5)
                        continue
                    drive.lock('the arm starts to work')
                    why = stop_problem(handle, face)
                    if why:
                        break
                    S['at_work'] = True
                    print(f'  the arm works from here: handle {np.round(handle, 3).tolist()}, turned {np.degrees(face[1]):.1f} deg', flush=True)
            if full and 'door_done' in ans and bool(ans['door_done']) and not S.get('told') and np.isfinite(ans['box']).all():
                S['told'] = True
                print(f'  the door is open; the box measured at {np.round(ans["box"], 3).tolist()}', flush=True)
            resting = full and not S.get('at_work') and not away
            err = None if resting else limits.check(targets, q_now)
            move, tcp = float(np.max(np.abs(targets[-1] - q_now))), limits.tcp(q_now) - limits.ref
            print(f'[{time.monotonic() - t0:5.1f} s] chunk {chunks}: {float(ans["ms"]):.0f} ms; box / handle seen: wrist '
                  f'{int(ans["cube_state"])} / {int(ans["target_state"])}, tower {int(ans["tower_cube_state"])} / '
                  f'{int(ans["tower_target_state"])}; TCP from the {task.ref} {np.round(tcp, 3).tolist()}, move {move:.3f} rad, '
                  f'closed {want.astype(int).tolist()}, gripper {g:.2f}, force up to {S["force_max"]:.0f} N', flush=True)
            if args.log:
                np.savez(os.path.join(args.log, f'chunk_{chunks:04d}.npz'), targets=targets, closed=want, q_now=q_now,
                         ref=limits.ref, **({'twists': twists, 'handle': ans['handle'], 'front': ans['front']} if full else {}),
                         **{k: ans[k] for k in ('frames', 'labels', 'ms', 'skipped', 'tower_labels', 'tower_depth_mm')})
            chunks += 1
            if args.dry:
                if err:
                    print(f'  would stop here: {err}', flush=True)
                time.sleep(len(targets) * DT)
                rest_t = time.monotonic()
                continue
            if err:
                why = err
                break
            if full:
                turn_at = change_at(want, closed)
                want_after = not closed
                up = tcp[2] > TOP_UP and closed and grabbed
                carried = carried or (up and HOLDING[0] < g < HOLDING[1])
                if up and g > EMPTY:
                    why = f'nothing in the gripper (reading {g:.2f})'
                    break
            elif bool(want[0]) != closed:  # the gripper follows the chunk's first step
                closed = bool(want[0])
                gripper_goal(closed)
                y_close = limits.tcp(q_now)[1] if closed else None
                print('  gripper', 'close' if closed else 'open', flush=True)
            still = still + 1 if move < STILL else 0
            in_a_row, back = STILL_BACK.get(args.task, (np.inf, np.inf))
            if still >= in_a_row and time.monotonic() - t0 > STILL_AFTER and deepest - limits.tcp(q_now)[1] > back:
                why = 'door done'
                break
            why = execute(targets, q_now, stop_when, twists, resting) or stop_when()
            rest_t = time.monotonic()
    except KeyboardInterrupt:
        why = 'Ctrl-C'
    except Exception as e:  # stop the arm on anything
        why = f'{type(e).__name__}: {e}'
    finally:
        S['streaming'] = False
        if base is not None:
            drive.lock('the end of the run')
            for _ in range(3):
                send_twist(np.zeros(3))
                time.sleep(0.02)
        if S['goal'] is not None:  # an arm trajectory still running: stop it
            S['goal'].cancel_goal_async()
            time.sleep(0.3)
        print({'box out': 'done: the box is out of the cabinet, still in the gripper',
               'placed': 'done: the box is on top, the hand is back',
               'door done': 'done: the arm is back from the door'}.get(why, f'STOP: {why}'), flush=True)
        sock.close()
        if args.log:
            json.dump({'task': args.task, 'chunks': chunks, 'frames': S['frame'], 'time': time.monotonic() - t0, 'end': why,
                       'force_max': S['force_max'], 'handle': where['handle'].tolist(), 'box': where['box'].tolist()},
                      open(os.path.join(args.log, 'run.json'), 'w'))
            if S['cmd_log']:  # every /cmd_vel sent while streaming: t (as run.json), twist, odometry pose
                np.save(os.path.join(args.log, 'cmd_vel.npy'), np.array(S['cmd_log'], dtype=float) - [t0, 0, 0, 0, 0, 0, 0])
        S['spin'] = False
        spinner.join(timeout=1.0)
        executor.shutdown()
        node.destroy_node()
        quiet.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
