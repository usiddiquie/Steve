#!/usr/bin/env python3
"""Run an open_door or shelf_pick policy on the real robot: the base stands still at the cabinet, its left side to it, and
only the arm and the gripper move. This program has no publisher for the base. The policy server
(``scripts/serve_policy.py``, on the workstation, reached through ``ssh -R 5555:127.0.0.1:5555 steve``) masks both cameras'
images and runs the policy.

    python3 cabinet_bridge.py open_door --where           # only measure where the handle and the box are; nothing moves
    python3 cabinet_bridge.py open_door --dry             # stream frames, ask the policy, print; nothing moves
    python3 cabinet_bridge.py open_door --log RUN_DIR     # the real thing, the arm in ARM_REST, the gripper open

Runs on the robot (ROS 2 Humble, rclpy, numpy, cv2; no torch), next to ``wire.py``, ``kinematics.py``, ``smooth_chunk.py``,
``zed_sender.py`` and ``zed_exposure.py``. Every 0.1 s the newest wrist image and depth, the tower's stereo image and the
arm's joints go to the server; the main loop asks for a chunk (0.8 s of joint targets), checks it and runs it as one smooth
trajectory. The gripper follows each chunk's first step.

Safety; every stop cancels the arm's trajectory, the gripper stays as it is:
* before anything moves the server measures the handle (open_door) or the box (shelf_pick) in the tower camera's image: it
  must be where the demonstrations had it (``Task.ref_lo`` / ``ref_hi``), else the robot stands wrong and nothing runs;
* the arm must start within ``START_TOL`` of ``ARM_REST`` with the gripper open;
* every target within the demonstrations' joint range, the TCP within their range around the handle or the box, at most
  ``MAX_STEP`` from the target before; the smoothed path too;
* the force at the wrist: more than ``--max-force`` away from its value at the start and the run stops (the door needs ~5 N);
* the base must not move (odometry, if there is any); camera images and joint states must keep coming; a server error or no
  answer within ``--server-timeout``; ``--max-time``; Ctrl-C.
Done: open_door once the policy has stopped moving with the TCP out of the door's way; shelf_pick once the held box is
``OUT`` m out of where it was gripped (it stays in the gripper).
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
from kinematics import Chain  # noqa: E402

NAMES = ['ur5eshoulder_pan_joint', 'ur5eshoulder_lift_joint', 'ur5eelbow_joint',
         'ur5ewrist_1_joint', 'ur5ewrist_2_joint', 'ur5ewrist_3_joint']
GRIPPER_JOINT = 'robotiq_85_left_knuckle_joint'
ARM_REST = np.array([-3.1402, -1.5698, -1.5703, -4.7300, -1.5667, -3.0655])  # Steve_il cabinet_scene.ARM_REST
START_TOL = 0.04  # [rad] (the demonstrations: 0.03)
JOINT_MARGIN = 0.08  # [rad] beyond the demonstrations' range
TCP_MARGIN = np.array([0.03, 0.015, 0.03])  # [m] base_link; y is into the cabinet
# where the robot may stand: inside the demonstrations (3 degrees; ``ref_lo`` / ``ref_hi``). open_door_v2 in 450 simulated runs:
# the closed handle at base_link x < 0.37 m 11 of 24 (stops 1 .. 5 cm short), further on 424 of 426, at any angle up to 3 degrees
YAW_MAX = np.radians(2.5)
REF_MARGIN = np.array([-0.02, 0.0, 0.03])  # [m] beyond the demonstrations' range

# From every second demonstration of data/<task>_v2 (2026-12-28; the 0.5 / 99.5 percentiles of each one's extremes): joints
# [rad]; ``tcp``: gripper_tcp minus the reference point (handle of the closed door, box) [m]; ``ref``: where that point was
# in base_link [m] (open_door's x from 0.400, not the demonstrations' 0.328: see above)
Task = namedtuple('Task', 'ref joint_lo joint_hi tcp_lo tcp_hi ref_lo ref_hi')
TASKS = {
    'open_door': Task('handle', [-3.687, -2.587, -2.289, -4.759, -2.102, -3.454], [-2.199, -1.456, -1.323, -1.789, -0.624, -2.710],
                      [-0.459, -0.558, -0.024], [0.071, 0.014, 0.329], [0.400, 0.715, 0.780], [0.566, 0.857, 0.780]),
    'shelf_pick': Task('box', [-3.241, -3.170, -2.247, -4.759, -1.807, -3.249], [-2.498, -1.478, -0.392, -1.586, -0.783, -2.720],
                       [-0.042, -0.748, -0.013], [0.247, 0.008, 0.465], [0.059, 0.884, 0.642], [0.351, 1.056, 0.642]),
}
MAX_STEP = 0.15  # [rad] per joint and 0.1 s (the demonstrations: at most 0.10)
DT, SMOOTH_DT = 0.1, 0.05
IMAGE, SIZE, JPEG_QUALITY = (640, 480), (128, 96), 90
CLOSED, FORCE = 0.7929, 20.0
HOLDING = (0.15, 0.65)  # [rad] gripper reading when closed on something (empty: 0.712)
OPEN_MAX = 0.1
STALE = 0.5  # [s]
BASE_MOVED = 0.02  # [m]
OUT = 0.24  # [m] shelf_pick: the TCP this far back from where it closed (the demonstrations: 0.28)
STILL, STILL_CHUNKS = 0.015, 3  # open_door: chunks that move no joint further than this [rad], in a row ...
STILL_AFTER, STILL_BACK = 6.0, 0.05  # ... after this time [s] and the TCP this far [m] back from its deepest point
WHERE_FRAMES = 5
CAM = '/gripper_camera/camera'


class Limits:
    """The checks on where the arm may go; ``ref``: the handle or the box in base_link."""

    def __init__(self, task, chain, ref):
        self.chain, self.ref = chain, np.asarray(ref, float)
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
        return None

    def check(self, targets, q_now):
        steps = np.abs(np.diff(np.vstack([q_now, targets]), axis=0)).max(axis=1)
        if steps.max() > MAX_STEP:
            return f'step {int(steps.argmax())}: target jumps {steps.max():.3f} rad in 0.1 s'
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
    if why and task.ref == 'handle' and found[0] < lo[0] - 0.15:  # an open door's handle is up to 0.49 m further back
        why.insert(0, 'close the door and measure again, or')
    return '; '.join(why).replace('or;', 'or') or None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('task', choices=list(TASKS))
    p.add_argument('--where', action='store_true', help='measure the handle and the box, then end; nothing moves')
    p.add_argument('--dry', action='store_true', help='stream and ask, move nothing')
    p.add_argument('--log', default=None, help='save every frame and every chunk here')
    p.add_argument('--max-time', type=float, default=60.0)
    p.add_argument('--max-force', type=float, default=35.0, help='[N] change of the force at the wrist')
    p.add_argument('--no-force', action='store_true', help='run without force readings')
    p.add_argument('--v-max', type=float, default=smooth_chunk.V_MAX, help='[rad/s] per joint')
    p.add_argument('--a-max', type=float, default=smooth_chunk.A_MAX, help='[rad/s^2] per joint')
    p.add_argument('--zed-exposure', type=int, nargs=2, default=None, metavar=('EXPOSURE', 'GAIN'),
                   help='fix the tower camera\'s (raw; default: automatic, on which box and handle were found 2026-12-27)')
    p.add_argument('--server-timeout', type=float, default=5.0)
    p.add_argument('--port', type=int, default=5555)
    args = p.parse_args()
    run(args)


def run(args):  # noqa: C901
    import rclpy
    from builtin_interfaces.msg import Duration
    from control_msgs.action import FollowJointTrajectory, GripperCommand
    from geometry_msgs.msg import WrenchStamped
    from nav_msgs.msg import Odometry
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectoryPoint

    task = TASKS[args.task]
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = rclpy.create_node('cabinet_policy_bridge')
    lock, send_lock = threading.Lock(), threading.Lock()
    latest, desc = {}, []
    S = {'streaming': False, 'frame': 0, 'error': None, 'last_rgb': None, 'goal': None, 'spin': True, 'force0': None,
         'odom0': None, 'force_max': 0.0}
    forces = deque(maxlen=5)
    sensor = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

    def fail(msg):
        with lock:
            S['error'] = S['error'] or msg

    def on_joints(m):
        with lock:
            latest.update({n: q for n, q in zip(m.name, m.position) if n in NAMES or n == GRIPPER_JOINT})
            latest['joints_t'] = time.monotonic()

    def on_odom(m):
        xy = np.array([m.pose.pose.position.x, m.pose.pose.position.y])
        if S['odom0'] is None:
            S['odom0'] = xy
        elif S['streaming'] and np.linalg.norm(xy - S['odom0']) > BASE_MOVED:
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

    node.create_subscription(JointState, '/joint_states', on_joints, 10)
    node.create_subscription(Odometry, '/odom', on_odom, 10)
    node.create_subscription(WrenchStamped, '/force_torque_sensor_broadcaster/wrench', on_wrench, sensor)
    node.create_subscription(Image, f'{CAM}/color/image_raw', keep('rgb'), sensor)
    node.create_subscription(Image, f'{CAM}/aligned_depth_to_color/image_raw', keep('depth'), sensor)
    node.create_subscription(String, '/robot_description', lambda m: desc.append(m.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                        reliability=ReliabilityPolicy.RELIABLE))
    arm = ActionClient(node, FollowJointTrajectory, '/scaled_joint_trajectory_controller/follow_joint_trajectory')
    grip = ActionClient(node, GripperCommand, '/gripper_controller/gripper_cmd')
    tower, sock = None, None

    def frame_tick():
        if not S['streaming'] or S['error']:
            return
        with lock:
            rgb, depth, jt = latest.get('rgb'), latest.get('depth'), latest.get('joints_t', 0.0)
            q, g = [latest.get(n) for n in NAMES], latest.get(GRIPPER_JOINT)
        now = time.monotonic()
        if rgb is None or depth is None or now - rgb[1] > STALE or now - depth[1] > STALE:
            return fail('wrist camera images stopped')
        if now - jt > STALE:
            return fail('joint states stopped')
        if not args.dry and not args.no_force and now - latest.get('force_t', 0.0) > STALE:
            return fail('force readings stopped')
        jpeg2 = tower.get()
        if jpeg2 is None:
            return fail('the tower camera\'s images stopped')
        if rgb[0] is S['last_rgb']:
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
        S['frame'] = i + 1
        if args.log:
            jpeg.tofile(os.path.join(args.log, f'frame_{i:05d}.jpg'))
            jpeg2.tofile(os.path.join(args.log, f'tower_{i:05d}.jpg'))
            np.savez(os.path.join(args.log, f'frame_{i:05d}.npz'), depth_mm=d, arm_q=q, gripper_reading=g, t=now,
                     force=np.array(forces[-1]) if forces else np.full(3, np.nan))

    node.create_timer(DT, frame_tick)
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
        if off > START_TOL or g0 > OPEN_MAX:
            sys.exit('not in the start pose with the gripper open: not running')
        if not arm.wait_for_server(timeout_sec=5) or not grip.wait_for_server(timeout_sec=5):
            sys.exit('arm or gripper action server missing')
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
    why = placement_problem(task, where[task.ref], front)
    print(f'{args.task}: the robot stands ' + ('as in the demonstrations' if why is None else f'WRONG: {why}'), flush=True)
    if args.where or (why and moving):
        sys.exit(0 if args.where else 'not running')
    limits = Limits(task, chain, where[task.ref])
    why = limits.problem([q0])
    if why and moving:
        sys.exit(f'start pose: {why}: not running')
    if args.log:
        os.makedirs(args.log, exist_ok=True)
    if str(ask(kind='reset', reference=reference(task, where[task.ref], front))['kind']) != 'ready':
        sys.exit('server not ready')

    def execute(targets, q_now, stop_when):
        """One smooth arm trajectory through the targets; why it was stopped, or None."""
        sc = smooth_chunk.SmoothChunk(q_now, targets, DT, args.v_max, args.a_max)
        t = np.append(np.arange(1, int(round(sc.duration / SMOOTH_DT))) * SMOOTH_DT, sc.duration)
        path = sc.at(t)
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
        return None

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
            ans = ask(kind='act')
            if str(ans['kind']) != 'chunk':
                why = f'server: {ans.get("message", ans["kind"])}'
                break
            q_now, g = joints()
            targets, want = np.array(ans['arm']), ans['closed']
            err = limits.check(targets, q_now)
            move, tcp = float(np.max(np.abs(targets[-1] - q_now))), limits.tcp(q_now) - limits.ref
            print(f'[{time.monotonic() - t0:5.1f} s] chunk {chunks}: {float(ans["ms"]):.0f} ms; box / handle seen: wrist '
                  f'{int(ans["cube_state"])} / {int(ans["target_state"])}, tower {int(ans["tower_cube_state"])} / '
                  f'{int(ans["tower_target_state"])}; TCP from the {task.ref} {np.round(tcp, 3).tolist()}, move {move:.3f} rad, '
                  f'closed {want.astype(int).tolist()}, gripper {g:.2f}, force up to {S["force_max"]:.0f} N', flush=True)
            if args.log:
                np.savez(os.path.join(args.log, f'chunk_{chunks:04d}.npz'), targets=targets, closed=want, q_now=q_now,
                         ref=limits.ref, **{k: ans[k] for k in ('frames', 'labels', 'ms', 'skipped', 'tower_labels', 'tower_depth_mm')})
            chunks += 1
            if args.dry:
                if err:
                    print(f'  would stop here: {err}', flush=True)
                time.sleep(len(targets) * DT)
                continue
            if err:
                why = err
                break
            if bool(want[0]) != closed:  # the gripper follows the chunk's first step
                closed = bool(want[0])
                gripper_goal(closed)
                y_close = limits.tcp(q_now)[1] if closed else None
                print('  gripper', 'close' if closed else 'open', flush=True)
            still = still + 1 if move < STILL else 0
            if (args.task == 'open_door' and still >= STILL_CHUNKS and time.monotonic() - t0 > STILL_AFTER
                    and deepest - limits.tcp(q_now)[1] > STILL_BACK):
                why = 'door done'
                break
            why = execute(targets, q_now, stop_when) or stop_when()
    except KeyboardInterrupt:
        why = 'Ctrl-C'
    except Exception as e:  # stop the arm on anything
        why = f'{type(e).__name__}: {e}'
    finally:
        S['streaming'] = False
        if S['goal'] is not None:  # an arm trajectory still running: stop it
            S['goal'].cancel_goal_async()
            time.sleep(0.3)
        print({'box out': 'done: the box is out of the cabinet, still in the gripper',
               'door done': 'done: the arm is back from the door'}.get(why, f'STOP: {why}'), flush=True)
        sock.close()
        if args.log:
            json.dump({'task': args.task, 'chunks': chunks, 'frames': S['frame'], 'time': time.monotonic() - t0, 'end': why,
                       'force_max': S['force_max'], 'handle': where['handle'].tolist(), 'box': where['box'].tolist()},
                      open(os.path.join(args.log, 'run.json'), 'w'))
        S['spin'] = False
        spinner.join(timeout=1.0)
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
