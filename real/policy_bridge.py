#!/usr/bin/env python3
"""Run the pick-lift policy on the real robot: observations to the policy server (``scripts/serve_policy.py``, on
the workstation, reached through ``ssh -R 5555:127.0.0.1:5555 steve``), its actions to the arm and the gripper.

    python3 policy_bridge.py --dry                  # observe and ask the policy, print, move nothing
    python3 policy_bridge.py --log RUN_DIR          # the real thing: needs the arm at the start pose

Runs on the robot (ROS 2 Humble, rclpy, numpy, cv2; no torch), next to ``wire.py``. 10 Hz policy steps, done in the
same order as in simulation, where time stands still while the policy thinks: observe -> ask -> execute the chunk's
steps (one joint trajectory, a point every 0.1 s) -> observe ... The arm stops briefly between chunks.

Observation per step: the colour image (640 x 480 -> 128 x 96, area average) and the depth aligned to it (nearest),
arm joints, the gripper's reading; the last two steps are sent.
Gripper: closed -> close at ``FORCE`` (the real gripper stops on the cube), open -> open; sent when it changes.

Table floor: every target's TCP (``kinematics.Chain`` on the robot's own /robot_description, base_link ->
gripper_tcp) must stay ``--clearance`` above ``--table-z``; a target below is raised straight up (a few Jacobian
steps: the TCP's x, y and orientation kept). The demos close with the TCP 2.4-3.6 cm above the table; the policy on
the real robot aimed 0.4-1 cm above it and scraped the table (2026-12-15, run 2).
Lifted: once the gripper has been told to close and reads between empty-open and empty-closed (it holds
something), the run ends as soon as the TCP is ``--lift`` above where it closed (checked while moving too: the
trajectory is cancelled there, the arm holds).

Safety (stops at once, the arm where it is, and the trajectory cancelled):
* the arm must start within 0.02 rad of ``ARM_START`` on every joint;
* every target stays within the demos' range of every joint around the start (``MIN_FROM_START`` ..
  ``MAX_FROM_START``, plus 0.1 rad), and within ``MAX_STEP`` of the target before it (0.1 s);
* at most ``--max-time`` seconds; Ctrl-C.
Run it with someone at the E-stop and the teach pendant's speed slider low for the first runs: the scaled trajectory
controller slows everything down with it.
"""
import argparse
import json
import os
import socket
import sys
import time

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectoryPoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wire  # noqa: E402
from kinematics import Chain  # noqa: E402
from rclpy.qos import DurabilityPolicy  # noqa: E402
from std_msgs.msg import String  # noqa: E402

NAMES = ['ur5eshoulder_pan_joint', 'ur5eshoulder_lift_joint', 'ur5eelbow_joint',
         'ur5ewrist_1_joint', 'ur5ewrist_2_joint', 'ur5ewrist_3_joint']
GRIPPER_JOINT = 'robotiq_85_left_knuckle_joint'
ARM_START = [-1.828, -1.463, 1.682, -1.791, -1.565, -0.253]  # Steve_il pick_lift_scene.ARM_START
START_TOL = 0.02
# [rad] per joint, target - ARM_START: the range of the 999 demos of data/pick_lift_v1 plus 0.1
MIN_FROM_START = np.array([-0.52, -0.79, -1.16, -2.27, -0.78, -1.89])
MAX_FROM_START = np.array([0.85, 0.77, 1.28, 0.85, 0.69, 1.47])
MAX_STEP = 0.15  # [rad] per joint and 0.1 s (the demos' expert targets: at most 0.12)
DT = 0.1
SIZE = (128, 96)  # Steve_il wrist_camera.D435I
CLOSED, FORCE = 0.7929, 20.0
CAM = '/gripper_camera/camera'

p = argparse.ArgumentParser()
p.add_argument('--dry', action='store_true')
p.add_argument('--log', default=None, help='save every observation and action here')
p.add_argument('--max-time', type=float, default=40.0)
p.add_argument('--port', type=int, default=5555)
p.add_argument('--table-z', type=float, default=0.717, help='[m] table top in base_link (twin check 2026-12-15)')
p.add_argument('--clearance', type=float, default=0.020, help='[m] lowest TCP height above the table top')
p.add_argument('--lift', type=float, default=0.10, help='[m] stop once the held cube is this far up')
args = p.parse_args()

rclpy.init()
node = rclpy.create_node('pick_lift_policy_bridge')
latest = {}
sensor = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)


def on_joints(m):
    for n, q in zip(m.name, m.position):
        if n in NAMES or n == GRIPPER_JOINT:
            latest[n] = q


def img_to_np(msg):
    if msg.encoding in ('16UC1', 'mono16'):
        a = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)
        return a[:, :msg.width].copy()
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    a = a.reshape(msg.height, msg.width, 3)
    return a.copy() if msg.encoding == 'rgb8' else a[:, :, ::-1].copy()  # -> RGB


node.create_subscription(JointState, '/joint_states', on_joints, 10)
node.create_subscription(Image, f'{CAM}/color/image_raw', lambda m: latest.__setitem__('rgb', m), sensor)
node.create_subscription(Image, f'{CAM}/aligned_depth_to_color/image_raw', lambda m: latest.__setitem__('depth', m),
                         sensor)
desc = []
node.create_subscription(String, '/robot_description', lambda m: desc.append(m.data),
                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                    reliability=ReliabilityPolicy.RELIABLE))
HOLDING = (0.15, 0.65)  # [rad] gripper reading when closed on something (empty: 0.712; the 5 cm cube: 0.32)
arm = ActionClient(node, FollowJointTrajectory, '/scaled_joint_trajectory_controller/follow_joint_trajectory')
grip = ActionClient(node, GripperCommand, '/gripper_controller/gripper_cmd')


def spin(sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=min(0.01, max(0.0, end - time.monotonic())))


def spin_until(fut, timeout):
    end = time.monotonic() + timeout
    while not fut.done() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    return fut.done()


def observe():
    """The newest frames (both newer than the last observation) and joints."""
    for k in ('rgb', 'depth'):
        latest.pop(k, None)
    end = time.monotonic() + 2.0
    while not all(k in latest for k in ('rgb', 'depth', GRIPPER_JOINT, *NAMES)) and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.01)
    if 'rgb' not in latest or 'depth' not in latest:
        raise RuntimeError('no camera images')
    rgb = cv2.resize(img_to_np(latest['rgb']), SIZE, interpolation=cv2.INTER_AREA)
    depth = cv2.resize(img_to_np(latest['depth']), SIZE, interpolation=cv2.INTER_NEAREST)
    return {'rgb': rgb, 'depth_mm': depth, 'arm_q': np.array([latest[n] for n in NAMES]),
            'gripper_reading': float(latest[GRIPPER_JOINT])}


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
        for _ in range(8):
            T = CHAIN.fk(dict(zip(NAMES, q)))
            dz = FLOOR - T[2, 3]
            if dz <= 1e-4:
                break
            J = CHAIN.jacobian(dict(zip(NAMES, q)), NAMES)
            q = q + np.linalg.pinv(J) @ np.array([0, 0, dz + 5e-4, 0, 0, 0])
            n += 1 if _ == 0 else 0
        out.append(q)
    return np.array(out), n


def lifted(z_close):
    """While the gripper holds something: the TCP at least --lift above where it closed (latest joint states)."""
    if z_close is None or not (HOLDING[0] < latest.get(GRIPPER_JOINT, 0.0) < HOLDING[1]):
        return False
    if not all(n in latest for n in NAMES):
        return False
    return tcp_z([latest[n] for n in NAMES]) - z_close >= args.lift


def execute(targets, q_now, at_last_but_one, stop_when=lambda: False):
    """One trajectory through the targets, a point every DT (velocities by central differences, 0 at the end: a
    smooth spline); ``at_last_but_one()`` is called when the second-to-last point is reached."""
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = NAMES
    pts = np.vstack([q_now, targets])
    for k in range(1, len(pts)):
        t = DT * k
        v = (pts[k + 1] - pts[k - 1]) / (2 * DT) if k + 1 < len(pts) else np.zeros(6)
        pt = JointTrajectoryPoint(positions=[float(x) for x in pts[k]], velocities=[float(x) for x in v])
        pt.time_from_start = Duration(sec=int(t), nanosec=int(round((t % 1) * 1e9)))
        goal.trajectory.points.append(pt)
    f = arm.send_goal_async(goal)
    if not spin_until(f, 2) or not f.result().accepted:
        raise RuntimeError('trajectory not accepted')
    start = time.monotonic()
    handle = f.result()
    r = handle.get_result_async()
    called = False
    end = start + DT * len(targets) + 3
    while not r.done() and time.monotonic() < end:
        if stop_when():
            handle.cancel_goal_async()
            spin(0.3)
            return 'stopped'
        if not called and time.monotonic() - start >= DT * (len(targets) - 1):
            called = True
            at_last_but_one()
        rclpy.spin_once(node, timeout_sec=0.005)
    if not r.done():
        handle.cancel_goal_async()
        raise RuntimeError('trajectory did not finish')
    if not called:
        at_last_but_one()
    if r.result().result.error_code != 0:
        raise RuntimeError(f'trajectory error {r.result().result.error_code} {r.result().result.error_string}')


def check(targets, q_now):
    prev = q_now
    for k, q in enumerate(targets):
        d = q - np.array(ARM_START)
        out = (d < MIN_FROM_START) | (d > MAX_FROM_START)
        if out.any():
            j = int(np.argmax(out))
            return f'step {k}: joint {j} target {d[j]:+.2f} rad from the start pose, outside the demos\' range'
        jump = np.max(np.abs(q - prev))
        if jump > MAX_STEP:
            return f'step {k}: target jumps {jump:.3f} rad in 0.1 s'
        prev = q
    return None


def main():
    global CHAIN, FLOOR
    if not args.dry and (not arm.wait_for_server(timeout_sec=5) or not grip.wait_for_server(timeout_sec=5)):
        sys.exit('arm or gripper action server missing')
    end = time.monotonic() + 5
    while not desc and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if not desc:
        sys.exit('no /robot_description: no table floor, not running')
    CHAIN, FLOOR = Chain(desc[0], 'base_link', 'gripper_tcp'), args.table_z + args.clearance
    sock = socket.create_connection(('127.0.0.1', args.port), timeout=10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if args.log:
        os.makedirs(args.log, exist_ok=True)
    hist = [observe()]
    off = np.max(np.abs(hist[0]['arm_q'] - np.array(ARM_START)))
    print(f'arm {off:.3f} rad from the start pose, gripper reading {hist[0]["gripper_reading"]:.3f}', flush=True)
    if off > START_TOL and not args.dry:
        sys.exit('not at the start pose: not running')
    print(f'TCP {tcp_z(hist[0]["arm_q"]) - args.table_z:.3f} m above the table; floor {args.clearance:.3f} m, '
          f'stop {args.lift:.2f} m above the grasp', flush=True)
    closed, t0, step, log, z_close = False, time.monotonic(), 0, [], None
    try:
        while time.monotonic() - t0 < args.max_time:
            obs = [hist[0]] * (2 - len(hist)) + hist[-2:]
            wire.send(sock, **{k: np.stack([o[k] for o in obs]) for k in ('rgb', 'depth_mm', 'arm_q')},
                      gripper_reading=np.array([o['gripper_reading'] for o in obs]))
            ans = wire.recv(sock)
            targets, want = ans['arm'], ans['closed']
            q_now = obs[-1]['arm_q']
            targets, raised = floor(targets)
            err = check(targets, q_now)
            print(f'[{time.monotonic() - t0:5.1f} s] step {step}: {float(ans["ms"]):.0f} ms, move '
                  f'{np.max(np.abs(targets[-1] - q_now)):.3f} rad, TCP {tcp_z(q_now) - args.table_z:.3f} m up, '
                  f'lowest target {min(tcp_z(t) for t in targets) - args.table_z:.3f} m'
                  f'{f" ({raised} raised to the floor)" if raised else ""}, closed {want.astype(int).tolist()}',
                  flush=True)
            if args.log:
                np.savez(os.path.join(args.log, f'step_{step:04d}.npz'), **obs[-1], targets=targets, closed=want)
            if err:
                print('STOP:', err, flush=True)
                break
            if args.dry:
                spin(len(targets) * DT)
                hist.append(observe())
                step += len(targets)
                continue
            if bool(want[0]) != closed:  # the gripper follows the chunk's first step
                closed = bool(want[0])
                gripper_goal(closed)
                z_close = tcp_z(q_now) if closed else None
                print('  gripper', 'close' if closed else 'open', flush=True)
            # observations at the chunk's last two steps, as in simulation
            if execute(targets, q_now, lambda: hist.append(observe()), lambda: lifted(z_close)) == 'stopped':
                print(f'lifted: the cube {args.lift:.2f} m up, gripper reading {latest[GRIPPER_JOINT]:.3f}; done',
                      flush=True)
                break
            hist.append(observe())
            if lifted(z_close):
                print(f'lifted: the cube {args.lift:.2f} m up, gripper reading {latest[GRIPPER_JOINT]:.3f}; done',
                      flush=True)
                break
            step += len(targets)
        else:
            print(f'time limit {args.max_time:.0f} s', flush=True)
    except KeyboardInterrupt:
        print('stopped (Ctrl-C)', flush=True)
    finally:
        sock.close()
        if args.log:
            json.dump({'steps': step, 'time': time.monotonic() - t0}, open(os.path.join(args.log, 'run.json'), 'w'))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
