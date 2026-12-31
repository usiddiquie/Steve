"""What robot.launch.py does not take from the real bringup: base, scanners, wrist camera, force, the gripper's URCap socket, and
the policy server (the scripted demonstration). Real messages over real DDS; the world is the simulation's cabinet.

Environment: TASK, SEED, STAGE (cabinet_full: drive | door), FAULT ("name@seconds after the first chunk"): camera, pause (the wrist camera silent for 2 s, every 10 s), scanner, odom, force, push (60 N), joints (the arm's controllers die),
deaf (the base ignores /cmd_vel), empty (nothing in the gripper), blind (the camera's handle 20 cm off), server (it stops answering).
"""
import os
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from unittest import mock

sys.modules.setdefault('torch', mock.MagicMock())  # imported by the planners' modules, not used here
for m in ('torch.nn', 'torch.nn.functional'):
    sys.modules.setdefault(m, mock.MagicMock())
sys.path[:0] = ['/il/source', '/il/real', '/il/tests']

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import Twist, WrenchStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image, JointState, LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402

import cabinet_bridge as cb  # noqa: E402
import cabinet_drive as cd  # noqa: E402
import test_cabinet_bridge_run as stand_in  # noqa: E402
from kinematics import Chain  # noqa: E402
from steve_il.collect import tasks  # noqa: E402
from steve_il.envs import cabinet as cab  # noqa: E402
from steve_il.envs import cabinet_scene as cs  # noqa: E402
from steve_il.planning import cabinet_expert as ce  # noqa: E402
from steve_il.robots.gripper import GRIP_OPEN  # noqa: E402
from test_cabinet_drive import odom, seen  # noqa: E402

TASK, SEED, STAGE = os.environ.get('TASK', 'cabinet_full'), int(os.environ.get('SEED', 3)), os.environ.get('STAGE', 'drive')
FAULT, _, AT = os.environ.get('FAULT', '').partition('@')
LAG, DELAY, DEADMAN = 0.15, 0.08, 0.5  # [s] the base's answer to a twist; without a new one it stops
OBJECT = 161  # the URCap position where the fingers meet the box (0.5 rad)


def scenario():
    rng = np.random.default_rng(SEED)
    if TASK == 'cabinet_full':
        return cs.sample_cabinet_full(rng, stage=STAGE)
    return tasks.get(TASK).eval_sample(rng)


class Base:
    """The robot as test_cabinet_bridge_run's ``Expert`` wants it."""

    def __init__(self):
        self.sc = scenario()
        self.world, self.v = np.array(self.sc.base_start, float), np.zeros(3)
        self.track = deque([(0.0, self.world)], maxlen=300)
        self.q, self.queue, self.t, self.first = np.array(self.sc.arm_start), [], time.monotonic(), None

    def update(self):
        pass

    def fault(self, name):
        return FAULT == name and self.first is not None and time.monotonic() - self.first > float(AT or 0)

    def step(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        want = np.zeros(3)
        while len(self.queue) > 1 and self.queue[1][0] < now - DELAY:
            self.queue.pop(0)
        if self.queue and now - DELAY - DEADMAN < self.queue[0][0] < now - DELAY and FAULT != 'deaf':
            want = self.queue[0][1]
        self.v += (want - self.v) * min(1.0, dt / LAG)
        self.v[np.abs(self.v) < 1e-3] = 0.0
        c, s = np.cos(self.world[2]), np.sin(self.world[2])
        self.world = self.world + dt * np.array([c * self.v[0] - s * self.v[1], s * self.v[0] + c * self.v[1], self.v[2]])
        self.track.append((now, self.world))


class Expert(stand_in.Expert):
    def __init__(self, robot):
        super().__init__(robot, None)
        if TASK == 'cabinet_full':
            return
        sc, task, self.working = robot.sc, tasks.get(TASK), True  # the base stands
        qs, ph, _ = ce.plan(*task.expert_reset_args(sc, sc.cube_prim(), sc.base_start, sc.arm_start, 2.0)[:3])
        g = task.schedule(sc.cube_prim())
        self.plan = np.array(qs), np.array([g.command(p, 1 / 30) > GRIP_OPEN + 0.5 for p in ph])

    def act(self):
        r = self.robot
        if r.first is None:
            r.first = time.monotonic()
        while r.fault('server'):
            time.sleep(1)
        time.sleep(0.07)  # as the real server
        return super().act()

    def look(self, m):
        super().look(m)
        self.taken = float(np.frombuffer(m['tower_jpeg'].tobytes(), np.float64)[0])

    def measure(self):
        """From where the robot was when the newest picture was taken."""
        world = [w for t, w in list(self.robot.track) if t <= self.taken][-1]
        (handle, front), yaw = seen(world), world[2]
        handle = handle + (0 if TASK == 'cabinet_full' else self.robot.sc.door) * np.array([np.cos(yaw), -np.sin(yaw), 0])
        return handle + ([0, 0.2, 0] if self.robot.fault('blind') else 0), front


def urcap(base, chain):
    """The Robotiq URCap's socket (127.0.0.1:63352)."""
    r = {'ACT': 1, 'STA': 3, 'POS': 3, 'PRE': 3, 'OBJ': 3, 'FLT': 0, 'GTO': 0, 'SPE': 0, 'FOR': 0}
    sid = [None]

    def motion():
        while True:
            time.sleep(0.01)
            if not r['GTO'] or r['OBJ'] != 0:
                continue
            goal, at = r['PRE'], r['POS']
            at_box = chain and chain[0].fk(dict(zip(cb.NAMES, base.q)))[2, 3] < 0.70 and FAULT != 'empty'
            if goal > at and at_box and at + 4 >= OBJECT:
                r['POS'], r['OBJ'] = OBJECT, 2
            elif abs(goal - at) <= 4:
                r['POS'], r['OBJ'] = goal, 3
            else:
                r['POS'] = at + (4 if goal > at else -4)

    def serve(c):
        buf = b''
        while data := c.recv(256):
            buf += data
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                w = line.decode().split()
                if w[0] == 'GET':
                    c.sendall((f'{w[1]} {r.get(w[1], 0)}\n' if sid[0] == 4 else f'{w[1]} ?').encode())
                    continue
                for k, v in zip(w[1::2], w[2::2]):
                    if k == 'SID':
                        sid[0] = int(v)
                    elif k == 'POS':
                        r['PRE'], r['OBJ'] = int(v), 0
                    else:
                        r[k] = int(v)
                c.sendall(b'ack')

    threading.Thread(target=motion, daemon=True).start()
    srv = socket.create_server(('127.0.0.1', 63352))
    while True:
        threading.Thread(target=serve, args=(srv.accept()[0],), daemon=True).start()


def policy_server(base):
    srv = socket.create_server(('127.0.0.1', 5555))
    expert = Expert(base)
    print('[fake robot] ready', flush=True)
    while True:
        expert.conn = srv.accept()[0]
        expert.serve()


def main():
    base, chain = Base(), []
    rclpy.init()
    node = rclpy.create_node('fake_robot')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    lidars = {}

    def on_urdf(m):
        chain.append(Chain(m.data, 'base_link', 'gripper_tcp'))
        lidars.update({n: Chain(m.data, 'base_link', f'{n}_link').fk({}) for n in cb.SCANNERS})

    def on_joints(m):
        at = dict(zip(m.name, m.position))
        if cb.NAMES[0] in at:
            base.q = np.array([at[n] for n in cb.NAMES])

    node.create_subscription(String, '/robot_description', on_urdf, latched)
    node.create_subscription(JointState, '/joint_states', on_joints, 10)
    if FAULT != 'no_base':
        node.create_subscription(Twist, '/cmd_vel', lambda m: base.queue.append(
            (time.monotonic(), np.array([m.linear.x, m.linear.y, m.angular.z]))), 10)
    pubs = {'odom': node.create_publisher(Odometry, '/odom', 10),
            'force': node.create_publisher(WrenchStamped, '/force_torque_sensor_broadcaster/wrench', qos_profile_sensor_data),
            'rgb': node.create_publisher(Image, f'{cb.CAM}/color/image_raw', 10),
            'depth': node.create_publisher(Image, f'{cb.CAM}/aligned_depth_to_color/image_raw', 10),
            **{n: node.create_publisher(LaserScan, f'/{n}/scan', 10) for n in cb.SCANNERS}}

    def odometry():
        base.step()
        if base.fault('odom'):
            return
        o, m = odom(base.world), Odometry()
        m.header.stamp, m.header.frame_id, m.child_frame_id = node.get_clock().now().to_msg(), 'odom', 'base_link'
        m.pose.pose.position.x, m.pose.pose.position.y = float(o[0]), float(o[1])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = float(np.sin(o[2] / 2)), float(np.cos(o[2] / 2))
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z = (float(v) for v in base.v)
        pubs['odom'].publish(m)

    def force():
        m = WrenchStamped()
        m.wrench.force.z = 5.0 + (60.0 if base.fault('push') else 0.0) + float(np.random.normal(0, 0.3))
        if not base.fault('force'):
            pubs['force'].publish(m)

    def image(encoding, channels, size):
        m = Image(height=480, width=640, encoding=encoding, step=640 * size)
        m.data = np.zeros(480 * 640 * size, np.uint8).tobytes()
        m.header.frame_id = 'gripper_camera_color_optical_frame'
        return m

    pictures = {'rgb': image('rgb8', 3, 3), 'depth': image('16UC1', 1, 2)}

    def camera():
        if not base.fault('camera') and not (base.fault('pause') and (time.monotonic() - base.first - float(AT)) % 10 < 2):
            for k, m in pictures.items():
                m.header.stamp = node.get_clock().now().to_msg()
                pubs[k].publish(m)

    def scan(name):
        """The cabinet's front, y = 0, |x| < 0.6, from the scanner's place (its blocks and legs left out)."""
        if name not in lidars or name == cb.SCANNERS[0] and base.fault('scanner'):
            return
        T, m = lidars[name], LaserScan(angle_min=-2.35, angle_increment=4.7 / 540, range_min=0.05, range_max=30.0, scan_time=0.079)
        a = m.angle_min + m.angle_increment * np.arange(541)
        rays = np.stack([np.cos(a), np.sin(a), 0 * a], -1) @ T[:3, :3].T
        c, s = np.cos(base.world[2]), np.sin(base.world[2])
        R = np.array([[c, -s], [s, c]])
        p, d = R @ T[:2, 3] + base.world[:2], rays[:, :2] @ R.T
        with np.errstate(divide='ignore', invalid='ignore'):
            r = -p[1] / d[:, 1]
            r[~((r > 0) & (np.abs(p[0] + r * d[:, 0]) < cab.WIDTH / 2))] = np.inf
        m.header.stamp, m.header.frame_id = node.get_clock().now().to_msg(), f'{name}_link'
        m.ranges = r.astype(np.float32).tolist()
        pubs[name].publish(m)

    node.create_timer(0.02, odometry)
    node.create_timer(0.002, force)
    node.create_timer(1 / 30, camera)
    for n in cb.SCANNERS:
        node.create_timer(1 / 12.7, lambda n=n: scan(n))
    threading.Thread(target=urcap, args=(base, chain), daemon=True).start()
    threading.Thread(target=policy_server, args=(base,), daemon=True).start()

    before = [base.q]

    def report():
        moved, before[0] = float(np.abs(base.q - before[0]).max()), base.q
        gap = cs.gap(base.world)
        print(f'[fake robot] {gap:.3f} m from the cabinet, x {base.world[0] - base.sc.stop[0]:+.3f} m and '
              f'{np.degrees(base.world[2]):+.1f} deg off the stop, speed {np.hypot(*base.v[:2]):.3f} m/s, arm moved {moved:.3f} rad', flush=True)

    node.create_timer(1.0, report)

    def kill():
        if base.fault('joints') and not killed:
            killed.append(subprocess.run(['pkill', '-KILL', 'ros2_control']))

    killed = []
    node.create_timer(0.1, kill)
    ex = MultiThreadedExecutor(4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    if sys.argv[1:] == ['--arm-start']:
        print(*scenario().arm_start)
    else:
        main()
