"""The robot's ROS side for a rehearsal (run.sh): our bringup's robot description and gripper node, the UR driver's controllers on
simulated hardware (mock_components), and fake_robot.py for everything else. env SLIDER: the pendant's speed slider (0..1)."""
import os
import subprocess

import yaml
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile
from ament_index_python.packages import get_package_share_directory as share

JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')


def setup(context):
    ur, driver, ours = share('ur_description'), share('ur_robot_driver'), share('real_steve_bringup')
    with open('/tmp/initial.yaml', 'w') as f:
        start = subprocess.run(['python3', '/il/tests/rehearsal/fake_robot.py', '--arm-start'], capture_output=True, text=True, check=True)
        yaml.safe_dump(dict(zip(JOINTS, map(float, start.stdout.split()))), f)
    cfg = f'{ur}/config/ur5e'
    urdf = subprocess.run(
        ['xacro', f'{ur}/urdf/ur.urdf.xacro', 'name:=ur5e', 'ur_type:=ur5e', 'tf_prefix:=ur5e', 'use_fake_hardware:=true',
         'fake_sensor_commands:=true', 'initial_positions_file:=/tmp/initial.yaml',
         f'kinematics_params:={share("real_steve_description")}/config/ur5e_calibration.yaml',
         f'joint_limit_params:={cfg}/joint_limits.yaml', f'physical_params:={cfg}/physical_parameters.yaml',
         f'visual_params:={cfg}/visual_parameters.yaml'], capture_output=True, text=True, check=True).stdout
    one = '<param name="initial_speed_scaling_factor">1</param>'
    assert one in urdf
    urdf = urdf.replace(one, one.replace('>1<', f'>{os.environ.get("SLIDER", "1")}<'))
    context.launch_configurations.update(tf_prefix='ur5e', update_rate='500')
    controllers = ['joint_state_broadcaster', 'speed_scaling_state_broadcaster', 'scaled_joint_trajectory_controller']
    include = lambda name, **kw: IncludeLaunchDescription(  # noqa: E731
        PythonLaunchDescriptionSource(f'{ours}/launch/{name}.launch.py'), launch_arguments=kw.items())
    return [
        include('description'), include('gripper', robot_ip='127.0.0.1'),
        Node(package='controller_manager', executable='ros2_control_node', output='screen',
             parameters=[{'robot_description': urdf}, f'{driver}/config/ur5e_update_rate.yaml',
                         ParameterFile(f'{driver}/config/ur_controllers.yaml', allow_substs=True)]),
        Node(package='controller_manager', executable='spawner', output='screen',
             arguments=['--controller-manager', '/controller_manager', '--controller-manager-timeout', '30', *controllers]),
        ExecuteProcess(cmd=['python3', '-u', '/il/tests/rehearsal/fake_robot.py'], output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=setup)])
