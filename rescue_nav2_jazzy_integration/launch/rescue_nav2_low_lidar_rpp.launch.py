#!/usr/bin/env python3
"""Start SLAM explicitly; launch Nav2 only after the read-only gate succeeds."""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess, RegisterEventHandler, EmitEvent, LogInfo
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parents[1]


def generate_launch_description():
    nav = ROOT / 'config' / 'rescue_nav2_params_rpp.yaml'
    slam = ROOT / 'config' / 'rescue_slam_params.yaml'
    gate_path = ROOT / 'launch' / 'rescue_slam_startup_gate.py'
    for f in (nav, slam, gate_path, ROOT / 'scripts' / 'rescue_odom_tf.py'):
        if not f.is_file():
            raise RuntimeError(f'Eksik dosya: {f}')
    nav_launch = ROOT / 'launch' / 'rescue_navigation_launch.py'
    nav_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(nav_launch)),
        launch_arguments={'params_file': str(nav), 'use_sim_time': 'true',
                          'autostart': 'true', 'use_composition': 'False',
                          'log_level': 'info'}.items())
    # No upstream lifecycle auto-events: this gate is the sole transition owner.
    slam_node = Node(package='slam_toolbox', executable='async_slam_toolbox_node',
                     name='slam_toolbox', namespace='', output='screen',
                     parameters=[str(slam), {'use_sim_time': True}])
    gate = ExecuteProcess(cmd=['/usr/bin/python3', '-u', str(gate_path)], output='screen')

    def after_gate(event, context):
        if context.is_shutdown:
            return []
        if event.returncode != 0:
            return [LogInfo(msg=f'SLAM_STARTUP_GATE_FAILED rc={event.returncode}; Nav2 not started'),
                    EmitEvent(event=Shutdown(reason='SLAM startup gate failed'))]
        return [LogInfo(msg='SLAM_STARTUP_GATE_PASSED: starting Nav2'), nav_include]

    def critical_exit(event, context):
        if context.is_shutdown:
            return []
        return [EmitEvent(event=Shutdown(reason='SLAM or odometry TF process exited'))]

    odom = ExecuteProcess(cmd=['python3', str(ROOT / 'scripts' / 'rescue_odom_tf.py')], output='screen')
    lidar_tf = Node(package='tf2_ros', executable='static_transform_publisher',
                    name='rescue_lidar_static_tf', arguments=['--x', '0', '--y', '0', '--z', '0.12',
                    '--roll', '0', '--pitch', '0', '--yaw', '0', '--frame-id', 'rescue_ugv/chassis',
                    '--child-frame-id', 'rescue_ugv/chassis/lidar'], output='screen')
    return LaunchDescription([
        RegisterEventHandler(OnProcessExit(target_action=gate, on_exit=after_gate)),
        RegisterEventHandler(OnProcessExit(target_action=slam_node, on_exit=critical_exit)),
        RegisterEventHandler(OnProcessExit(target_action=odom, on_exit=critical_exit)),
        RegisterEventHandler(OnProcessExit(target_action=lidar_tf, on_exit=critical_exit)),
        odom, lidar_tf, slam_node, gate,
    ])
