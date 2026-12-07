#!/usr/bin/env python3
from pathlib import Path
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

ROOT = Path(__file__).resolve().parents[1]


def generate_launch_description():
    nav = ROOT / 'config' / 'rescue_nav2_params_rpp.yaml'
    slam = ROOT / 'config' / 'rescue_slam_params.yaml'
    for f in (nav, slam):
        if not f.exists():
            raise RuntimeError(f'Eksik ayar dosyasi: {f}. Once rescue_nav2_prepare.py calistir.')
    slam_launch = Path(get_package_share_directory('slam_toolbox')) / 'launch' / 'online_async_launch.py'
    nav_launch = ROOT / 'launch' / 'rescue_navigation_launch.py'
    return LaunchDescription([
        ExecuteProcess(cmd=['python3', str(ROOT / 'scripts' / 'rescue_odom_tf.py')], output='screen'),
        Node(package='tf2_ros', executable='static_transform_publisher', name='rescue_lidar_static_tf', arguments=['--x', '0', '--y', '0', '--z', '0.12', '--roll', '0', '--pitch', '0', '--yaw', '0', '--frame-id', 'rescue_ugv/chassis', '--child-frame-id', 'rescue_ugv/chassis/lidar'], output='screen'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(slam_launch)), launch_arguments={'slam_params_file': str(slam), 'use_sim_time': 'true'}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(nav_launch)), launch_arguments={'params_file': str(nav), 'use_sim_time': 'true', 'autostart': 'true', 'use_composition': 'False', 'log_level': 'warn'}.items()),
    ])
