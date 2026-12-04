#!/usr/bin/env python3
from pathlib import Path
import sys
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
except ImportError as exc:
    raise SystemExit('Once source /opt/ros/jazzy/setup.bash calistir') from exc

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'config'
ODOM = 'rescue_ugv/odom'
BASE = 'rescue_ugv/chassis'
SCAN = '/rescue_ugv/scan'
ODOM_TOPIC = '/model/rescue_ugv/odometry'
FOOTPRINT = '[[0.52, 0.63], [0.52, -0.63], [-0.52, -0.63], [-0.52, 0.63]]'


def load_yaml(path):
    if not path.is_file():
        raise SystemExit(f'Kurulu ROS dosyasi bulunamadi: {path}')
    with path.open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml(path, data):
    with path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)


def main():
    base = Path(get_package_share_directory('nav2_bringup')) / 'params' / 'nav2_params.yaml'
    slamdir = Path(get_package_share_directory('slam_toolbox')) / 'config'
    slamfile = slamdir / 'mapper_params_online_async.yaml'
    if not slamfile.exists():
        slamfile = slamdir / 'mapper_params_online_sync.yaml'
    nav = load_yaml(base)
    slam = load_yaml(slamfile)
    for obj in nav.values():
        if isinstance(obj, dict) and isinstance(obj.get('ros__parameters'), dict):
            obj['ros__parameters']['use_sim_time'] = True
        if isinstance(obj, dict):
            for child in obj.values():
                if isinstance(child, dict) and isinstance(child.get('ros__parameters'), dict):
                    child['ros__parameters']['use_sim_time'] = True

    bt = nav['bt_navigator']['ros__parameters']
    bt.update(global_frame='map', robot_base_frame=BASE, odom_topic=ODOM_TOPIC)
    controller = nav['controller_server']['ros__parameters']
    controller.update(controller_frequency=10.0, odom_topic=ODOM_TOPIC, costmap_update_timeout=0.6)
    controller['progress_checker']['required_movement_radius'] = 0.15
    controller['progress_checker']['movement_time_allowance'] = 18.0
    controller['general_goal_checker']['xy_goal_tolerance'] = 0.30
    mppi = controller['FollowPath']
    mppi.update(plugin='nav2_mppi_controller::MPPIController', motion_model='DiffDrive', time_steps=35, model_dt=0.10, batch_size=500, vx_max=0.30, vx_min=0.0, wz_max=0.55, ax_max=0.5, ax_min=-0.5, az_max=0.8, prune_distance=1.2, visualize=False)
    if 'CostCritic' in mppi:
        mppi['CostCritic']['consider_footprint'] = True
    for kind in ('local', 'global'):
        c = nav[f'{kind}_costmap'][f'{kind}_costmap']['ros__parameters']
        c.update(robot_base_frame=BASE, global_frame=ODOM if kind == 'local' else 'map', footprint=FOOTPRINT, resolution=0.08)
        c.pop('robot_radius', None)
        c['inflation_layer'] = {'plugin': 'nav2_costmap_2d::InflationLayer', 'cost_scaling_factor': 3.0, 'inflation_radius': 0.85}
        obs = {'plugin': 'nav2_costmap_2d::ObstacleLayer', 'enabled': True, 'observation_sources': 'scan', 'scan': {'topic': SCAN, 'max_obstacle_height': 2.0, 'clearing': True, 'marking': True, 'data_type': 'LaserScan', 'raytrace_max_range': 5.5, 'raytrace_min_range': 0.0, 'obstacle_max_range': 4.5, 'obstacle_min_range': 0.0}}
        c['obstacle_layer'] = obs
        if kind == 'local':
            c.update(plugins=['obstacle_layer', 'inflation_layer'], width=6, height=6, update_frequency=5.0, publish_frequency=2.0, rolling_window=True)
        else:
            c.update(plugins=['static_layer', 'obstacle_layer', 'inflation_layer'], update_frequency=1.0, publish_frequency=1.0, track_unknown_space=True)
    planner = nav['planner_server']['ros__parameters']
    if 'GridBased' in planner:
        planner['GridBased'].update(allow_unknown=False, tolerance=0.4)
    behavior = nav['behavior_server']['ros__parameters']
    behavior.update(local_frame=ODOM, global_frame='map', robot_base_frame=BASE)
    velocity = nav['velocity_smoother']['ros__parameters']
    velocity.update(odom_topic=ODOM_TOPIC, max_velocity=[0.30, 0.0, 0.55], min_velocity=[0.0, 0.0, -0.55], max_accel=[0.50, 0.0, 0.8], max_decel=[-0.50, 0.0, -0.8])
    collision = nav.get('collision_monitor', {}).get('ros__parameters', {})
    if collision:
        collision.update(base_frame_id=BASE, odom_frame_id=ODOM)
        if 'scan' in collision:
            collision['scan']['topic'] = SCAN
    slamnode = slam.get('slam_toolbox', {}).get('ros__parameters', {})
    if not slamnode:
        raise SystemExit('slam_toolbox parametre yapisi beklenenden farkli')
    slamnode.update(use_sim_time=True, odom_frame=ODOM, map_frame='map', base_frame=BASE, scan_topic=SCAN, mode='mapping', resolution=0.08, map_update_interval=3.0, minimum_time_interval=0.25, minimum_travel_distance=0.15, minimum_travel_heading=0.15, max_laser_range=12.0)
    CFG.mkdir(parents=True, exist_ok=True)
    save_yaml(CFG / 'rescue_nav2_params.yaml', nav)
    save_yaml(CFG / 'rescue_slam_params.yaml', slam)
    print('=== RESCUE NAV2 / JAZZY HAZIRLIK ===')
    print('Nav2 parametreleri:', CFG / 'rescue_nav2_params.yaml')
    print('SLAM parametreleri:', CFG / 'rescue_slam_params.yaml')
    print('Nav2 ve Gazebo hareket bağlantısı: BILEREK KAPALI')
    print('Robot footprint: 1.04 x 1.26 m konservatif tahmin; SDF tum carpismalarla dogrulanmali')
    print('SONUC: KURULUM_DOSYALARI_HAZIR_HAREKET_YOK')


if __name__ == '__main__':
    main()
