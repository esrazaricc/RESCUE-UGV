"""Report the exact simulation, SLAM, Nav2 and TF inputs for team comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def fingerprint(repo, world):
    integration = repo / 'rescue_nav2_jazzy_integration'
    files = [
        'config/rescue_slam_params.yaml',
        'config/rescue_nav2_params_rpp.yaml',
        'launch/rescue_nav2_low_lidar_rpp.launch.py',
        'launch/rescue_slam_startup_gate.py',
        'launch/rescue_navigation_launch.py',
        'scripts/rescue_odom_tf.py',
        'scripts/rescue_nav2_watchdog_bridge.py',
    ]
    model = ET.parse(world).find('.//model[@name="rescue_ugv"]')
    wheel = model.findtext('.//wheel_separation')
    return {
        'world_file': world.name,
        'world_sha256': sha256(world.read_bytes()).hexdigest(),
        'wheel_separation_m': float(wheel),
        'tf_frames': ['map', 'rescue_ugv/odom', 'rescue_ugv/chassis'],
        'sha256': {name: sha256((integration / name).read_bytes()).hexdigest() for name in files}
        | {'scripts/safety_watchdog_v2.py': sha256((repo / 'scripts/safety_watchdog_v2.py').read_bytes()).hexdigest()},
    }


def differences(actual, expected):
    fields = ('world_sha256', 'wheel_separation_m', 'tf_frames')
    diff = {key: {'actual': actual.get(key), 'expected': expected.get(key)}
            for key in fields if actual.get(key) != expected.get(key)}
    runtime = actual['sha256']
    reference = expected['sha256']
    for key in sorted(runtime.keys() | reference.keys()):
        if runtime.get(key) != reference.get(key):
            diff[key] = {'actual': runtime.get(key), 'expected': reference.get(key)}
    return diff


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--expected', type=Path)
    args = parser.parse_args()
    actual = fingerprint(args.repo, args.world)
    if args.expected is None:
        print(json.dumps(actual, indent=2))
    else:
        diff = differences(actual, json.loads(args.expected.read_text()))
        print(json.dumps({'status': 'MATCH' if not diff else 'MISMATCH', 'differences': diff},
                         indent=2))
        raise SystemExit(int(bool(diff)))
