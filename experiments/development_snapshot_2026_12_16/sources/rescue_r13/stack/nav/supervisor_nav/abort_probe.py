"""Drive a real Nav2 abort/replan probe with the robot already stopped in Gazebo."""
import argparse
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np

from live_plan import MapGuard
from registration_snapshot_v1 import map_snapshot
from stop_region_policy import STOP_MARGIN_M, point_report


def choose(arrays, meta):
    from scipy.spatial.transform import Rotation

    yaw = float(Rotation.from_quat(arrays['origin_quaternion']).as_euler('xyz')[2])
    guard = MapGuard(arrays['grid'], float(arrays['resolution']), arrays['origin_xyz'][:2], yaw)
    start = np.asarray(meta['map_chassis_xyz'][:2])
    if not point_report(guard, start, [], STOP_MARGIN_M)['verified']:
        raise ValueError('INITIAL_STOP_REGION_UNVERIFIED')
    # In the V71 test corridor, prefer a short clear route back toward the spawn.
    for angle in (math.pi, 0., math.pi / 2, -math.pi / 2):
        end = start + .80 * np.array([math.cos(angle), math.sin(angle)])
        if guard.check(np.linspace(start, end, 42)) and point_report(
                guard, end, [], STOP_MARGIN_M)['verified']:
            return [*end.tolist(), angle]
    raise ValueError('NO_SHORT_ABORT_PROBE_ROUTE')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stack', required=True, type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--state-dir', type=Path, default=Path.home() / '.rescue_nav_tasks')
    cli.add_argument('--execute-sim-abort-test', required=True, action='store_true')
    args = cli.parse_args()
    if (args.state_dir / 'stop_interlock.json').exists():
        print('STOP_INTERLOCK_PRESENT')
        return 2
    worker = Path(__file__).with_name('supervisor_nav.py')
    try:
        arrays, meta = map_snapshot()
        if meta['frame_id'] != 'map':
            raise ValueError('INVALID_MAP_FRAME')
        goal = choose(arrays, meta)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            request = path / 'request.json'
            snapshot = path / 'snapshot.zip'
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            with ZipFile(snapshot, 'w') as bundle:
                bundle.writestr('MAP_REPORT.json', json.dumps(meta))
                bundle.writestr('SLAM_MAP.npz', buffer.getvalue())
            request.write_text(json.dumps(dict(task_id=f'nav2-abort-probe-{time.time_ns()}',
                                               frame='map', goal=goal)))
            cmd = [sys.executable, str(worker), '--state-dir', str(args.state_dir), 'start',
                   '--execute-sim', '--test-nav2-abort', '--stack', str(args.stack),
                   '--snapshot', str(snapshot), '--request', str(request)]
            with args.out.open('w') as output:
                result = subprocess.run(cmd, stdout=output, check=False)
            report = json.loads(args.out.read_text())
        print(f"{report['status']} | {args.out}")
        return 0 if result.returncode == 0 and report.get('nav2_abort_probe_verified') else 2
    except (OSError, ValueError, RuntimeError) as exc:
        report = dict(status='ABORT_PROBE_BLOCKED', motion_authorized=False, reason=str(exc))
        args.out.write_text(json.dumps(report, indent=2) + '\n')
        print(f"{report['status']} | {exc} | {args.out}")
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
