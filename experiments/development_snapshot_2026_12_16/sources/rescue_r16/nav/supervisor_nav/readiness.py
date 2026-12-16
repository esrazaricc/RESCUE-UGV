"""Collect a same-session checkpoint and candidate for the live cancellation test."""
import argparse
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from config_fingerprint import differences, fingerprint
from supervisor_nav import live, reference_from_snapshot, Task
from rescue_local_policy import MapGuard
from registration_snapshot_v1 import map_snapshot
from stop_region_policy import STOP_MARGIN_M, point_report
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def candidate(arrays, meta):
    rotation = Rotation.from_quat(arrays['origin_quaternion']).as_euler('xyz')[2]
    guard = MapGuard(arrays['grid'], float(arrays['resolution']),
                     arrays['origin_xyz'][:2], rotation)
    yaw = float(Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2])
    start = np.asarray(meta['map_chassis_xyz'][:2])
    if not point_report(guard, start, [], STOP_MARGIN_M)['verified']:
        raise RuntimeError('START_STOP_REGION_UNVERIFIED')
    for angle in (0., .18, -.18, .35, -.35):
        direction = yaw + angle
        goal = start + .73 * np.array([math.cos(direction), math.sin(direction)])
        samples = np.linspace(start, goal, 40)
        reports = [point_report(guard, q, [], STOP_MARGIN_M) for q in samples]
        if all(p['verified'] for p in reports) and guard.check(samples):
            return [*goal.tolist(), direction], min(p['obstacle_region_lower_m'] for p in reports)
    raise RuntimeError('NO_SHORT_CANCELLATION_ROUTE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stack', required=True, type=Path)
    parser.add_argument('--world', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--offline-snapshot', type=Path)
    args = parser.parse_args()
    for key in ('RESCUE_SIM_ROUTE_V63', 'RESCUE_SIM_ESCAPE_V64', 'RESCUE_SIM_BACKUP'):
        os.environ[key] = '0'
    report = dict(status='BLOCKED', motion_authorized=False)
    files = {}
    try:
        config = fingerprint(args.stack, args.world)
        expected = json.loads((ROOT / 'config_reference.json').read_text())
        diff = differences(config, expected)
        report['configuration_differences'] = diff
        files['CONFIG_FINGERPRINT.json'] = json.dumps(config, indent=2)
        if diff:
            raise RuntimeError('CONFIGURATION_MISMATCH')
        if args.offline_snapshot:
            with ZipFile(args.offline_snapshot) as fixture:
                meta = json.loads(fixture.read('MAP_REPORT.json'))
                with np.load(io.BytesIO(fixture.read('SLAM_MAP.npz')), allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
        else:
            arrays, meta = map_snapshot()
        if meta['frame_id'] != 'map':
            raise RuntimeError('INVALID_MAP_FRAME')
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        files.update({'SLAM_MAP.npz': buffer.getvalue(), 'MAP_REPORT.json': json.dumps(meta, indent=2)})
        goal, minimum = candidate(arrays, meta)
        report['candidate'] = goal
        report['candidate_min_stop_clearance_m'] = minimum
        if args.offline_snapshot:
            report['status'] = 'OFFLINE_CANDIDATE_FOUND'
        else:
            with TemporaryDirectory() as directory:
                path = Path(directory)
                snapshot = path / 'snapshot.zip'
                with ZipFile(snapshot, 'w') as archive:
                    for name in ('SLAM_MAP.npz', 'MAP_REPORT.json'):
                        archive.writestr(name, files[name])
                reference, arrays = reference_from_snapshot(snapshot, goal, [])
                report['checks'] = []
                with redirect_stdout(sys.stderr):
                    live(args.stack, reference, arrays, report, Task(path, 'readiness'))
    except Exception as exc:
        report['reason'] = f'{type(exc).__name__}: {exc}'
    files['READINESS.json'] = json.dumps(report, indent=2, allow_nan=False)
    with ZipFile(args.out, 'w', ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    print(f"{report['status']} | {report.get('reason', '')} | {args.out}")
    return 0 if report['status'] in ('PLAN_ONLY_PASSED', 'OFFLINE_CANDIDATE_FOUND') else 2


if __name__ == '__main__':
    raise SystemExit(main())
