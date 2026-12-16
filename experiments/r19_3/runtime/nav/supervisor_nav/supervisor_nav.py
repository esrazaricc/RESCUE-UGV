"""Local JSON/CLI interface for the VLA Supervisor navigation worker."""
import argparse
from base64 import b64decode
from binascii import Error as Base64Error
from hashlib import sha256
from contextlib import redirect_stdout
import fcntl
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from live_plan import live
from frontier_selector import mission_report
from rescue_local_policy import MapGuard
from staging_heading_policy import angle, arrival_heading
from stop_region_policy import STOP_MARGIN_M, point_report


def vector(value, size):
    if (not isinstance(value, list) or len(value) != size
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in value)):
        raise ValueError('INVALID_COORDINATES')
    return [float(x) for x in value]


class Task:
    def __init__(self, directory, ident):
        if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', ident):
            raise ValueError('INVALID_TASK_ID')
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.ident = ident
        self.interlock = directory / "stop_interlock.json"
        self.status = directory / f'{ident}.json'
        self.cancel_marker = directory / f'{ident}.cancel'

    def publish(self, report):
        if report['status'] != 'FOLLOW_PATH_REQUESTED':
            report['motion_authorized'] = False
        temp = self.status.with_suffix(f'.{os.getpid()}.tmp')
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temp.replace(self.status)

    def arm_motion(self):
        # Persist before sending FollowPath. Process loss leaves an interlock.
        staging = self.interlock.with_suffix('.tmp')
        staging.write_text(json.dumps({'task_id': self.ident}))
        staging.replace(self.interlock)

    def clear_after_success(self):
        if self.interlock.exists() and json.loads(self.interlock.read_text())['task_id'] == self.ident:
            self.interlock.unlink()

    def validate_restart(self, predecessor_id, snapshot, goal, victim):
        if not self.interlock.exists():
            if predecessor_id:
                raise ValueError('NO_STOP_INTERLOCK_TO_RESUME')
            return
        if not predecessor_id:
            raise ValueError('STOP_INTERLOCK_EXPLICIT_RESUME_REQUIRED')
        pred = Task(self.directory, predecessor_id)
        if json.loads(self.interlock.read_text())['task_id'] != predecessor_id:
            raise ValueError('RESUME_TASK_ID_DOES_NOT_MATCH_STOP')
        stopped = pred.read()
        if (stopped.get('status') != 'STOPPED_ALTERNATIVE_PLANNED'
                or stopped.get('final_idle_verified') is not True
                or stopped.get('terminal_stop', {}).get('verified') is not True
                or stopped.get('victim') != victim):
            raise ValueError('RESUME_REQUIRES_VERIFIED_STOP_AND_ALTERNATIVE')
        if snapshot.resolve() != Path(stopped['stopped_snapshot']).resolve():
            raise ValueError('RESUME_SNAPSHOT_MISMATCH')
        if sha256(snapshot.read_bytes()).hexdigest() != stopped.get('stopped_snapshot_sha256'):
            raise ValueError('RESUME_SNAPSHOT_HASH_MISMATCH')
        verified = [x['goal'] for x in stopped.get('recovery', []) if x['status'] == 'PLAN_ONLY_PASSED']
        if not any(math.dist(v[:2], goal[:2]) <= 1e-6 and angle(v[2]-goal[2]) <= 1e-6
                   for v in verified):
            raise ValueError('RESUME_GOAL_NOT_VERIFIED')

    def read(self):
        report = json.loads(self.status.read_text())
        if report['status'] != 'FOLLOW_PATH_REQUESTED':
            report['motion_authorized'] = False
        else:
            with (self.directory / 'navigation.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    report.update(status='WORKER_LOST_STOP_UNVERIFIED', motion_authorized=False)
        return report

    def cancel_at(self):
        try:
            return int(self.cancel_marker.read_text())
        except FileNotFoundError:
            return None

    def cancel(self):
        if self.read()['status'] not in ('PREFLIGHT', 'FOLLOW_PATH_REQUESTED'):
            raise ValueError('TASK_NOT_CANCELLABLE')
        # Atomic visibility and earliest request wins, including concurrent callers.
        temp = self.cancel_marker.with_suffix(f'.{os.getpid()}.tmp')
        timestamp = time.monotonic_ns()
        temp.write_text(str(timestamp))
        try:
            os.link(temp, self.cancel_marker)
        except FileExistsError:
            timestamp = self.cancel_at()
        finally:
            temp.unlink()
        return timestamp


def parse_request(request):
    if not isinstance(request, dict) or request.get('frame') != 'map':
        raise ValueError('FRAME_MUST_BE_MAP')
    goal = vector(request.get('goal'), 3)
    goal[2] = math.remainder(goal[2], math.tau)
    victim = request.get('victim')
    targets = []
    if victim is not None:
        if not isinstance(victim, dict) or not isinstance(victim.get('id'), str) or not victim['id']:
            raise ValueError('INVALID_VICTIM')
        position = vector(victim.get('xy'), 2)
        if not 2.05 <= math.dist(position, goal[:2]) <= 2.30:
            raise ValueError('GOAL_OUTSIDE_OBSERVATION_BAND')
        targets.append(position)
    return goal, targets


def reference_from_snapshot(snapshot, goal, targets):
    with ZipFile(snapshot) as source:
        meta = json.loads(source.read('MAP_REPORT.json'))
        with np.load(io.BytesIO(source.read('SLAM_MAP.npz')), allow_pickle=False) as z:
            archive = {key: z[key] for key in z.files}
    if meta['frame_id'] != 'map':
        raise ValueError('INVALID_SNAPSHOT_FRAME')
    yaw = float(Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2])
    return dict(pose=[*meta['map_chassis_xyz'][:2], yaw], goal=goal[:2], yaw=goal[2],
                targets=targets, min_clock_ns=int(meta['receipt_clock_ns'])), archive


def save_stopped_snapshot(task, terrain, pose, clock):
    yaw = math.atan2(terrain.rot[1, 0], terrain.rot[0, 0])
    meta = dict(frame_id='map', map_chassis_xyz=[*pose[:2], 0.],
                map_chassis_quat=Rotation.from_euler('z', pose[2]).as_quat().tolist(),
                receipt_clock_ns=clock)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, grid=terrain.g, resolution=terrain.res,
                        origin_xyz=[*terrain.origin, 0.],
                        origin_quaternion=Rotation.from_euler('z', yaw).as_quat())
    output = task.status.with_suffix('.snapshot.zip')
    staging = output.with_suffix('.tmp')
    with ZipFile(staging, 'w') as bundle:
        bundle.writestr('MAP_REPORT.json', json.dumps(meta, allow_nan=False))
        bundle.writestr('SLAM_MAP.npz', buffer.getvalue())
    staging.replace(output)
    return str(output)


def replan(stack, task, report, terrain, final_pose, clock, targets):
    """Offer a newly verified plan without starting another motion action."""
    report['status'] = 'STOPPED_REPLANNING'
    report['recovery'] = []
    task.publish(report)
    rows = [dict(frame_local_id=f'victim-{i}', candidate_map_xy_m=xy)
            for i, xy in enumerate(targets)]
    hypotheses = mission_report(terrain.g, terrain.res, terrain.origin,
                                terrain.rot, final_pose, rows)
    yaw = math.atan2(terrain.rot[1, 0], terrain.rot[0, 0])
    archive = dict(grid=terrain.g, resolution=terrain.res,
                   origin_xyz=[*terrain.origin, 0.],
                   origin_quaternion=Rotation.from_euler('z', yaw).as_quat())
    tried = []
    for option in hypotheses['alternatives']:
        prefix = option['staging_prefix']
        if not prefix:
            continue
        goal = prefix['pose']
        if math.dist(goal[:2], report['goal'][:2]) < .55 or any(
                math.dist(goal[:2], previous) < .45 for previous in tried):
            continue
        tried.append(goal[:2])
        check = dict(goal=goal, status='BLOCKED', checks=[])
        report['recovery'].append(check)
        route = [final_pose[:2]]
        for p in option['route_hint']:
            route.append(p[:2])
            if p == goal:
                break
        try:
            heading = arrival_heading(route)
            check["goal"] = [*goal[:2], heading]
            reference = dict(pose=final_pose, goal=goal[:2], yaw=heading, targets=targets,
                             min_clock_ns=clock)
            live(stack, reference, archive, check, task, recovery_plan=True)
        except (RuntimeError, ValueError) as exc:
            check['reason'] = str(exc)
        if check['status'] == 'PLAN_ONLY_PASSED':
            report['status'] = 'STOPPED_ALTERNATIVE_PLANNED'
            return
        if len(tried) >= 3:
            break
    report['status'] = 'STOPPED_NO_VERIFIED_ALTERNATIVE'


def refresh_stopped_replan(stack, task, report, targets):
    from registration_snapshot_v1 import map_snapshot

    if (not task.interlock.exists()
            or json.loads(task.interlock.read_text())['task_id'] != task.ident
            or report.get('final_idle_verified') is not True
            or report.get('terminal_stop', {}).get('verified') is not True
            or report.get('action_status') not in (4, 5, 6)):
        raise ValueError('REFRESH_REQUIRES_VERIFIED_STOP_INTERLOCK')
    arrays, meta = map_snapshot()
    yaw = float(Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2])
    pose = [*meta['map_chassis_xyz'][:2], yaw]
    clock = int(meta['receipt_clock_ns'])
    prev = report['final_pose']
    if (meta['frame_id'] != 'map' or clock < report['arrival_clock_ns']
            or math.dist(pose[:2], prev[:2]) > .10 or angle(pose[2] - prev[2]) > math.radians(5)):
        raise ValueError('STOPPED_POSE_OR_SESSION_CHANGED')
    rotation = float(Rotation.from_quat(arrays['origin_quaternion']).as_euler('xyz')[2])
    terrain = MapGuard(arrays['grid'], float(arrays['resolution']), arrays['origin_xyz'][:2], rotation)
    stop = point_report(terrain, pose, targets, STOP_MARGIN_M)
    if not stop['verified']:
        raise ValueError('REFRESHED_STOP_REGION_UNVERIFIED')
    previous = report.get('recovery', [])
    replan(stack, task, report, terrain, pose, clock, targets)
    report['previous_recovery'] = previous
    report['refreshed_stop_pose'] = pose
    report['refreshed_stop_region'] = stop
    if report['status'] == 'STOPPED_ALTERNATIVE_PLANNED':
        report['stopped_snapshot'] = save_stopped_snapshot(task, terrain, pose, clock)
        report['stopped_snapshot_sha256'] = sha256(Path(report['stopped_snapshot']).read_bytes()).hexdigest()


def retry_stopped(args, task):
    with (task.directory / 'navigation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = task.read()
        if report['status'] not in ('STOPPED_NO_VERIFIED_ALTERNATIVE', 'STOPPED_REPLAN_ERROR',
                                    'STOPPED_ALTERNATIVE_PLANNED'):
            raise ValueError('TASK_NOT_AVAILABLE_FOR_REPLAN')
        targets = [report['victim']['xy']] if report.get('victim') else []
        try:
            refresh_stopped_replan(args.stack, task, report, targets)
        except Exception as exc:
            report.update(status='STOPPED_REPLAN_ERROR', recovery_error=str(exc))
        task.publish(report)
        return report


def observe_arrival(report, evidence):
    """Associate trusted perception evidence with a recorded staging arrival."""
    victim = report.get('victim')
    if report['status'] != 'REACHED_AND_STOPPED' or not victim:
        raise ValueError('OBSERVATION_REQUIRES_VERIFIED_STAGING_ARRIVAL')
    if (not isinstance(evidence, dict) or evidence.get('task_id') != report['task_id'] or evidence.get('victim_id') != victim['id']
            or evidence.get('frame') != 'map' or evidence.get('confirmed') is not True):
        raise ValueError('VICTIM_EVIDENCE_MISMATCH')
    pose = report['final_pose']
    observations = evidence.get('observations', [])
    if not isinstance(observations, list) or not 2 <= len(observations) <= 20:
        raise ValueError('TWO_INDEPENDENT_OBSERVATIONS_REQUIRED')
    stamps = set()
    fingerprints = set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError('INVALID_ARRIVAL_OBSERVATION')
        stamp = observation.get('stamp_ns')
        xy = vector(observation.get('xy'), 2)
        source_pose = vector(observation.get('robot_pose'), 3)
        if (type(stamp) is not int or stamp <= report['arrival_clock_ns']
                or not .0 <= (stamp - report['arrival_clock_ns']) / 1e9 <= 15.
                or math.dist(source_pose[:2], pose[:2]) > .15 or angle(source_pose[2]-pose[2]) > .25
                or math.dist(xy, victim['xy']) > .30 or not 1.8 <= math.dist(xy, pose[:2]) <= 2.30):
            raise ValueError('INVALID_ARRIVAL_OBSERVATION')
        payload = observation.get('sensor_content_b64')
        if not isinstance(payload, str) or not 1 <= len(payload) <= 4_000_000:
            raise ValueError('INVALID_SENSOR_CONTENT')
        try:
            raw = b64decode(payload, validate=True)
        except (Base64Error, ValueError) as exc:
            raise ValueError('INVALID_SENSOR_CONTENT') from exc
        content_hash = sha256(raw).hexdigest()
        if not raw or stamp in stamps or content_hash in fingerprints:
            raise ValueError('DUPLICATE_SENSOR_OBSERVATION')
        stamps.add(stamp)
        fingerprints.add(content_hash)
    if len(stamps) < 2:
        raise ValueError('TWO_INDEPENDENT_OBSERVATIONS_REQUIRED')
    return dict(status='OBSERVATION_CONFIRMED', evidence_count=len(stamps), sensor_content_sha256=sorted(fingerprints), victim_id=victim['id'])


def run(args, request, task):
    for key in ('RESCUE_SIM_ROUTE_V63', 'RESCUE_SIM_ESCAPE_V64', 'RESCUE_SIM_BACKUP'):
        os.environ[key] = '0'
    goal, targets = parse_request(request)
    abort_probe = getattr(args, 'test_nav2_abort', False)
    if abort_probe and (args.operation != 'start' or getattr(args, 'resume_from', None) or targets):
        raise ValueError('ABORT_PROBE_REQUIRES_NEW_SIM_TEST_TASK')
    reference, archive = reference_from_snapshot(args.snapshot, goal, targets)
    report = dict(task_id=request['task_id'], status='PREFLIGHT', goal=goal,
                  victim=request.get('victim'), motion_authorized=False, checks=[])
    if abort_probe:
        report['test_nav2_abort'] = True
    with (task.directory / 'navigation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if task.status.exists():
            raise ValueError('TASK_ID_ALREADY_USED')
        if args.operation == 'start':
            predecessor = getattr(args, 'resume_from', None)
            task.validate_restart(predecessor, args.snapshot, goal, report['victim'])
            if predecessor:
                report['resumed_from_task_id'] = predecessor
        task.publish(report)
        try:
            returned = live(args.stack, reference, archive, report, task, args.operation == 'start')
            if returned:
                terrain, final_pose, clock = returned
                report['arrival_clock_ns'] = clock
                report['stopped_snapshot'] = save_stopped_snapshot(task, terrain, final_pose, clock)
                report['stopped_snapshot_sha256'] = sha256(Path(report['stopped_snapshot']).read_bytes()).hexdigest()
                if report['status'] == 'REACHED_AND_STOPPED':
                    task.clear_after_success()
                if report['status'] == 'STOPPED_REPLAN_REQUIRED':
                    replan(args.stack, task, report, terrain, final_pose, clock, targets)
                    if (report['status'] == 'STOPPED_NO_VERIFIED_ALTERNATIVE'
                            and any(x.get('reason') == 'LIVE_MAP_DIFFERS_FROM_REFERENCE'
                                    for x in report.get('recovery', []))):
                        try:
                            refresh_stopped_replan(args.stack, task, report, targets)
                        except Exception as refresh_error:
                            report.update(status='STOPPED_REPLAN_ERROR', recovery_error=str(refresh_error))
        except (Exception, KeyboardInterrupt) as exc:
            failure = f'{type(exc).__name__}: {exc}'
            report['reason'] = failure
            if report['status'] == 'STOPPED_REPLANNING':
                report['status'] = 'STOPPED_REPLAN_ERROR'
            elif report['status'] == 'FOLLOW_PATH_REQUESTED' or report['motion_authorized']:
                report['status'] = 'STOP_OR_NAVIGATION_UNVERIFIED'
            elif task.cancel_at():
                report['status'] = 'CANCELLED_BEFORE_MOTION'
            elif args.operation == 'start' and 'NAV2_PREFLIGHT_REJECTED' in failure:
                rotation = Rotation.from_quat(archive['origin_quaternion']).as_euler('xyz')[2]
                terrain = MapGuard(archive['grid'], float(archive['resolution']),
                                   archive['origin_xyz'][:2], float(rotation))
                if point_report(terrain, reference['pose'], targets, STOP_MARGIN_M)['verified']:
                    # The failed preflight issued no motion. Recovery preflight again verifies
                    # stationary live pose, map equality and the navigation safety graph.
                    try:
                        replan(args.stack, task, report, terrain, reference['pose'],
                               reference['min_clock_ns'], targets)
                    except Exception as replan_error:
                        report.update(status='STOPPED_REPLAN_ERROR', recovery_error=str(replan_error))
                else:
                    report['status'] = 'BLOCKED'
            else:
                report['status'] = 'BLOCKED'
        report['restart_required'] = task.interlock.exists()
        task.publish(report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--state-dir', type=Path, default=Path.home() / '.rescue_nav_tasks')
    sub = cli.add_subparsers(dest='operation', required=True)
    for operation in ('plan', 'start'):
        action = sub.add_parser(operation)
        action.add_argument('--request', type=Path, required=True)
        action.add_argument('--snapshot', type=Path, required=True)
        action.add_argument('--stack', type=Path, default=Path.home() / 'RESCUE-UGV-sim')
        if operation == 'start':
            action.add_argument('--execute-sim', required=True, action='store_true')
            action.add_argument('--resume-from', metavar='STOPPED_TASK_ID')
            action.add_argument('--test-nav2-abort', action='store_true')
    retry = sub.add_parser('replan-stopped')
    retry.add_argument('task_id')
    retry.add_argument('--stack', type=Path, default=Path.home() / 'RESCUE-UGV-sim')
    for operation in ('status', 'cancel', 'verify-arrival'):
        action = sub.add_parser(operation)
        action.add_argument('task_id')
        if operation == 'verify-arrival':
            action.add_argument('--evidence', type=Path, required=True)
    args = cli.parse_args()
    for key in ('RESCUE_SIM_ROUTE_V63', 'RESCUE_SIM_ESCAPE_V64', 'RESCUE_SIM_BACKUP'):
        os.environ[key] = '0'
    try:
        if args.operation in ('plan', 'start'):
            request = json.loads(args.request.read_text())
            with redirect_stdout(sys.stderr):
                result = run(args, request, Task(args.state_dir, request['task_id']))
        else:
            task = Task(args.state_dir, args.task_id)
            if args.operation == 'replan-stopped':
                with redirect_stdout(sys.stderr):
                    result = retry_stopped(args, task)
            elif args.operation == 'cancel':
                result = dict(task_id=args.task_id, status='CANCEL_REQUESTED', cancel_mono_ns=task.cancel())
            elif args.operation == 'verify-arrival':
                result = observe_arrival(task.read(), json.loads(args.evidence.read_text()))
            else:
                result = task.read()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(json.dumps(dict(status='REQUEST_REJECTED', reason=str(exc))))
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result['status'] in {
        'PLAN_ONLY_PASSED', 'REACHED_AND_STOPPED', 'STOPPED_ALTERNATIVE_PLANNED',
        'CANCEL_REQUESTED', 'OBSERVATION_CONFIRMED',
    } or args.operation == 'status' else 2


if __name__ == '__main__':
    raise SystemExit(main())
