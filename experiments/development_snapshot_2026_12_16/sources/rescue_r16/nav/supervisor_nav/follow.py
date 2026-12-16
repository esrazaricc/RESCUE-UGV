"""Execute one checked Gazebo segment through the existing Nav2 controller."""
import math
import time
import uuid

from live_plan import standoff

import numpy as np

from rescue_local_policy import local_shift, remaining_route
from staging_heading_policy import angle
from stop_region_policy import STOP_MARGIN_M, point_report


def execute(nav, node, path, points, guard, pose, idle, active_goals, read_pose, report, task, targets):
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import FollowPath

    def require(ok, reason):
        if not ok:
            raise RuntimeError(reason)

    def sim_ready():
        publishers = node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')
        return (node.ready() and node.graph_ok()
                and [p.node_name for p in publishers] == ['rescue_safety_watchdog_v2'])

    def map_odom():
        tf = node.buffer.lookup_transform('map', 'rescue_ugv/odom', nav.Time())
        stamp = tf.header.stamp.sec * 10**9 + tf.header.stamp.nanosec
        require(stamp > 0 and abs(node.get_clock().now().nanoseconds - stamp) <= 2_500_000_000,
                'MAP_ODOM_TF_STALE')
        tr, q = tf.transform.translation, tf.transform.rotation
        return dict(translation=[tr.x, tr.y, tr.z], quat=[q.x, q.y, q.z, q.w])

    def odom_xy():
        data, seen = node.snapshot()
        require('odom' in data and time.monotonic()-seen['odom'] < 1.7, 'ODOM_STALE')
        p = data['odom'].pose.pose.position
        require(math.isfinite(p.x) and math.isfinite(p.y), 'ODOM_INVALID')
        return (p.x, p.y)

    client = nav.ActionClient(node, FollowPath, '/follow_path')
    require(client.wait_for_server(timeout_sec=5), 'FOLLOW_PATH_SERVER_MISSING')
    current = read_pose()
    require(sim_ready() and idle() and math.dist(pose[:2], current[:2]) <= .10
            and angle(current[2] - pose[2]) <= math.radians(5), 'FINAL_DISPATCH_GUARD')
    require(guard().check(points) and all(point_report(guard(), q, targets, STOP_MARGIN_M)['verified']
            for q in points[-2:]), 'FINAL_MAP_OR_STOP_REGION')
    require(not task.cancel_at(), 'CANCELLED_BEFORE_MOTION')
    first_tf = map_odom()
    previous = odom_xy()
    goal = FollowPath.Goal()
    goal.path = path
    goal.controller_id = 'FollowPath'
    if report.get('test_nav2_abort'):
        # Probe an actual Nav2 controller-selection failure. Never activate a
        # replacement controller, override safety parameters or publish velocity.
        require(hasattr(FollowPath.Result, 'INVALID_CONTROLLER'), 'NAV2_ABORT_PROBE_UNSUPPORTED')
        goal.controller_id = f'__rescue_abort_probe_{uuid.uuid4().hex}'
        report['abort_probe_expected_error_code'] = int(FollowPath.Result.INVALID_CONTROLLER)
    goal.goal_checker_id = 'general_goal_checker'
    if hasattr(goal, 'progress_checker_id'):
        goal.progress_checker_id = 'progress_checker'

    pending = None
    handle = None
    result = None
    task.arm_motion()
    report.update(status='FOLLOW_PATH_REQUESTED', motion_authorized=True, trace=[])
    task.publish(report)
    started = time.monotonic()
    interrupted = None
    cancel_sent_ns = None
    travelled = 0.
    try:
        pending = client.send_goal_async(goal)
        require(nav.await_future(pending, 8.), 'FOLLOW_PATH_ACCEPT_TIMEOUT')
        handle = pending.result()
        pending = None
        require(handle is not None and handle.accepted, 'FOLLOW_PATH_REJECTED')
        own = bytes(handle.goal_id.uuid)
        result = handle.get_result_async()
        while not result.done():
            if task.cancel_at():
                interrupted = 'SUPERVISOR_CANCEL'
                break
            require(sim_ready(), 'SIM_SENSORS_OR_SAFETY_GRAPH_LOST')
            require(all(name == 'follow_path' and ident == own for name, ident in active_goals()),
                    'OTHER_ACTION_ACTIVE')
            require(time.monotonic() - started < 90., 'STAGE_TIME_BOUND')
            p = read_pose(0.)
            op = odom_xy()
            travelled += math.dist(previous, op)
            previous = op
            remaining = remaining_route(points, p)
            deviation = float(np.linalg.norm(remaining[1]-remaining[0]))
            shift = local_shift(remaining, first_tf, map_odom())
            terrain = guard()
            observed = point_report(terrain, p, targets)
            clearance = observed.get('obstacle_clearance_lower_m')
            laser = node.snapshot()[0]['scan']
            valid_returns = [float(x) for x in laser.ranges
                             if math.isfinite(x) and laser.range_min <= x <= laser.range_max]
            report['trace'].append(dict(pose=p, travel_m=travelled, path_deviation_m=deviation,
                                        tf_shift_m=shift, slam_clearance_lower_m=clearance,
                                        nearest_lidar_return_m=min(valid_returns, default=None)))
            if len(report['trace']) % 10 == 1:
                task.publish(report)
            gates = dict(travel=travelled <= 6.5, deviation=deviation <= .25,
                         tf=shift <= .15, grid=terrain.check(remaining),
                         standoff=standoff(remaining, np.asarray(targets)))
            report['failed_guards'] = [k for k,v in gates.items() if not v]
            require(not report['failed_guards'], 'STAGE_TRAVEL_DEVIATION_TF_OR_MAP_GUARD')
            time.sleep(.1)
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = str(exc) or type(exc).__name__
    finally:
        if pending is not None:
            if nav.await_future(pending, 5.):
                handle = pending.result()
            else:
                report['cancel_status'] = 'GOAL_ACCEPTANCE_UNRESOLVED'
        if handle is not None and handle.accepted:
            result = result or handle.get_result_async()
            if not result.done():
                cancel_sent_ns = time.monotonic_ns()
                cancellation = handle.cancel_goal_async()
                if nav.await_future(cancellation, 5.) and cancellation.result() is not None:
                    report['cancel_accepted'] = any(bytes(v.goal_id.uuid) == bytes(handle.goal_id.uuid)
                                                    for v in cancellation.result().goals_canceling)
            if nav.await_future(result, 8.) and result.result() is not None:
                response = result.result()
                report.update(action_status=int(response.status),
                              action_error_code=int(response.result.error_code),
                              action_error_msg=str(response.result.error_msg))
            else:
                report['cancel_status'] = 'ACTION_RESULT_UNRESOLVED'
        deadline = time.monotonic() + 8.
        stable_since = None
        report['final_idle_verified'] = False
        while time.monotonic() < deadline:
            if idle():
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= .5:
                    report['final_idle_verified'] = True
                    confirmed = time.monotonic_ns()
                    mark = task.cancel_at() or cancel_sent_ns
                    if mark:
                        report['cancel_to_confirmed_stop_s'] = (confirmed - mark) / 1e9
                    break
            else:
                stable_since = None
            time.sleep(.1)
        report['odometry_travel_m'] = travelled
    report['motion_authorized'] = False
    terminal = report.get('action_status') in (
        GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED)
    report['interruption'] = interrupted
    report['cancel_sent_mono_ns'] = cancel_sent_ns
    for key in ('slam_clearance_lower_m', 'nearest_lidar_return_m'):
        report[f'min_{key}'] = min((t[key] for t in report['trace'] if t[key] is not None), default=None)
    require(terminal and report['final_idle_verified'] and sim_ready(), 'STOP_OR_TERMINATION_UNVERIFIED')
    final = read_pose()
    if report.get('test_nav2_abort'):
        require(report['action_status'] == GoalStatus.STATUS_ABORTED
                and report.get('action_error_code') == report['abort_probe_expected_error_code']
                and not task.cancel_at() and interrupted is None,
                'EXPECTED_NAV2_ABORT_NOT_OBSERVED')
        require(math.dist(pose[:2], final[:2]) <= .03, 'ABORT_PROBE_ROBOT_MOVED')
        report['nav2_abort_probe_verified'] = True
    terrain = guard()
    report['final_pose'] = final
    report['terminal_stop'] = point_report(terrain, final, targets, STOP_MARGIN_M)
    require(report['terminal_stop']['verified'], 'ACTUAL_STOP_REGION_UNVERIFIED')
    distance = math.dist(final[:2], points[-1])
    yaw_error = angle(final[2] - nav.yaw_of(path.poses[-1].pose.orientation))
    report.update(endpoint_error_m=distance, endpoint_yaw_error_rad=yaw_error)
    succeeded = (interrupted is None and not task.cancel_at()
                 and report['action_status'] == GoalStatus.STATUS_SUCCEEDED
                 and report.get('action_error_code') == 0 and distance <= .15 and yaw_error <= .25)
    report['status'] = 'REACHED_AND_STOPPED' if succeeded else 'STOPPED_REPLAN_REQUIRED'
    return terrain, final, node.get_clock().now().nanoseconds
