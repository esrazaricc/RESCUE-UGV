"""Request a Nav2 plan for the first archived A7 stage and validate it."""
import math
from pathlib import Path
import sys
import threading
import time
from importlib import import_module

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rescue_local_policy import MapGuard
from staging_heading_policy import angle, arrival_heading
from stop_region_policy import STOP_MARGIN_M, point_report


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def standoff(points, targets):
    path = np.asarray(points)
    steps = np.diff(path, axis=0)
    length_sq = np.maximum(np.sum(steps ** 2, axis=1), 1e-12)
    for target in targets:
        offset = target - path[:-1]
        fraction = np.clip(np.sum(offset * steps, axis=1) / length_sq, 0, 1)
        if np.min(np.linalg.norm(offset - fraction[:, None] * steps, axis=1)) < 1.8:
            return False
    return True


def live(stack, reference, archive, report, task, execute_sim=False, recovery_plan=False):
    sys.path.insert(0, str(stack))
    nav = import_module('rescue_nav2_otonom_arama')
    from action_msgs.msg import GoalStatusArray
    from rclpy.duration import Duration
    from rclpy.signals import SignalHandlerOptions
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

    nav.rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    executor = None
    thread = None
    try:
        node = nav.SearchNode()
        active = {}
        actions = ('navigate_to_pose', 'navigate_through_poses', 'follow_waypoints', 'follow_path',
                   'spin', 'backup', 'drive_on_heading', 'assisted_teleop', 'dock_robot', 'undock_robot')
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

        def status_cb(name, msg):
            active[name] = [bytes(s.goal_info.goal_id.uuid)
                            for s in msg.status_list if s.status in (1, 2, 3)]

        def active_goals():
            return [(name, ident) for name, ids in active.copy().items() for ident in ids]

        subscriptions = [
            node.create_subscription(GoalStatusArray, f'/{name}/_action/status',
                                     lambda msg, key=name: status_cb(key, msg), qos)
            for name in actions
        ]
        assert len(subscriptions) == len(actions)
        executor = nav.SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()

        def idle():
            data, received = node.snapshot()
            if 'odom' not in data or time.monotonic() - received['odom'] >= 1.7:
                return False
            twist = data['odom'].twist.twist
            return (not any(active.copy().values())
                    and math.hypot(twist.linear.x, twist.linear.y) <= .02
                    and abs(twist.angular.z) <= .03)

        def read_pose(wait_seconds=8.):
            tf = node.buffer.lookup_transform('map', nav.BASE_FRAME, nav.Time(), timeout=Duration(seconds=wait_seconds))
            timestamp = tf.header.stamp.sec * 10**9 + tf.header.stamp.nanosec
            now = node.get_clock().now().nanoseconds
            require(now >= reference['min_clock_ns'], 'SIM_CLOCK_BEFORE_ARCHIVE')
            require(timestamp > 0 and abs(now - timestamp) <= 2_500_000_000, 'TF_STALE')
            translation = tf.transform.translation
            return [translation.x, translation.y, nav.yaw_of(tf.transform.rotation)]

        stable = None
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if node.ready() and node.graph_ok() and idle():
                stable = stable or time.monotonic()
                if time.monotonic() - stable >= .5:
                    break
            else:
                stable = None
            time.sleep(.1)
        else:
            data, received = node.snapshot()
            report['idle_gate_diagnostic'] = dict(
                ready=bool(node.ready()), graph_ok=bool(node.graph_ok()), idle=bool(idle()),
                active_actions=[name for name, ident in active_goals()],
                sensor_age_s={key: time.monotonic()-value for key,value in received.items()},
                publishers={topic:[p.node_name for p in node.get_publishers_info_by_topic(topic)]
                            for topic in ('/clock','/cmd_vel','/rescue_ugv/cmd_vel_request',
                                          '/rescue_ugv/scan','/model/rescue_ugv/odometry',
                                          '/model/rescue_ugv/cmd_vel')},
                request_subscribers=node.count_subscribers('/rescue_ugv/cmd_vel_request'),
                compute_path_ready=bool(node.plan.server_is_ready()))
            raise RuntimeError('SENSORS_OR_NAVIGATION_STACK_NOT_IDLE')
        require([p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]
                == ['rescue_safety_watchdog_v2'], 'WATCHDOG_PUBLISHER_UNVERIFIED')
        require(node.plan.wait_for_server(timeout_sec=25), 'COMPUTE_PATH_SERVER_MISSING')

        cached_guard = [None, None]

        def map_guard(same_archive=True):
            msg = node.snapshot()[0]['map']
            info = msg.info
            grid = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
            origin = [info.origin.position.x, info.origin.position.y]
            yaw = nav.yaw_of(info.origin.orientation)
            require(msg.header.frame_id == 'map', 'LIVE_MAP_FRAME')
            require(not same_archive or (np.array_equal(grid, archive['grid'])
                    and abs(info.resolution - float(archive['resolution'])) <= 1e-8
                    and math.dist(origin, archive['origin_xyz'][:2]) <= 1e-5
                    and angle(yaw - nav.yaw_of(type(info.origin.orientation)(
                        x=float(archive['origin_quaternion'][0]), y=float(archive['origin_quaternion'][1]),
                        z=float(archive['origin_quaternion'][2]), w=float(archive['origin_quaternion'][3])))) <= 1e-5),
                    'LIVE_MAP_DIFFERS_FROM_REFERENCE')
            if msg is not cached_guard[0]:
                cached_guard[:] = [msg, MapGuard(grid, info.resolution, origin, yaw)]
            return cached_guard[1]

        pose = read_pose()
        report['live_start_pose'] = pose
        require(math.dist(pose[:2], reference['pose'][:2]) <= .25
                and angle(pose[2] - reference['pose'][2]) <= math.radians(10),
                'LIVE_POSE_DIFFERS_FROM_REFERENCE')
        targets = np.asarray(reference['targets'])
        require(point_report(map_guard(), pose, targets.tolist(), 0.)['verified'], 'START_STOP_REGION')
        original = nav.validate_full_route
        captured = []

        def checked(n, path, candidate):
            ok, detail = original(n, path, candidate)
            detail = dict(detail)
            points = [read_pose()[:2], *[[p.pose.position.x, p.pose.position.y] for p in path.poses],
                      [candidate['x'], candidate['y']]]
            detail['path_xy_m'] = points
            if ok:
                guard = map_guard()
                terminal = [point_report(guard, p, targets.tolist(), STOP_MARGIN_M) for p in points[-2:]]
                detail.update(terminal_regions=terminal, slam_route=guard.check(points),
                              target_standoff=standoff(points, targets))
                ok = (detail.get('known_footprint_verified') is True
                      and detail.get('escape_used') is False
                      and detail.get('route_length_m', math.inf) <= 6.
                      and detail.get('minimum_clearance_m', 0.) >= 1.
                      and detail['slam_route'] and detail['target_standoff']
                      and all(x['verified'] for x in terminal))
                if not ok:
                    detail['reason'] = 'COMBINED_MAP_OR_ROUTE_GATE'
            report['checks'][-1]['validation'] = detail
            if ok:
                captured[:] = [path]
            return ok, detail

        def attempt(yaw):
            require(idle(), 'ROBOT_NOT_IDLE_DURING_PLAN')
            current = read_pose()
            require(math.dist(current[:2], pose[:2]) <= .10
                    and angle(current[2] - pose[2]) <= math.radians(5), 'ROBOT_POSE_CHANGED')
            map_guard()
            require(recovery_plan or not task.cancel_at(), 'CANCELLED_BEFORE_MOTION')
            captured.clear()
            candidate = dict(x=reference['goal'][0], y=reference['goal'][1], yaw=yaw,
                             strict_known_route=True, clearance_threshold_m=1.,
                             max_route_length_m=6., backtrack=False)
            result = dict(candidate=candidate)
            report['checks'].append(result)
            accepted, reason = nav.preflight_path(node, candidate)
            result.update(accepted=bool(accepted), reason=reason)
            require(accepted and captured, 'NAV2_PREFLIGHT_REJECTED')
            path = captured[0].poses
            tangent = arrival_heading([(p.pose.position.x, p.pose.position.y) for p in path])
            return tangent, nav.yaw_of(path[-1].pose.orientation)

        nav.validate_full_route = checked
        try:
            first_heading, _ = attempt(reference['yaw'])
            if angle(first_heading - reference['yaw']) > .25 and not reference['targets'] and not recovery_plan:
                report['requested_goal'] = list(report['goal'])
                reference['yaw'] = float(first_heading)
                report['goal'] = [*reference['goal'], reference['yaw']]
                report['exploration_heading_adjusted'] = True
                print('EXPLORATION_HEADING_ADJUSTED', report['goal'], flush=True)
            require(angle(first_heading - reference['yaw']) <= .25, 'REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE')
            actual_heading, terminal_yaw = attempt(reference['yaw'])
            require(angle(actual_heading - first_heading) <= .25
                    and angle(terminal_yaw - reference['yaw']) <= .05, 'ARRIVAL_HEADING_MISMATCH')
            require(idle(), 'ROBOT_NOT_IDLE_AFTER_PLAN')
            final_pose = read_pose()
            require(math.dist(final_pose[:2], pose[:2]) <= .10
                    and angle(final_pose[2] - pose[2]) <= math.radians(5), 'ROBOT_POSE_CHANGED')
            map_guard()
            report['status'] = 'PLAN_ONLY_PASSED'
            if execute_sim:
                from follow import execute
                stage_path = captured[0]
                points = report['checks'][-1]['validation']['path_xy_m']
                return execute(nav, node, stage_path, points, lambda: map_guard(False), pose, idle,
                               active_goals, read_pose, report, task, reference['targets'])
        finally:
            nav.validate_full_route = original
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=3)
        if thread is not None:
            thread.join(timeout=3)
        if node is not None:
            node.destroy_node()
        if nav.rclpy.ok():
            nav.rclpy.shutdown()
