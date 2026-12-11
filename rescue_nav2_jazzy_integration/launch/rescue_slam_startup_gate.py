#!/usr/bin/env python3
"""Wall-time bounded SLAM lifecycle/TF/data readiness gate; no motion output."""
import argparse
import math
import time
from collections import deque


def ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def fresh(stamp, clock, max_age=2.0, future=0.5):
    return stamp > 0 and clock > 0 and -future <= (clock-stamp)/1e9 <= max_age


def progress(values):
    return len(values) >= 3 and all(a < b for a,b in zip(values, list(values)[1:]))


def map_ok(msg):
    return (msg.header.frame_id == 'map' and msg.info.width > 0 and msg.info.height > 0
            and math.isfinite(msg.info.resolution) and msg.info.resolution > 0
            and len(msg.data) == msg.info.width*msg.info.height and any(v >= 0 for v in msg.data))


def run():
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid, Odometry
    from lifecycle_msgs.srv import GetState, ChangeState
    from lifecycle_msgs.msg import State, Transition
    from tf2_ros import Buffer, TransformListener, TransformException

    rclpy.init()
    node = Node('rescue_slam_startup_gate', parameter_overrides=[Parameter('use_sim_time', value=True)])
    samples = {k: deque(maxlen=3) for k in ('clock','scan','odom')}
    last = {'scan': None, 'odom': None, 'map': None}
    arrival = {}
    deadline = time.monotonic() + 100.0
    def record(k, stamp):
        q = samples[k]
        if not q or stamp != q[-1]:
            if q and stamp < q[-1]:
                q.clear()
            q.append(stamp)
            arrival[k] = time.monotonic()
    def clock_cb(m): record('clock', ns(m.clock))
    def scan_cb(m):
        last['scan'] = m
        record('scan', ns(m.header.stamp))
    def odom_cb(m):
        last['odom'] = m
        record('odom', ns(m.header.stamp))
    def map_cb(m):
        last['map'] = m
        arrival['map'] = time.monotonic()
    node.create_subscription(Clock, '/clock', clock_cb, qos_profile_sensor_data)
    node.create_subscription(LaserScan, '/rescue_ugv/scan', scan_cb, qos_profile_sensor_data)
    node.create_subscription(Odometry, '/model/rescue_ugv/odometry', odom_cb, qos_profile_sensor_data)
    node.create_subscription(OccupancyGrid, '/map', map_cb, QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL))
    buf = Buffer(node=node)
    listener = TransformListener(buf, node, spin_thread=False)
    get = node.create_client(GetState, '/slam_toolbox/get_state')
    change = node.create_client(ChangeState, '/slam_toolbox/change_state')
    def tick():
        if not rclpy.ok() or time.monotonic() >= deadline:
            raise RuntimeError('STARTUP_TIMEOUT_OR_SHUTDOWN')
        rclpy.spin_once(node, timeout_sec=0.1)
    def wait_for(check, label, seconds):
        end = min(deadline,time.monotonic()+seconds)
        reason = ''
        next_log = 0.0
        while time.monotonic() < end:
            ok, reason = check()
            if ok:
                print(label, 'OK', reason, flush=True)
                return
            if time.monotonic() >= next_log:
                print(label, 'WAIT', reason, flush=True)
                next_log = time.monotonic()+5
            tick()
        raise RuntimeError(f'{label}_TIMEOUT: {reason}')
    def call(client, request):
        wait_for(lambda: (client.service_is_ready(), client.srv_name), 'SLAM_SERVICE', 12)
        f = client.call_async(request)
        end = min(deadline,time.monotonic()+15)
        while not f.done() and time.monotonic()<end: tick()
        if not f.done():
            raise RuntimeError(f'SERVICE_TIMEOUT {client.srv_name}')
        r = f.result()
        if r is None: raise RuntimeError(f'EMPTY_RESPONSE {client.srv_name}')
        return r
    def state():
        r = call(get, GetState.Request()).current_state
        print('SLAM_STATE', r.id, r.label, flush=True)
        return r.id
    def transition(tid, expected):
        req = ChangeState.Request()
        req.transition.id = tid
        if not call(change, req).success:
            raise RuntimeError(f'SLAM_TRANSITION_REJECTED {tid}')
        if state() != expected:
            raise RuntimeError(f'SLAM_TRANSITION_WRONG_STATE {tid}')
    def sensor_tf_ready():
        for k in ('clock','scan','odom'):
            if not progress(samples[k]) or time.monotonic()-arrival.get(k,0)>3:
                return False, f'{k} not advancing'
        now = samples['clock'][-1]
        for k in ('scan','odom'):
            if not fresh(samples[k][-1],now): return False, f'{k} stale or future'
        s,o = last['scan'],last['odom']
        if o.header.frame_id!='rescue_ugv/odom' or o.child_frame_id!='rescue_ugv/chassis':
            return False, 'odom frame mismatch'
        if not s.header.frame_id or not any(math.isfinite(v) and s.range_min <= v <= s.range_max for v in s.ranges):
            return False, 'invalid scan'
        try:
            tf = buf.lookup_transform('rescue_ugv/odom','rescue_ugv/chassis',Time())
            if not fresh(ns(tf.header.stamp),now): return False,'odom TF stale'
            buf.lookup_transform('rescue_ugv/chassis',s.header.frame_id,Time())
        except TransformException as e:
            return False, str(e)
        return True, f'clock_ns={now} scan_frame={s.header.frame_id}'
    streak = [0,0]
    def map_tf_ready():
        ok,reason = sensor_tf_ready()
        if not ok:
            streak[:]=[0,0]
            return False,reason
        m=last['map']
        if m is None or not map_ok(m):
            streak[:]=[0,0]
            return False,'valid OccupancyGrid not received'
        now=samples['clock'][-1]
        try:
            a=buf.lookup_transform('map','rescue_ugv/odom',Time())
            b=buf.lookup_transform('map','rescue_ugv/chassis',Time())
            if not all(fresh(ns(t.header.stamp),now) for t in (a,b)):
                streak[:]=[0,0]
                return False,'map TF stale or future'
        except TransformException as e:
            streak[:]=[0,0]
            return False,str(e)
        # Require several different clock observations spanning >= 0.3 simulated seconds.
        if not streak[0]: streak[0]=now
        streak[1]=now
        return (streak[1]-streak[0]>=300_000_000,
                f'map={m.info.width}x{m.info.height} clock_ns={now}')
    try:
        wait_for(sensor_tf_ready,'SENSOR_TF_READY',30)
        if state()!=State.PRIMARY_STATE_UNCONFIGURED:
            raise RuntimeError('SLAM_NOT_UNCONFIGURED: unexpected lifecycle owner')
        transition(Transition.TRANSITION_CONFIGURE,State.PRIMARY_STATE_INACTIVE)
        transition(Transition.TRANSITION_ACTIVATE,State.PRIMARY_STATE_ACTIVE)
        wait_for(map_tf_ready,'MAP_TF_READY',45)
        if state()!=State.PRIMARY_STATE_ACTIVE: raise RuntimeError('SLAM_NOT_ACTIVE')
        print('SLAM_STARTUP_READY',flush=True)
        return 0
    except Exception as e:
        print('SLAM_STARTUP_FAILED',type(e).__name__,str(e),flush=True)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def self_test():
    from types import SimpleNamespace as S
    assert ns(S(sec=2,nanosec=123))==2000000123
    assert fresh(2_000_000_000,3_000_000_000)
    assert not fresh(1_000_000_000,4_000_000_000)
    assert not fresh(4_000_000_000,3_000_000_000)
    assert not fresh(0,3_000_000_000)
    assert progress(deque([1,2,3]))
    assert not progress(deque([1,1,2]))
    assert not progress(deque([3,2,1]))
    m=S(header=S(frame_id='map'),info=S(width=2,height=2,resolution=.08),data=[-1,0,100,-1])
    assert map_ok(m)
    m.data=[-1]*4; assert not map_ok(m)
    m.data=[0]; assert not map_ok(m)
    m.data=[0]*4; m.header.frame_id='odom'; assert not map_ok(m)
    print('SLAM_GATE_SELFTEST_OK 12')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test: self_test()
    else: raise SystemExit(run())
