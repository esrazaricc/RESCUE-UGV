#!/usr/bin/env python3
"""Single bounded simulation frontier demo. Never publishes motor commands."""
import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from zipfile import ZipFile


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def capture(out, work):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.time import Time
    from rosgraph_msgs.msg import Clock
    from nav_msgs.msg import OccupancyGrid, Odometry
    from geometry_msgs.msg import Twist
    from tf2_ros import Buffer, TransformListener
    sys.path.insert(0, str(work / 'rescue_global_final'))
    from frontier_selector import mission_report
    from staging_heading_policy import arrival_heading
    def ns(s):
        return int(s.sec) * 10**9 + int(s.nanosec)
    def xyz(v):
        return [v.x, v.y, v.z]
    def quat(q):
        return [q.x, q.y, q.z, q.w]
    def stationary(t, lin, ang):
        v, w = xyz(t.linear), xyz(t.angular)
        return all(math.isfinite(x) for x in v+w) and math.hypot(*v) <= lin and math.hypot(*w) <= ang
    rclpy.init()
    node = Node('rescue_demo_capture_' + uuid.uuid4().hex[:8])
    msgs, rx, motor, clock_samples, odom_samples = {}, {}, [], [], []
    measured = False
    def cb(key, msg):
        now = time.monotonic()
        msgs[key], rx[key] = msg, now
        if measured and key == 'clock':
            clock_samples.append((now, ns(msg.clock)))
        if measured and key == 'odom':
            odom_samples.append((now, stationary(msg.twist.twist, .01, .02)))
    def motor_cb(msg, info):
        if measured:
            source = info.get('source_timestamp', 0) if isinstance(info, dict) else getattr(info, 'source_timestamp', 0)
            motor.append((time.monotonic(), int(source or 0), stationary(msg, 1e-6, 1e-6)))
    subs = []
    for key, typ, topic in [('clock', Clock, '/clock'), ('map', OccupancyGrid, '/map'), ('odom', Odometry, '/model/rescue_ugv/odometry')]:
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE if key == 'map' else ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL if key == 'map' else DurabilityPolicy.VOLATILE)
        subs.append(node.create_subscription(typ, topic, lambda m, k=key: cb(k,m), qos))
    topic = '/model/rescue_ugv/cmd_vel'
    subs.append(node.create_subscription(Twist, topic, motor_cb, QoSProfile(depth=32,reliability=ReliabilityPolicy.RELIABLE)))
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    try:
        print('DEMO_WARMUP', flush=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5:
            rclpy.spin_once(node, timeout_sec=.05)
        measured = True
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8:
            rclpy.spin_once(node, timeout_sec=.05)
        end = time.monotonic()
        measured = False
        require(len(motor) >= 2 and all(m[2] for m in motor), 'MOTOR_NOT_VERIFIED_ZERO')
        gaps = [b[0]-a[0] for a,b in zip(motor,motor[1:])]
        source_gaps = [(b[1]-a[1])/1e9 for a,b in zip(motor,motor[1:])]
        require(all(m[1]>0 for m in motor), 'MOTOR_SOURCE_STAMP_MISSING')
        require(0 <= min(source_gaps) and max(source_gaps) <= .75, 'MOTOR_SOURCE_GAP')
        require(max(gaps+[motor[0][0]-t0,end-motor[-1][0]]) <= .75, 'MOTOR_OBSERVER_GAP')
        require([p.node_name for p in node.get_publishers_info_by_topic(topic)] == ['rescue_safety_watchdog_v2'], 'MOTOR_GRAPH')
        require([p.node_name for p in node.get_publishers_info_by_topic('/rescue_ugv/cmd_vel_request')] == ['rescue_nav2_watchdog_bridge'], 'REQUEST_GRAPH')
        require(node.count_publishers('/clock') == 1, 'CLOCK_GRAPH')
        require(len(clock_samples)>=2 and clock_samples[-1][1]>clock_samples[0][1] and all(b[1]>=a[1] for a,b in zip(clock_samples,clock_samples[1:])), 'CLOCK_NOT_ADVANCING')
        require(max([b[0]-a[0] for a,b in zip(clock_samples,clock_samples[1:])]+[clock_samples[0][0]-t0,end-clock_samples[-1][0]]) <= 1., 'CLOCK_GAP')
        require(len(odom_samples)>=2 and all(v for _,v in odom_samples) and end-odom_samples[-1][0]<=.75, 'ODOM_NOT_STATIONARY')
        require(all(k in msgs for k in ('clock','map','odom')), 'MISSING_STREAM')
        clock = ns(msgs['clock'].clock)
        m = msgs['map']
        require(m.header.frame_id=='map' and -.2 <= (clock-ns(m.header.stamp))/1e9 <=5 and end-rx['map']<=5, 'STALE_MAP')
        require(-.2 <= (clock-ns(msgs['odom'].header.stamp))/1e9 <= .75, 'STALE_ODOM')
        tf = buffer.lookup_transform('map','rescue_ugv/chassis',Time())
        require(-.2 <= (clock-ns(tf.header.stamp))/1e9 <=2.5 and ns(tf.header.stamp)>0, 'STALE_TF')
        pos, q = xyz(tf.transform.translation), quat(tf.transform.rotation)
        pose = [*pos[:2], float(Rotation.from_quat(q).as_euler('xyz')[2])]
        res = float(m.info.resolution)
        grid = np.asarray(m.data, dtype=np.int16).reshape(m.info.height,m.info.width)
        org, oq = xyz(m.info.origin.position), quat(m.info.origin.orientation)
        rot = Rotation.from_quat(oq).as_matrix()[:2,:2]
        meta = dict(frame_id='map', map_chassis_xyz=pos, map_chassis_quat=q, receipt_clock_ns=clock)
        archive = io.BytesIO()
        np.savez_compressed(archive,grid=grid,resolution=res,origin_xyz=org,origin_quaternion=oq)
        with ZipFile(out/'SNAPSHOT.zip','w') as z:
            z.writestr('MAP_REPORT.json',json.dumps(meta,allow_nan=False))
            z.writestr('SLAM_MAP.npz',archive.getvalue())
        health = dict(motor_samples=len(motor), motor_max_gap_s=max(gaps), motor_max_source_gap_s=max(source_gaps), clock_ns=clock, pose=pose, motion_authorized=False)
        (out/'CAPTURE_HEALTH.json').write_text(json.dumps(health,indent=2,allow_nan=False))
        print('DEMO_CAPTURE_PASS',json.dumps(health),flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    report = mission_report(grid,res,org[:2],rot,pose,[])
    options=[]
    for alt in report.get('alternatives',[]):
        prefix=alt.get('staging_prefix')
        if not prefix or not prefix.get('offline_stop_region',{}).get('verified'):
            continue
        p=prefix['pose']
        route=[pose[:2]]
        for point in alt['route_hint']:
            route.append(point[:2])
            if list(point)==list(p):
                break
        else:
            continue
        try:
            yaw=arrival_heading(route)
        except (ValueError,RuntimeError):
            continue
        options.append((float(prefix['length_m']),[float(p[0]),float(p[1]),float(yaw)]))
    require(options,'NO_VERIFIED_FRONTIER')
    return [goal for _,goal in sorted(options,key=lambda x:x[0])][:3]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-sim',action='store_true')
    parser.add_argument('--work',type=Path,default=Path.home()/'rescue_supervisor_integration_202439')
    args=parser.parse_args()
    work=args.work
    nav=work/'rescue_global_final/supervisor_nav/supervisor_nav.py'
    require(nav.is_file() and (work/'rescue_nav2_otonom_arama.py').is_file(),'SUPERVISOR_STACK_MISSING')
    out=Path.home()/'fusion_v3_dev/gazebo_demo_runs'/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    print('REPORT_DIR',out,flush=True)
    sys.path.insert(0,str(work/'rescue_global_final'))
    goals=capture(out,work)
    from staging_heading_policy import arrival_heading
    stamp=uuid.uuid4().hex[:12]
    state=Path.home()/'.rescue_nav_tasks'
    def invoke(operation,goal,ident):
        task='demo-'+stamp+'-'+ident
        req=out/(ident+'_REQUEST.json')
        req.write_text(json.dumps(dict(task_id=task,frame='map',goal=goal),allow_nan=False))
        cmd=[sys.executable,str(nav),'--state-dir',str(state),operation,'--request',str(req),'--snapshot',str(out/'SNAPSHOT.zip'),'--stack',str(work)]
        if operation=='start':
            cmd.append('--execute-sim')
            print('DEMO_EXECUTION_TASK',task,flush=True)
            print('CANCEL:',sys.executable,nav,'--state-dir',state,'cancel',task,flush=True)
        print(operation.upper(),goal,flush=True)
        with (out/(ident+'_RESULT.json')).open('w') as f:
            result=subprocess.run(cmd,stdout=f)
        report=json.loads((out/(ident+'_RESULT.json')).read_text())
        print('SUPERVISOR_RESULT',report.get('status'),report.get('reason',''),flush=True)
        return result.returncode,report
    accepted=None
    for i,goal in enumerate(goals):
        rc,r=invoke('plan',goal,f'p{i}')
        if rc==0 and r.get('status')=='PLAN_ONLY_PASSED':
            accepted=goal
            break
        if 'REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE' in r.get('reason',''):
            points=r.get('checks',[{}])[-1].get('validation',{}).get('path_xy_m',[])
            if len(points)>=4:
                goal=[*goal[:2],float(arrival_heading(points[1:-1]))]
                rc,r=invoke('plan',goal,f'p{i}yaw')
                if rc==0 and r.get('status')=='PLAN_ONLY_PASSED':
                    accepted=goal
                    break
        if any(x in r.get('reason','') for x in ('LIVE_MAP_DIFFERS','SIM_CLOCK','TF_STALE','NOT_IDLE','SENSORS_OR_NAVIGATION')):
            break
    require(accepted is not None,'NO_LIVE_PLAN_PASSED')
    print('DEMO_PLAN_PASS',accepted,flush=True)
    if args.execute_sim:
        # Supervisor repeats its own full live validation before dispatch.
        rc,r=invoke('start',accepted,'run')
        print('DEMO_REACHED_AND_STOPPED' if rc==0 and r.get('status')=='REACHED_AND_STOPPED' else 'DEMO_NOT_COMPLETED',flush=True)
        return 0 if rc==0 and r.get('status')=='REACHED_AND_STOPPED' else 2
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except (RuntimeError,ValueError,OSError,KeyError) as e:
        print('DEMO_BLOCKED',str(e),file=sys.stderr,flush=True)
        sys.exit(2)
