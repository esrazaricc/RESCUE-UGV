#!/usr/bin/env python3
"""Read-only simulation pose audit. No TF broadcaster, action client or velocity publisher.
Gazebo ground truth is used for evaluation only, never as a navigation input.
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

TOPIC='/world/rescue_disaster_30x30_v4/dynamic_pose/info'
BASE='rescue_ugv/chassis'
ODOM='rescue_ugv/odom'

def wrap(a):
    return (a+180)%360-180

def yaw(q):
    x,y,z,w=q
    n=math.sqrt(sum(v*v for v in q))
    if not math.isfinite(n) or abs(n-1)>.02: raise ValueError('invalid quaternion')
    x,y,z,w=(v/n for v in q)
    return math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))

def relative(a,b):
    """Pose b in planar coordinates of pose a; yaw in degrees."""
    t=math.radians(a[3]); x=b[0]-a[0]; y=b[1]-a[1]
    return [math.cos(t)*x+math.sin(t)*y,-math.sin(t)*x+math.cos(t)*y,wrap(b[3]-a[3])]

def error(a,b):
    return {'xy_m':math.hypot(a[0]-b[0],a[1]-b[1]),'yaw_deg':wrap(a[2]-b[2])}

def evaluate(row,base):
    g=relative(base['world'],row['world']); m=relative(base['map'],row['map']); o=relative(base['odom'],row['odom'])
    return {'world_delta':g,'map_delta':m,'odom_delta':o,'map_error':error(m,g),'odom_error':error(o,g)}

def mem_mib():
    return next(int(x.split()[1])/1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))

def get_world():
    raw=subprocess.check_output(['gz','topic','-e','-t',TOPIC,'-n','1','--json-output'],text=True,timeout=6)
    data=json.loads(raw); s=data['header']['stamp']; stamp=int(s['sec'])*10**9+int(s.get('nsec',0))
    if stamp<=0: raise ValueError('invalid timestamp')
    p=next(x for x in data['pose'] if x.get('name')=='rescue_ugv')
    v=p.get('position',{}); q=p['orientation']; pose=[float(v.get(k,0)) for k in 'xyz']+[yaw([float(q.get(k,0)) for k in 'xyzw'])]
    if not all(math.isfinite(v) for v in pose): raise ValueError('invalid pose')
    return stamp,pose

def selftest():
    assert abs(yaw([0,0,math.sqrt(.5),math.sqrt(.5)])-90)<1e-9
    assert wrap(359)==-1
    r=relative([0,0,0,90],[0,2,0,100]); assert abs(r[0]-2)<1e-9 and abs(r[1])<1e-9 and r[2]==10
    base={'world':[-12,-1,.24,0],'map':[0,0,0,0],'odom':[0,0,0,0]}
    row={'world':[-11,-1,.24,30],'map':[1,0,0,10],'odom':[1,0,0,60]}
    e=evaluate(row,base); assert e['map_error']=={'xy_m':0.0,'yaw_deg':-20} and e['odom_error']['yaw_deg']==30
    print('POSE_AUDIT_SELFTEST_OK 4',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true');p.add_argument('--seconds',type=int,default=150);p.add_argument('--out',type=Path,default=Path.home()/'rescue_debug/world_map_calibration/pose_audit.jsonl'); a=p.parse_args();selftest()
    if a.self_test:return 0
    if not 15<=a.seconds<=180:p.error('seconds 15..180')
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from tf2_ros import Buffer,TransformListener,TransformException
    from nav_msgs.msg import Odometry
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true']); node=Node('rescue_pose_audit_v1');buf=Buffer(node=node);listener=TransformListener(buf,node)
    latest=[None,0.]
    def on_odom(m):latest[:]=[m,time.monotonic()]
    sub=node.create_subscription(Odometry,'/model/rescue_ugv/odometry',on_odom,20)
    def pose(frame,stamp):
        t=buf.lookup_transform(frame,BASE,Time(nanoseconds=stamp));p=t.transform.translation;q=t.transform.rotation
        return [p.x,p.y,p.z,yaw([q.x,q.y,q.z,q.w])]
    def stationary():
        m,ts=latest
        if m is None or time.monotonic()-ts>1.7:return False
        v=m.twist.twist
        return math.hypot(v.linear.x,v.linear.y)<=.02 and abs(v.angular.z)<=.03
    def sample(pool,deadline):
        f=pool.submit(get_world)
        while not f.done() and time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.05)
        if not f.done():raise TimeoutError('audit deadline')
        stamp,g=f.result();end=min(deadline,time.monotonic()+4)
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.05)
            try:return {'stamp_ns':stamp,'world':g,'map':pose('map',stamp),'odom':pose(ODOM,stamp),'odom_stationary':stationary(),'available_mib':mem_mib()}
            except TransformException:pass
        raise TimeoutError('exact TF not available')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    rows=[];baseline=None;init=[];status='INCOMPLETE';failures=0;deadline=time.monotonic()+a.seconds
    # Exclusive output prevents accidental overwrite of earlier evidence.
    try:
        with a.out.open('x',encoding='utf-8') as log,ThreadPoolExecutor(max_workers=1) as pool:
            def emit(row):log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
            warm=min(deadline,time.monotonic()+5)
            while time.monotonic()<warm:rclpy.spin_once(node,timeout_sec=.05)
            while time.monotonic()<deadline and rclpy.ok():
                if mem_mib()<2000:status='LOW_RAM_STOP_SESSION';print(status,flush=True);break
                try:row=sample(pool,deadline)
                except (ValueError,KeyError,StopIteration,TimeoutError,subprocess.SubprocessError) as exc:
                    failures+=1;print('POSE_SAMPLE_REJECT',type(exc).__name__,str(exc),flush=True)
                    if failures>=5:status='SAMPLE_FAILURE_LIMIT';break
                    continue
                if rows and row['stamp_ns']<=rows[-1]['stamp_ns']:continue
                if baseline is None:
                    if not row['odom_stationary']:init.clear();continue
                    # New session starts at known SDF pose; do not silently anchor a moved robot.
                    if math.hypot(row['world'][0]+12.77,row['world'][1]+1.19)>.15 or abs(wrap(row['world'][3]))>5 or math.hypot(*row['map'][:2])>.15 or abs(wrap(row['map'][3]))>5 or math.hypot(*row['odom'][:2])>.15 or abs(wrap(row['odom'][3]))>5:
                        emit({'event':'BASELINE_REJECTED',**row});status='BASELINE_REJECTED';print(status,json.dumps(row),flush=True);break
                    if init and (math.hypot(*relative(init[0]['world'],row['world'])[:2])>.02 or abs(relative(init[0]['world'],row['world'])[2])>1):init.clear()
                    init.append(row);emit({'event':'baseline_sample',**row});rows.append(row)
                    if len(init)>=5:baseline=init[0];print('POSE_BASELINE_OK 5',flush=True);emit({'event':'baseline_ready','reference':baseline})
                else:
                    row.update(evaluate(row,baseline));rows.append(row);emit({'event':'pose',**row})
                    print('POSE_AUDIT',json.dumps({'stamp_ns':row['stamp_ns'],'world_delta':row['world_delta'],'map_error':row['map_error'],'odom_error':row['odom_error'],'available_mib':round(row['available_mib'])}),flush=True)
                end=min(deadline,time.monotonic()+.35)
                while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
            if status=='INCOMPLETE' and baseline is not None:status='AUDIT_COMPLETE'
            valid=[r for r in rows if 'map_error' in r]
            summary={'event':'summary','status':status,'baseline_ok':baseline is not None,'samples':len(valid),'failures':failures,'motion_authorized':False,'registration_validated':False,'max_world_translation_m':max((math.hypot(*r['world_delta'][:2]) for r in valid),default=0),'max_world_rotation_deg':max((abs(r['world_delta'][2]) for r in valid),default=0),'max_map_yaw_error_deg':max((abs(r['map_error']['yaw_deg']) for r in valid),default=None),'max_odom_yaw_error_deg':max((abs(r['odom_error']['yaw_deg']) for r in valid),default=None),'last':valid[-1] if valid else None}
            emit(summary);print('POSE_AUDIT_RESULT',json.dumps(summary),flush=True)
    except KeyboardInterrupt:print('POSE_AUDIT_INTERRUPTED; partial JSONL retained',flush=True);return 2
    finally:node.destroy_node();rclpy.shutdown()
    return 0 if status=='AUDIT_COMPLETE' else 2

if __name__=='__main__':raise SystemExit(main())
