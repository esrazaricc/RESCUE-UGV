#!/usr/bin/env python3
"""Read-only simulation pose audit. No TF broadcaster, action client or velocity publisher.
Gazebo ground truth is used for evaluation only, never as a navigation input.
"""
import argparse
import json
import math
import subprocess
import time
import os
import signal
import sys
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

def parse_pose_json(raw):
    # gz topic -n 1 can occasionally emit multiple complete JSON objects.
    decoder=json.JSONDecoder(); pos=0; records=[]
    while pos<len(raw):
        while pos<len(raw) and raw[pos].isspace():pos+=1
        if pos==len(raw):break
        obj,pos=decoder.raw_decode(raw,pos)
        if not isinstance(obj,dict):raise ValueError('not a pose object')
        records.append(obj)
    if not records:raise ValueError('empty pose stream')
    def stamp(obj):
        s=obj['header']['stamp'];return int(s['sec'])*10**9+int(s.get('nsec',0))
    return max(records,key=stamp)

def get_world():
    raw=subprocess.check_output(['gz','topic','-e','-t',TOPIC,'-n','1','--json-output'],text=True,timeout=6)
    data=parse_pose_json(raw); s=data['header']['stamp']; stamp=int(s['sec'])*10**9+int(s.get('nsec',0))
    if stamp<=0: raise ValueError('invalid timestamp')
    p=next(x for x in data['pose'] if x.get('name')=='rescue_ugv')
    v=p.get('position',{}); q=p['orientation']; pose=[float(v.get(k,0)) for k in 'xyz']+[yaw([float(q.get(k,0)) for k in 'xyzw'])]
    if not all(math.isfinite(v) for v in pose): raise ValueError('invalid pose')
    return stamp,pose

def classify_nav_report(report):
    """Separate goal arrival from candidate-triggered verified cancellation."""
    if (report.get('odometry_stopped_verified') is not True
            or report.get('cancel_terminal_verified') is not True
            or report.get('goal_acceptance_unresolved')
            or report.get('error')):
        raise RuntimeError('NAV_NOT_SUCCESSFULLY_STOPPED')
    if report.get('status') == 'NAV2_SUCCEEDED' and report.get('final_action_status') == 4:
        return 'GOAL_REACHED'
    if report.get('status') == 'CANDIDATE_DURING_MOTION' and report.get('final_action_status') == 5:
        return 'CANDIDATE_STOPPED'
    raise RuntimeError('NAV_OUTCOME_NOT_ACCEPTED')


def outcome_selftest():
    base = {'odometry_stopped_verified':True, 'cancel_terminal_verified':True}
    reached = dict(base, status='NAV2_SUCCEEDED', final_action_status=4)
    stopped = dict(base, status='CANDIDATE_DURING_MOTION', final_action_status=5)
    assert classify_nav_report(reached) == 'GOAL_REACHED'
    assert classify_nav_report(stopped) == 'CANDIDATE_STOPPED'
    for bad in (dict(stopped, odometry_stopped_verified=False),
                dict(stopped, cancel_terminal_verified=False),
                dict(stopped, final_action_status=6),
                dict(stopped, final_action_status=4),
                dict(stopped, goal_acceptance_unresolved=True),
                dict(stopped, error='failed'),
                dict(reached, status='GOAL_TIMEOUT'),
                dict(reached, final_action_status=5),
                {'status':'CANDIDATE_DURING_MOTION'}):
        try:classify_nav_report(bad)
        except RuntimeError:pass
        else:raise AssertionError('unsafe outcome accepted')
    print('NAV_OUTCOME_SELFTEST_OK 11',flush=True)


def selftest():
    assert abs(yaw([0,0,math.sqrt(.5),math.sqrt(.5)])-90)<1e-9
    assert wrap(359)==-1
    r=relative([0,0,0,90],[0,2,0,100]); assert abs(r[0]-2)<1e-9 and abs(r[1])<1e-9 and r[2]==10
    base={'world':[-12,-1,.24,0],'map':[0,0,0,0],'odom':[0,0,0,0]}
    row={'world':[-11,-1,.24,30],'map':[1,0,0,10],'odom':[1,0,0,60]}
    e=evaluate(row,base); assert e['map_error']=={'xy_m':0.0,'yaw_deg':-20} and e['odom_error']['yaw_deg']==30
    a={'header':{'stamp':{'sec':'1','nsec':0}}}; b={'header':{'stamp':{'sec':'2','nsec':0}}}
    assert parse_pose_json(json.dumps(a)+'\n'+json.dumps(b))==b
    assert parse_pose_json(json.dumps(a))==a
    try:parse_pose_json(json.dumps(a)+'\n{');raise AssertionError('partial JSON accepted')
    except json.JSONDecodeError:pass
    print('POSE_AUDIT_SELFTEST_OK 7',flush=True)
    outcome_selftest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true');p.add_argument('--seconds',type=int,default=150);p.add_argument('--out',type=Path,default=Path.home()/'rescue_debug/world_map_calibration/pose_audit.jsonl'); p.add_argument('--finish-file',type=Path); a=p.parse_args();selftest()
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
                if a.finish_file and a.finish_file.exists():break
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

def paired_run():
    root=Path.home()/'fusion_v3_dev'
    search=root/'rescue_v4_search_calib_alt.py'
    if not search.is_file():raise FileNotFoundError(search)
    if mem_mib()<2300:raise RuntimeError('LOW_RAM_BEFORE_PAIR')
    out=Path.home()/'rescue_debug/world_map_calibration'/time.strftime('paired_alt_v2_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    finish=out/'finish.flag'; audit_log=out/'audit.log'; nav_log=out/'nav.log'; data=out/'pose_audit.jsonl'
    env=dict(os.environ,RESCUE_SIM_ROUTE_V63='0',RESCUE_SIM_ESCAPE_V64='0')
    # Both children inherit ROS/DDS environment. System Python is used for audit.
    audit=None; nav=None; result='INCOMPLETE'; report_path=None
    def contents(p):return p.read_text(errors='replace') if p.exists() else ''
    def interrupt(proc):
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                print('STOP_SESSION_REQUIRED: navigation or audit process did not exit',flush=True)
                return False
        return True
    try:
        with audit_log.open('w') as af, nav_log.open('w') as nf:
            audit=subprocess.Popen(['/usr/bin/python3','-u',str(Path(__file__).resolve()),'--seconds','180','--out',str(data),'--finish-file',str(finish)],stdout=af,stderr=subprocess.STDOUT,cwd=root,env=env)
            print('PAIR_DIR',out,flush=True)
            deadline=time.monotonic()+35
            while time.monotonic()<deadline:
                txt=contents(audit_log)
                if audit.poll() is not None or mem_mib()<2300:raise RuntimeError('AUDIT_NOT_READY_OR_LOW_RAM')
                if 'POSE_BASELINE_OK 5' in txt and 'POSE_AUDIT {' in txt:break
                time.sleep(.2)
            else:raise RuntimeError('AUDIT_BASELINE_TIMEOUT')
            if audit.poll() is not None:raise RuntimeError('AUDIT_EXITED_BEFORE_NAV')
            print('PAIR_BASELINE_READY: starting existing single-goal navigation',flush=True)
            nav=subprocess.Popen([sys.executable,'-u',str(search),'--execute-sim','--goal-seconds','75'],stdout=nf,stderr=subprocess.STDOUT,cwd=root,env=env)
            pos=0; deadline=time.monotonic()+155
            while nav.poll() is None:
                text=contents(nav_log)
                if len(text)>pos:
                    for line in text[pos:].splitlines():
                        if not line.startswith('LIVE_V4 '):print(line,flush=True)
                    pos=len(text)
                if audit.poll() is not None or mem_mib()<2000 or time.monotonic()>deadline:
                    raise RuntimeError('AUDIT_EXIT_OR_LOW_RAM_OR_PAIR_DEADLINE')
                time.sleep(.25)
            print('NAV_EXIT',nav.returncode,flush=True)
            for line in contents(nav_log).splitlines():
                if line.startswith('SEARCH_ONCE_RESULT '):
                    print(line,flush=True); report_path=Path(line.split(' REPORT_DIR ',1)[1])/'REPORT.json'
            if nav.returncode!=0 or report_path is None or not report_path.is_file():raise RuntimeError('NAV_FAILED_OR_REPORT_MISSING')
            r=json.loads(report_path.read_text())
            outcome=classify_nav_report(r)
            print('NAV_VERIFIED_OUTCOME',outcome,flush=True)
            if 'STOP_SESSION_REQUIRED' in contents(nav_log):raise RuntimeError('UNRESOLVED_NAV_STATUS')
            # Capture settled pose after action completion, but do not wait out the full audit.
            end=time.monotonic()+5
            while time.monotonic()<end:
                if audit.poll() is not None or mem_mib()<2000:raise RuntimeError('AUDIT_ENDED_BEFORE_POST_STOP')
                time.sleep(.2)
            finish.touch(); audit.wait(timeout=15)
            records=[json.loads(l) for l in data.read_text().splitlines()]
            poses=[r for r in records if r.get('event')=='pose']; summaries=[r for r in records if r.get('event')=='summary']
            if len(summaries)!=1 or audit.returncode!=0 or not poses:raise RuntimeError('AUDIT_SUMMARY_MISSING')
            summary=summaries[0];print('POSE_AUDIT_RESULT',json.dumps(summary),flush=True)
            # The search log provides the exact image time interval of the task.
            stamps=[json.loads(l[len('LIVE_V4 '):])['stamp_ns'] for l in contents(nav_log).splitlines() if l.startswith('LIVE_V4 ')]
            if not stamps:raise RuntimeError('NAV_SAMPLE_STAMPS_MISSING')
            a0,a1=poses[0]['stamp_ns'],poses[-1]['stamp_ns'];n0,n1=min(stamps),max(stamps)
            moving=summary['max_world_translation_m']>.10 or summary['max_world_rotation_deg']>5
            overlap={'audit_first_ns':a0,'audit_last_ns':a1,'nav_first_ns':n0,'nav_last_ns':n1,'covers_nav_observations':a0<=n0 and a1>=n1,'motion_observed':moving,'nav_report':str(report_path)}
            (out/'overlap.json').write_text(json.dumps(overlap,indent=2)+'\n')
            print('PAIR_OVERLAP',json.dumps(overlap),flush=True)
            if not overlap['covers_nav_observations'] or not moving:raise RuntimeError('INSUFFICIENT_MOTION_COVERAGE')
            if summary.get('status')!='AUDIT_COMPLETE' or summary.get('baseline_ok') is not True:
                raise RuntimeError('AUDIT_STATUS_NOT_VALID')
            post=[p for p in poses if p['stamp_ns']>n1]
            if len(post)<3 or not all(p.get('odom_stationary') is True for p in post[-3:]):
                raise RuntimeError('POST_STOP_POSE_COVERAGE_INSUFFICIENT')
            tail=post[-3:]
            drift=max(math.hypot(*relative(tail[0]['world'],p['world'])[:2]) for p in tail)
            turn=max(abs(relative(tail[0]['world'],p['world'])[2]) for p in tail)
            if drift>.02 or turn>1:raise RuntimeError('POST_STOP_WORLD_DRIFT')
            outcome_report={'navigation_outcome':outcome,'nav_status':r['status'],
                            'final_action_status':r['final_action_status'],
                            'post_stop_candidate':r.get('post_stop_thermal_candidate'),
                            'post_stop_pose_samples':len(post),'last_three_world_drift_m':drift,
                            'last_three_world_turn_deg':turn,'goal_reached':outcome=='GOAL_REACHED',
                            'full_route_calibration_validated':False,'registration_validated':False,
                            'motion_authorized':False}
            (out/'outcome.json').write_text(json.dumps(outcome_report,indent=2)+'\n')
            print('PAIR_OUTCOME',json.dumps(outcome_report),flush=True)
            result='PAIR_COMPLETE' if outcome=='GOAL_REACHED' else 'PAIR_CANDIDATE_STOP_COMPLETE'
    except (Exception,KeyboardInterrupt) as exc:
        print('PAIR_ERROR',type(exc).__name__,str(exc),flush=True)
    finally:
        nav_ok=interrupt(nav)
        finish.touch(exist_ok=True)
        if audit is not None and audit.poll() is None:
            try:audit.wait(timeout=10)
            except subprocess.TimeoutExpired:interrupt(audit)
        if not nav_ok or result not in ('PAIR_COMPLETE','PAIR_CANDIDATE_STOP_COMPLETE'):print('STOP_SESSION_REQUIRED: check navigation report and close simulation using rescue_durdur.sh',flush=True)
        print('PAIR_RESULT',result,'DIR',out,flush=True)
    return 0 if result in ('PAIR_COMPLETE','PAIR_CANDIDATE_STOP_COMPLETE') else 2

if __name__=='__main__':
    raise SystemExit(paired_run() if sys.argv[1:]==['--paired-run'] else main())
