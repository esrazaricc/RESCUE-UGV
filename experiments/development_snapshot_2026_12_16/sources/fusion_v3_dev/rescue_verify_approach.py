#!/usr/bin/env python3
"""Gazebo-only active multi-view verification. Existing Nav2/Watchdog safety unchanged."""
import argparse, json, math, os, signal, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rescue_verify_plan_approach as vp
from rescue_mission_plan import read, write, require
BASE=Path(__file__).resolve().parent

def save(path,r):
    tmp=path.with_suffix('.tmp');write(tmp,r);tmp.replace(path)

def mem():return next(int(l.split()[1])/1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
def angle(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))

def reference(r):
    require(r.get('status') in ('CANDIDATE_DURING_MOTION','NAV2_SUCCEEDED','CANDIDATE_BEFORE_MOTION'),'NOT_CANDIDATE_REFERENCE')
    if r['status']=='CANDIDATE_BEFORE_MOTION':
        require(r.get('initial_idle_verified') is True,'BEFORE_MOTION_REFERENCE_NOT_VERIFIED')
    else:require(r.get('cancel_terminal_verified') is True and r.get('odometry_stopped_verified') is True and r.get('final_action_status') in (4,5,6),'STOP_SESSION_REQUIRED: previous goal unresolved')
    pose=r.get('final_pose'); require(pose is not None and len(pose)==3 and np.isfinite(pose).all(),'REFERENCE_POSE_MISSING')
    stamps=[int(s['stamp_ns']) for s in r.get('samples',[])];require(stamps and min(stamps)>0,'REFERENCE_STAMPS_MISSING')
    return pose,max(stamps)

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--mission-report',type=Path);g.add_argument('--reference-nav',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--same-session',action='store_true');ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--max-views',type=int,choices=(1,2,3),default=3);a=ap.parse_args()
    require(a.same_session and a.execute_sim,'EXPLICIT_SAME_SIM_SESSION_REQUIRED')
    os.environ['RESCUE_SIM_ROUTE_V63']='0';os.environ['RESCUE_SIM_ESCAPE_V64']='0'
    ref=a.reference_nav if a.reference_nav else Path(read(a.mission_report)['candidate_nav_report']);anchor,refstamp=reference(read(ref));require(mem()>=2600,'LOW_RAM_BEFORE_VERIFY')
    out=a.out or BASE/'active_approach_runs'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    report=dict(status='STARTED',reference_nav=str(ref),sensor_confirmed_count=0,views=[],confirmed_track=None,registration_validated=False,localization_validated=False,ground_truth_confirmed=False,motion_authorized_by_perception=False,limitations=['Simulation only; no SDF or OBJ','Arzu multi-observation confirmation is sensor evidence, not ground truth','Map center provisional; no exact path tracking guarantee','Existing safety thresholds unchanged','One candidate verification per run','Long-range approach limited to 2 m per segment; 2-D sight ray is advisory at long range, live target-loss guard remains active'])
    save(out/'VERIFY_REPORT.json',report);print('VERIFY_DIR',out,flush=True)
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.time import Time
    from action_msgs.msg import GoalStatusArray
    from nav2_msgs.action import NavigateToPose
    sys.path.insert(0,str(Path.home()/'rescue_ugv'));import rescue_nav2_otonom_arama as search
    node=executor=thread=proc=log=handle=future=pending=None;active=[];feedpath=out/'LIVE_TRACK.json';last_confirmed=None
    def idle():
        d,st=node.snapshot();v=d.get('odom');
        if v is None or time.monotonic()-st.get('odom',0)>1.7:return False
        z=v.twist.twist; vals=(z.linear.x,z.linear.y,z.angular.z)
        return all(math.isfinite(x) for x in vals) and math.hypot(*vals[:2])<=.02 and abs(vals[2])<=.03
    def health():return node.ready() and node.graph_ok() and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2'] and mem()>=1800
    def wait_idle(seconds=6):
        deadline=time.monotonic()+seconds; since=None
        while time.monotonic()<deadline and rclpy.ok():
            if idle() and not active:
                if since is None:since=time.monotonic()
                if time.monotonic()-since>=.5:return True
            else:since=None
            time.sleep(.1)
        return False
    def status(m):active[:]=[s.status for s in m.status_list if s.status in (1,2,3)]
    def feed():
        require(proc is not None and proc.poll() is None,'OBSERVER_EXITED')
        if not feedpath.exists():return None
        f=read(feedpath);age=time.monotonic()-f['received_monotonic'];now=node.get_clock().now().nanoseconds
        if not 0<=age<=2.5 or not 0<=now-int(f['stamp_ns'])<=2_500_000_000:return None
        if f['stamp_ns']<=refstamp:return None
        return f
    def map_center(t,f):
        stamp=Time(nanoseconds=int(f['stamp_ns']),clock_type=node.get_clock().clock_type)
        tf=node.buffer.lookup_transform('map','rescue_ugv/odom',stamp);p=tf.transform.translation;q=tf.transform.rotation
        return Rotation.from_quat([q.x,q.y,q.z,q.w]).apply(t['position']['estimated_center']['odom']['xyz_m'])+np.array([p.x,p.y,p.z])
    def get_positive(seconds=20):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            require(health(),'SENSOR_GRAPH_OR_RAM_LOSS');f=feed()
            if f:
                ts=vp.current_targets(f)
                if len(ts)>1:raise RuntimeError('MULTIPLE_VISIBLE_TARGETS_AMBIGUOUS')
                if ts:
                    try:return f,ts[0],map_center(ts[0],f)
                    except Exception:pass
            time.sleep(.1)
        raise RuntimeError('NO_FRESH_RGB_THERMAL_DEPTH_TRACK')
    def cancel_stop():
        nonlocal handle,future,pending
        if pending is not None:
            require(search.await_future(pending,8),'STOP_SESSION_REQUIRED: acceptance unresolved');handle=pending.result();pending=None
            if handle is None or not handle.accepted:handle=None
        if handle is not None:
            if future is None:future=handle.get_result_async()
            if not future.done():
                c=handle.cancel_goal_async();search.await_future(c,6)
            require(search.await_future(future,8) and future.result() is not None and int(future.result().status) in (4,5,6),'STOP_SESSION_REQUIRED: action terminal unresolved')
            code=int(future.result().status);handle=future=None
        else:code=None
        require(wait_idle(),'STOP_SESSION_REQUIRED: odometry/action idle not verified')
        return code
    try:
        rclpy.init();node=search.SearchNode();q=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL);sub=node.create_subscription(GoalStatusArray,'/navigate_to_pose/_action/status',status,q)
        executor=SingleThreadedExecutor();executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
        end=time.monotonic()+30
        while time.monotonic()<end:
            if health():
                try:pose=node.pose();break
                except Exception:pass
            time.sleep(.2)
        else:raise RuntimeError('INITIAL_GRAPH_TF_TIMEOUT')
        require(node.get_clock().now().nanoseconds>=refstamp and vp.distance(pose,anchor)<=.25 and angle(pose[2],anchor[2])<=math.radians(10),'REFERENCE_SESSION_OR_POSE_CHANGED');require(wait_idle(),'ROBOT_NOT_IDLE')
        require(node.plan.wait_for_server(timeout_sec=5) and node.nav.wait_for_server(timeout_sec=5),'NAV2_UNAVAILABLE')
        log=(out/'OBSERVER.log').open('w');proc=subprocess.Popen([sys.executable,'-u',str(BASE/'rescue_verify_observer.py'),'--out',str(out/'observer'),'--live-feed',str(feedpath),'--frames','1200','--timeout','240'],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        f,t,target=get_positive(35);tid=t['target_id'];odom_anchor=np.array(t['position']['estimated_center']['odom']['xyz_m']);target=target[:2];visited=[pose[:2]];report['initial_track']=t;report['initial_map_xy_m']=target.tolist();save(out/'VERIFY_REPORT.json',report)
        print('VERIFY_TRACK',json.dumps(dict(id=tid,map_xy_m=target.tolist(),distance_m=vp.distance(pose,target))),flush=True)
        def same(f):
            ts=vp.current_targets(f);other=[x for x in ts if x['target_id']!=tid]
            require(not other,'NEW_TARGET_DURING_VERIFICATION')
            matches=[x for x in ts if x['target_id']==tid];
            if not matches:return None
            x=matches[0];require(vp.distance(x['position']['estimated_center']['odom']['xyz_m'],odom_anchor)<=.75,'TRACK_ASSOCIATION_CHANGED')
            try:mp=map_center(x,f)
            except Exception:return None
            require(vp.distance(mp,target)<=.40,'TARGET_MAP_DRIFT');return x
        def store_confirm(t,f):
            nonlocal last_confirmed
            last_confirmed=(t,f);return True
        for i in range(a.max_views):
            require(health() and wait_idle(),'PRE_VIEW_GUARD');f,t0,_=get_positive(12);t=same(f);require(t is not None,'ORIGINAL_TRACK_LOST')
            if vp.confirmed(t,f):store_confirm(t,f);break
            pose=node.pose();g=node.snapshot()[0]['map'];info=g.info;origin=[info.origin.position.x,info.origin.position.y];theta=search.yaw_of(info.origin.orientation);rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
            grid=np.asarray(g.data,dtype=np.int16).reshape(info.height,info.width);np.savez_compressed(out/f'VIEW_GRID_{i+1:02d}.npz',grid=grid,resolution=float(info.resolution),origin=origin,rotation=rot,pose=pose,target=target);diag={};goals=vp.viewpoints(grid,float(info.resolution),origin,rot,pose,target,visited,diagnostic=diag);report.setdefault('planning_diagnostics',[]).append(diag);save(out/'VERIFY_REPORT.json',report);print('VERIFY_PLAN_DIAGNOSTIC',json.dumps(diag),flush=True);print('VERIFY_VIEWPOINTS',len(goals),flush=True)
            if not goals:report['status']='NO_SAFE_VERIFICATION_VIEW';break
            minimum=vp.stage_minimum(vp.distance(pose,target));original=search.validate_full_route;choice=None
            def validate(n,p,c):
                pts=[n.pose()[:2]]+[(s.pose.position.x,s.pose.position.y) for s in p.poses]+[(c['x'],c['y'])]
                if not vp.route_standoff(pts,target,minimum):return False,{'reason':'VICTIM_STANDOFF_ROUTE_REJECTED'}
                return original(n,p,c)
            search.validate_full_route=validate
            try:
                for c in goals:
                    require(health() and idle() and not active,'VIEW_PREFLIGHT_GUARD');ok,why=search.preflight_path(node,c)
                    if ok:choice=c;break
            finally:search.validate_full_route=original
            if choice is None:report['status']='NO_NAV2_VERIFIED_VIEW';break
            require(health() and idle() and not active,'FINAL_VIEW_GUARD');f=feed();require(f is not None and same(f) is not None,'FRESH_TARGET_LOST_BEFORE_GOAL');require(vp.distance(node.pose(),pose)<=.10,'POSE_CHANGED_DURING_PLAN')
            goal=NavigateToPose.Goal();goal.pose=search.make_goal(node,choice['x'],choice['y'],choice['yaw']);entry=dict(goal=choice,minimum_target_distance_m=minimum);report['views'].append(entry);save(out/'VERIFY_REPORT.json',report);print('VERIFY_VIEW_GOAL',json.dumps(choice),flush=True)
            pending=node.nav.send_goal_async(goal);require(search.await_future(pending,8),'STOP_SESSION_REQUIRED: acceptance timeout');handle=pending.result();pending=None
            if handle is None or not handle.accepted:handle=None;raise RuntimeError('VIEW_GOAL_REJECTED')
            future=handle.get_result_async();start=time.monotonic();seen=start;good=start;progress=start;lastpose=node.pose();reason='VIEW_REACHED'
            while not future.done():
                require(health(),'VIEW_SENSOR_GRAPH_OR_RAM_LOSS');p=node.pose();require(vp.distance(p,target)>=minimum-.10,'VICTIM_STANDOFF_GUARD');f=feed()
                if f:
                    good=time.monotonic();t=same(f)
                    if t:
                        seen=time.monotonic()
                        if vp.confirmed(t,f):store_confirm(t,f);reason='MULTI_VIEW_CONFIRMED';break
                if time.monotonic()-good>3:raise RuntimeError('TRACKER_SYNC_LOSS')
                if time.monotonic()-seen>5:reason='TARGET_TEMPORARILY_LOST';break
                if vp.distance(p,lastpose)>=.10 or angle(p[2],lastpose[2])>=math.radians(10):lastpose=p;progress=time.monotonic()
                if time.monotonic()-progress>20 or time.monotonic()-start>55:reason='VIEW_TIMEOUT_OR_NO_PROGRESS';break
                time.sleep(.1)
            code=cancel_stop();entry.update(action_status=code,odometry_stopped_verified=True,final_pose=list(node.pose()),reason=reason);visited.append(node.pose()[:2]);save(out/'VERIFY_REPORT.json',report)
            if last_confirmed:break
            if code!=4:report['status']=reason if reason!='VIEW_REACHED' else 'VIEW_NAV_NOT_SUCCEEDED';break
            # Same observer continues, including stationary samples after arrival.
            end=time.monotonic()+8
            while time.monotonic()<end:
                require(health() and idle() and not active,'POST_VIEW_GUARD');f=feed()
                if f:
                    t=same(f)
                    if t and vp.confirmed(t,f):store_confirm(t,f);break
                time.sleep(.1)
            if last_confirmed:break
        if last_confirmed:
            require(wait_idle(),'STOP_SESSION_REQUIRED: final idle not verified');t,f=last_confirmed;report.update(status='SENSOR_MULTI_VIEW_CONFIRMED',sensor_confirmed_count=1,confirmed_track=t,confirmed_stamp_ns=f['stamp_ns'],estimated_map_xy_m=target.tolist(),final_pose=list(node.pose()))
        elif report['status']=='STARTED':report['status']='INDEPENDENT_OBSERVATIONS_INSUFFICIENT'
    except (Exception,KeyboardInterrupt) as e:
        report['status']='VERIFY_STOPPED';report['error']=str(e)
        if node is not None:
            try:cancel_stop()
            except Exception as stop:report['status']='STOP_SESSION_REQUIRED';report['stop_error']=str(stop)
        if 'STOP_SESSION_REQUIRED' in str(e):report['status']='STOP_SESSION_REQUIRED'
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:proc.wait(timeout=12)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=5)
        if log:log.close()
        if executor:executor.shutdown(timeout_sec=3)
        if thread:thread.join(timeout=3)
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        save(out/'VERIFY_REPORT.json',report);print('VERIFY_RESULT',json.dumps(dict(status=report['status'],sensor_confirmed_count=report['sensor_confirmed_count'],report=str(out/'VERIFY_REPORT.json'),error=report.get('error'))),flush=True)
    return 0 if report['status']=='SENSOR_MULTI_VIEW_CONFIRMED' else 2
if __name__=='__main__':raise SystemExit(main())
