#!/usr/bin/env python3
"""Gazebo-only staged approach. Distant confirmation is not arrival."""
import argparse, json, math, os, signal, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rescue_verify_plan_approach as vp
import rescue_recovery_policy as rp
import rescue_frame_policy as fp
import rescue_local_policy as lp
import rescue_arrival_policy as arrival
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
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--mission-report',type=Path);g.add_argument('--reference-nav',type=Path);g.add_argument('--loss-report',type=Path);g.add_argument('--drift-report',type=Path);g.add_argument('--stable-report',type=Path);g.add_argument('--confirmed-report',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--same-session',action='store_true');ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--max-views',type=int,choices=range(1,25),default=16);a=ap.parse_args()
    require(a.same_session and a.execute_sim,'EXPLICIT_SAME_SIM_SESSION_REQUIRED')
    os.environ['RESCUE_SIM_ROUTE_V63']='0';os.environ['RESCUE_SIM_ESCAPE_V64']='0'
    hint=None; resume=None
    if a.confirmed_report:
        ref=a.confirmed_report
        resume=arrival.resume_confirmed(read(ref),read(ref.parent/'LIVE_TRACK.json'),read(ref.parent/'observer/ODOM_TF_SAMPLES.json'))
        refstamp=resume['stamp_ns'];anchor=None
    elif a.stable_report:
        ref=a.stable_report
        resume=lp.resume_stable(read(ref),read(ref.parent/'LIVE_TRACK.json'),read(ref.parent/'observer/ODOM_TF_SAMPLES.json'))
        refstamp=resume['stamp_ns'];anchor=None
    elif a.drift_report:
        ref=a.drift_report
        resume=fp.resume_data(read(ref),read(ref.parent/'LIVE_TRACK.json'),read(ref.parent/'observer/ODOM_TF_SAMPLES.json'))
        refstamp=resume['stamp_ns']; anchor=None
    elif a.loss_report:
        old=read(a.loss_report);anchor,refstamp,hint=rp.resume_reference(old,read(a.loss_report.parent/'LIVE_TRACK.json'));ref=a.loss_report
    else:
        ref=a.reference_nav if a.reference_nav else Path(read(a.mission_report)['candidate_nav_report']);anchor,refstamp=reference(read(ref))
    require(mem()>=2600,'LOW_RAM_BEFORE_VERIFY')
    out=a.out or BASE/'arrival_runs'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    report=dict(status='STARTED',reference_nav=str(ref),sensor_confirmed_count=0,arrived_count=0,views=[],confirmed_track=None,registration_validated=False,localization_validated=False,ground_truth_confirmed=False,motion_authorized_by_perception=False,limitations=['Simulation only; no SDF or OBJ','Arzu multi-observation confirmation is sensor evidence, not ground truth','Map center provisional; no exact path tracking guarantee','Existing safety thresholds unchanged','One candidate arrival per run; multi-target continuation not implemented; global guidance uses measured ground map only; frontier is a proxy; arrival range is sensor estimate, not independent ground truth','Local route correction is evaluated separately from far target projection; 0.15 m maximum local shift, 0.40 m odom target shift; live standoff and original route checks retained', 'Bounded reacquisition; loss report provides search hint only, observer starts with fresh evidence; no old tracker confirmation imported', 'Temporary visual loss allowed only inside a short verified Nav2 goal with valid live sensors; no full-route guarantee'])
    save(out/'VERIFY_REPORT.json',report);print('VERIFY_DIR',out,flush=True)
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.time import Time
    from action_msgs.msg import GoalStatusArray
    from nav2_msgs.action import NavigateToPose
    sys.path.insert(0,str(Path.home()/'rescue_ugv'));import rescue_nav2_otonom_arama as search
    node=executor=thread=proc=log=handle=future=pending=None;active=[];status_seen=False;feedpath=out/'LIVE_TRACK.json';last_confirmed=None;near_evidence=None
    def idle():
        d,st=node.snapshot();v=d.get('odom');
        if v is None or time.monotonic()-st.get('odom',0)>1.7:return False
        z=v.twist.twist; vals=(z.linear.x,z.linear.y,z.angular.z)
        return all(math.isfinite(x) for x in vals) and math.hypot(*vals[:2])<=.02 and abs(vals[2])<=.03
    def health():return node.ready() and node.graph_ok() and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2'] and mem()>=1800
    def wait_idle(seconds=6):
        deadline=time.monotonic()+seconds; since=None
        while time.monotonic()<deadline and rclpy.ok():
            if idle() and status_seen and not active:
                if since is None:since=time.monotonic()
                if time.monotonic()-since>=.5:return True
            else:since=None
            time.sleep(.1)
        return False
    def status(m):
        nonlocal status_seen
        status_seen=True;active[:]=[s.status for s in m.status_list if s.status in (1,2,3)]
    def feed():
        require(proc is not None and proc.poll() is None,'OBSERVER_EXITED')
        if not feedpath.exists():return None
        f=read(feedpath);age=time.monotonic()-f['received_monotonic'];now=node.get_clock().now().nanoseconds
        if not 0<=age<=2.5 or not 0<=now-int(f['stamp_ns'])<=2_500_000_000:return None
        if f['stamp_ns']<=refstamp:return None
        require(rp.valid_feed(f),'TRACKER_INPUT_INVALID')
        return f
    def transform_odom(center,stamp=None):
        tm=Time() if stamp is None else Time(nanoseconds=int(stamp),clock_type=node.get_clock().clock_type)
        tf=node.buffer.lookup_transform('map','rescue_ugv/odom',tm);p=tf.transform.translation;q=tf.transform.rotation
        tfstamp=int(tf.header.stamp.sec)*10**9+int(tf.header.stamp.nanosec)
        if stamp is None:require(abs(node.get_clock().now().nanoseconds-tfstamp)<=2_500_000_000,'MAP_ODOM_TF_STALE')
        result=fp.project(center,[p.x,p.y,p.z],[q.x,q.y,q.z,q.w])
        return result,dict(stamp_ns=tfstamp,translation=[p.x,p.y,p.z],quat=[q.x,q.y,q.z,q.w])
    def map_center(t,f):
        return transform_odom(t['position']['estimated_center']['odom']['xyz_m'],f['stamp_ns'])[0]
    def get_positive(seconds=20,optional=False):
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
        if optional:return None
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
        require(node.get_clock().now().nanoseconds>=refstamp,'REFERENCE_SESSION_CLOCK_CHANGED');require(wait_idle(),'ROBOT_NOT_IDLE_OR_ACTION_STATUS_UNKNOWN')
        if resume:
            od=node.buffer.lookup_transform('rescue_ugv/odom','rescue_ugv/chassis',Time()); p=od.transform.translation;q=od.transform.rotation
            ts=int(od.header.stamp.sec)*10**9+int(od.header.stamp.nanosec)
            require(0<=node.get_clock().now().nanoseconds-ts<=2_500_000_000,'ODOM_TF_STALE')
            require(vp.distance([p.x,p.y],resume['odom_pose'])<=.25 and angle(search.yaw_of(q),resume['yaw'])<=math.radians(10),'REFERENCE_ODOM_POSE_CHANGED')
            hint=transform_odom(resume['hint_odom'])[0][:2].tolist()
            report['resume_live_idle_verified']=True;report['resume_odom_reference']=resume;save(out/'VERIFY_REPORT.json',report)
        else:require(vp.distance(pose,anchor)<=.25 and angle(pose[2],anchor[2])<=math.radians(10),'REFERENCE_SESSION_OR_POSE_CHANGED')
        require(node.plan.wait_for_server(timeout_sec=5) and node.nav.wait_for_server(timeout_sec=5),'NAV2_UNAVAILABLE')
        log=(out/'OBSERVER.log').open('w');proc=subprocess.Popen([sys.executable,'-u',str(BASE/'rescue_verify_observer.py'),'--out',str(out/'observer'),'--live-feed',str(feedpath),'--frames','1200','--timeout','420'],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        target=np.asarray(hint,float) if hint is not None else None
        tid=None;odom_anchor=None;latest_odom=np.asarray(resume['hint_odom'],float) if resume else None;visited=[pose[:2]];last_projection=None
        def acquire(f,t,mp):
            nonlocal tid,odom_anchor,target,latest_odom
            mp=np.asarray(mp[:2],float)
            if resume and tid is None:
                require(fp.assoc(resume['hint_odom'],t['position']['estimated_center']['odom']['xyz_m']),'REACQUIRED_ODOM_ASSOCIATION_AMBIGUOUS')
            if target is not None and vp.distance(mp,target)>1.5:
                raise RuntimeError('REACQUIRED_TARGET_ASSOCIATION_AMBIGUOUS')
            tid=t['target_id'];odom_anchor=np.array(t['position']['estimated_center']['odom']['xyz_m']);latest_odom=odom_anchor.copy();target=transform_odom(latest_odom)[0][:2]
            report['initial_track']=t;report['initial_map_xy_m']=target.tolist();save(out/'VERIFY_REPORT.json',report)
            print('VERIFY_TRACK',json.dumps(dict(id=tid,map_xy_m=target.tolist(),distance_m=vp.distance(node.pose(),target))),flush=True)
        positive=get_positive(20 if hint is not None else 35,optional=hint is not None)
        if positive:acquire(*positive)
        else:
            report['recovery_hint_map_xy_m']=target.tolist();print('RECOVERY_HINT_ONLY',target.tolist(),flush=True)
        def same(f):
            nonlocal latest_odom
            ts=vp.current_targets(f)
            if tid is None:
                if not ts:return None
                require(len(ts)==1,'MULTIPLE_VISIBLE_TARGETS_AMBIGUOUS')
                x=ts[0]
                try:mp=map_center(x,f)
                except Exception:return None
                acquire(f,x,mp);return x
            other=[x for x in ts if x['target_id']!=tid]
            require(not other,'NEW_TARGET_DURING_VERIFICATION')
            matches=[x for x in ts if x['target_id']==tid]
            if not matches:return None
            x=matches[0];center=np.asarray(x['position']['estimated_center']['odom']['xyz_m'],float);require(fp.assoc(odom_anchor,center),'TRACK_ASSOCIATION_CHANGED')
            try:map_center(x,f)
            except Exception:return None
            latest_odom=center.copy();return x
        def refresh_target():
            nonlocal target,last_projection
            if latest_odom is not None:
                mp,tf=transform_odom(latest_odom); target=mp[:2];last_projection=dict(map_xy_m=target.tolist(),odom_xyz_m=latest_odom.tolist(),map_from_odom=tf)
            return target
        map_cache=[None,None]
        def check_map(points):
            g=node.snapshot()[0]['map']
            if g is not map_cache[0]:
                info=g.info;origin=[info.origin.position.x,info.origin.position.y]
                grid=np.asarray(g.data,dtype=np.int16).reshape(info.height,info.width)
                map_cache[:]=[g,lp.MapGuard(grid,float(info.resolution),origin,search.yaw_of(info.origin.orientation))]
            return map_cache[1].check(points)
        def store_confirm(t,f):
            nonlocal last_confirmed,near_evidence
            refresh_target()
            first=last_confirmed is None
            if first:print('DISTANT_SENSOR_CONFIRMED_CONTINUE',flush=True)
            last_confirmed=(t,f)
            report.update(sensor_confirmed_count=1,confirmed_track=t,confirmed_stamp_ns=f['stamp_ns'])
            if arrival.near(t,node.pose(),target):near_evidence=(t,f)
            if first or near_evidence is not None:save(out/'VERIFY_REPORT.json',report)
        def arrived(t,f):
            if not (t and f and near_evidence and arrival.near(t,node.pose(),target)):return False
            old,ff=near_evidence
            return (t['target_id']==old['target_id'] and t['verification']['confirmed'] is True and 0<=int(f['stamp_ns'])-int(ff['stamp_ns'])<=2_500_000_000)
        success=False
        for i in range(a.max_views):
            require(health() and wait_idle(),'PRE_VIEW_GUARD')
            f=feed();require(f is not None,'TRACKER_SYNC_LOSS_BEFORE_VIEW');t=same(f);refresh_target()
            if t and vp.confirmed(t,f):store_confirm(t,f)
            if arrived(t,f):success=True;break
            print('VERIFY_MODE', 'VISIBLE' if t else 'REACQUIRE',flush=True)
            pose=node.pose();require(t is not None or vp.distance(pose,target)>4.0,'NO_BLIND_NEAR_TARGET_MOTION');g=node.snapshot()[0]['map'];info=g.info;origin=[info.origin.position.x,info.origin.position.y];theta=search.yaw_of(info.origin.orientation);rot=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
            grid=np.asarray(g.data,dtype=np.int16).reshape(info.height,info.width);np.savez_compressed(out/f'VIEW_GRID_{i+1:02d}.npz',grid=grid,resolution=float(info.resolution),origin=origin,rotation=rot,pose=pose,target=target);diag={};goals=arrival.plan(grid,float(info.resolution),origin,rot,pose,target,visited,diag);report.setdefault('planning_diagnostics',[]).append(diag);save(out/'VERIFY_REPORT.json',report);print('VERIFY_PLAN_DIAGNOSTIC',json.dumps(diag),flush=True);print('VERIFY_VIEWPOINTS',len(goals),flush=True)
            if not goals and t is not None and vp.distance(pose,target)<=arrival.MAX_RANGE:
                goals=rp.plan_views(grid,float(info.resolution),origin,rot,pose,target,visited,{})
            if not goals:report['status']='NO_SAFE_ARRIVAL_SEGMENT';break
            require(last_projection is not None and latest_odom is not None,'TARGET_ODOM_ANCHOR_MISSING');route_target=target.copy();plan_tf=last_projection['map_from_odom'];plan_odom=latest_odom.copy();checked_points=None;minimum=arrival.minimum(vp.distance(pose,route_target));original=search.validate_full_route;choice=None
            def validate(n,p,c):
                nonlocal checked_points
                pts=[n.pose()[:2]]+[(s.pose.position.x,s.pose.position.y) for s in p.poses]+[(c['x'],c['y'])]
                if not vp.route_standoff(pts,route_target,minimum):return False,{'reason':'VICTIM_STANDOFF_ROUTE_REJECTED'}
                ok,detail=original(n,p,c)
                if ok and detail.get('known_footprint_verified') and not detail.get('escape_used'):
                    checked_points=np.asarray(pts,float)
                return ok,detail
            search.validate_full_route=validate
            try:
                for c in goals:
                    require(health() and idle() and not active,'VIEW_PREFLIGHT_GUARD');ok,why=search.preflight_path(node,c)
                    if ok:choice=c;break
            finally:search.validate_full_route=original
            if choice is None:report['status']='NO_NAV2_VERIFIED_VIEW';break
            require(health() and idle() and not active,'FINAL_VIEW_GUARD');f=feed();require(f is not None,'TRACKER_SYNC_LOSS_BEFORE_GOAL');same(f);refresh_target()
            require(checked_points is not None,'MISSING_VERIFIED_ROUTE')
            trigger,shift,odom_shift=lp.reason(checked_points,plan_tf,last_projection['map_from_odom'],plan_odom,latest_odom,fp.PREFLIGHT_M)
            if trigger or not check_map(checked_points) or not vp.route_standoff(checked_points,target,minimum) or vp.distance(node.pose(),pose)>.10 or angle(node.pose()[2],pose[2])>math.radians(5):
                print('VERIFY_REPLAN_BEFORE_DISPATCH',flush=True);continue
            goal=NavigateToPose.Goal();goal.pose=search.make_goal(node,choice['x'],choice['y'],choice['yaw']);entry=dict(goal=choice,minimum_target_distance_m=minimum,projection_at_plan=last_projection,route_target_map_xy_m=route_target.tolist(),checked_route_xy_m=checked_points.tolist(),plan_tf=plan_tf);report['views'].append(entry);save(out/'VERIFY_REPORT.json',report);print('VERIFY_VIEW_GOAL',json.dumps(choice),flush=True)
            pending=node.nav.send_goal_async(goal);require(search.await_future(pending,8),'STOP_SESSION_REQUIRED: acceptance timeout');handle=pending.result();pending=None
            if handle is None or not handle.accepted:handle=None;raise RuntimeError('VIEW_GOAL_REJECTED')
            future=handle.get_result_async();start=time.monotonic();seen=start;good=start;progress=start;lastpose=node.pose();reason='VIEW_REACHED';loss_logged=False;travelled=0.;travel_pose=lastpose
            def odom_pose():
                tf=node.buffer.lookup_transform('rescue_ugv/odom','rescue_ugv/chassis',Time());p=tf.transform.translation;q=tf.transform.rotation
                ts=int(tf.header.stamp.sec)*10**9+int(tf.header.stamp.nanosec)
                require(0<=node.get_clock().now().nanoseconds-ts<=2_500_000_000,'ODOM_TF_STALE')
                return (float(p.x),float(p.y),search.yaw_of(q))
            travel_pose=lastpose=odom_pose()
            while not future.done():
                require(health(),'VIEW_SENSOR_GRAPH_OR_RAM_LOSS');p=node.pose();op=odom_pose();travelled+=vp.distance(op,travel_pose);travel_pose=op;require(travelled<=3.0,'VIEW_TRAVEL_BOUND');require(vp.distance(p,route_target)>=minimum-.10,'VICTIM_STANDOFF_GUARD');f=feed()
                t=None
                if f:
                    good=time.monotonic();t=same(f)
                    if t:
                        seen=time.monotonic()
                refresh_target()
                # Reproject even while occluded: the odom anchor is retained.
                trigger,shift,odom_shift=lp.reason(checked_points,plan_tf,last_projection['map_from_odom'],plan_odom,latest_odom)
                remaining=lp.remaining_route(checked_points,p)
                if not check_map(remaining):trigger='LIVE_SLAM_ROUTE_REJECTED'
                if not vp.route_standoff(remaining,target,minimum-.10):trigger=trigger or 'REMAINING_STANDOFF'
                if trigger or vp.distance(p,target)<minimum-.10:
                    reason='FRAME_REPLAN';entry['projection_at_replan']=last_projection;entry['local_replan']=dict(reason=trigger or 'CURRENT_STANDOFF',local_shift_m=shift,target_odom_shift_m=odom_shift);print('VERIFY_LOCAL_GUARD',json.dumps(entry['local_replan']),flush=True);break
                if f and t and vp.confirmed(t,f):
                    store_confirm(t,f)
                    if arrival.near(t,p,target):reason='NEAR_EVIDENCE_STOP';break
                if time.monotonic()-good>3:raise RuntimeError('TRACKER_SYNC_LOSS')
                if time.monotonic()-seen>5 and vp.distance(p,route_target)<=4.0:
                    reason='NEAR_TARGET_VISUAL_LOSS';break
                if time.monotonic()-seen>5 and not loss_logged:
                    print('VERIFY_OCCLUDED_CONTINUE_VERIFIED_SHORT_GOAL',flush=True);loss_logged=True
                # No extension of the checked segment. Existing time/progress,
                # sensor health, standoff and watchdog/collision guards remain.
                if vp.distance(op,lastpose)>=.10 or angle(op[2],lastpose[2])>=math.radians(10):lastpose=op;progress=time.monotonic()
                if time.monotonic()-progress>20 or time.monotonic()-start>55:reason='VIEW_TIMEOUT_OR_NO_PROGRESS';break
                time.sleep(.1)
            code=cancel_stop();entry.update(action_status=code,odometry_stopped_verified=True,final_pose=list(node.pose()),reason=reason);visited.append(node.pose()[:2]);save(out/'VERIFY_REPORT.json',report)
            if reason=='NEAR_EVIDENCE_STOP':require(code in (4,5),'CONFIRMATION_STOP_ACTION_UNEXPECTED')
            if code in (4,5) and reason=='FRAME_REPLAN':
                print('VERIFY_FRAME_REPLAN',json.dumps(entry.get('projection_at_replan')),flush=True);continue
            if code!=4 and reason!='NEAR_EVIDENCE_STOP':report['status']=reason if reason!='VIEW_REACHED' else 'VIEW_NAV_NOT_SUCCEEDED';break
            # Same observer continues, including stationary samples after arrival.
            end=time.monotonic()+8
            while time.monotonic()<end:
                require(health() and idle() and not active,'POST_VIEW_GUARD');f=feed()
                if f:
                    t=same(f)
                    if t and vp.confirmed(t,f):store_confirm(t,f)
                    if arrived(t,f):success=True;break
                time.sleep(.1)
            if success:break
            if t is None:print('VERIFY_REACQUIRE_NEXT_VIEW',flush=True)
        if success:
            require(wait_idle(),'STOP_SESSION_REQUIRED: final idle not verified'); f=feed(); require(f is not None,'FINAL_FEED_STALE');t=same(f);refresh_target();require(arrived(t,f),'FINAL_NEAR_EVIDENCE_LOST')
            report.update(status='NEAR_VICTIM_ARRIVAL_SENSOR_CONFIRMED',arrived_count=1,estimated_map_xy_m=target.tolist(),final_projection=last_projection,final_pose=list(node.pose()),final_estimated_range_m=vp.distance(node.pose(),target),final_camera_range_m=t['image']['range_m'])
        elif report['status']=='STARTED':report['status']='ARRIVAL_NOT_ACHIEVED'
        require(wait_idle(),'STOP_SESSION_REQUIRED: final idle not verified');report['final_pose']=list(node.pose());report['final_idle_verified']=True
        if latest_odom is not None:
            refresh_target();report['final_estimated_range_m']=vp.distance(node.pose(),target);report['final_projection']=last_projection
        print('ARRIVAL_DISTANCE',json.dumps(dict(estimated_m=report.get('final_estimated_range_m'),arrived_count=report['arrived_count'])),flush=True)
    except (Exception,KeyboardInterrupt) as e:
        report['status']='VERIFY_STOPPED';report['arrived_count']=0;report['error']=str(e)
        if node is not None:
            try:
                code=cancel_stop();report['final_pose']=list(node.pose());report['final_idle_verified']=True;report['exception_terminal_action_status']=code
                if report['views'] and 'action_status' not in report['views'][-1]:report['views'][-1].update(action_status=code,odometry_stopped_verified=True,final_pose=report['final_pose'],reason='EXCEPTION_CANCEL')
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
        save(out/'VERIFY_REPORT.json',report);print('VERIFY_RESULT',json.dumps(dict(status=report['status'],sensor_confirmed_count=report['sensor_confirmed_count'],arrived_count=report['arrived_count'],report=str(out/'VERIFY_REPORT.json'),error=report.get('error'))),flush=True)
    return 0 if report['status']=='NEAR_VICTIM_ARRIVAL_SENSOR_CONFIRMED' else 2
if __name__=='__main__':raise SystemExit(main())
