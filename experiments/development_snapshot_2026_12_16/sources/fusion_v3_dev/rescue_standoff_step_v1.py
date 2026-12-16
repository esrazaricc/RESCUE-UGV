#!/usr/bin/env python3
"""One bounded experimental standoff step in an operator-owned static Gazebo fixture. Alternate multiview evidence gate; legacy approach remains blocked.
Requires fresh stationary verification, known route, exclusive session and explicit opt-in.
No direct velocity publisher, no training-label approval, no ground-truth decision inputs.
"""
import argparse, json, math, os, sys, threading, time, hashlib
from pathlib import Path
import numpy as np
from rescue_observation_preflight_v1 import require
from rescue_verify_localize_v1 import available_mib, TOPICS

MAX_PATH=.50
MAX_DISPLACEMENT=.50
MIN_SURFACE=1.40
STEP=.35
NAV_SHA="4d09682fbc13a7a17c8336086ac56b342f18056f046ec73f6677a569aa0cd031"

def yawdiff(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))
def nearest(pose,points):return float(np.min(np.linalg.norm(points[:,:2]-np.asarray(pose[:2]),axis=1)))
def bounded(pose,anchor,points):
    return (np.isfinite(pose).all() and np.linalg.norm(np.asarray(pose[:2])-np.asarray(anchor[:2]))<=MAX_DISPLACEMENT and nearest(pose,points)>=MIN_SURFACE)

def match(a,b):
    from scipy.spatial import cKDTree
    out=[]
    for x,y in ((a,b),(b,a)):
        d=cKDTree(y).query(x)[0];out.append({'p95_m':float(np.percentile(d,95)),'within_10cm':float(np.mean(d<=.10))})
    require(all(x['p95_m']<=.10 and x['within_10cm']>=.95 for x in out),'MULTIVIEW_SURFACE_MISMATCH')
    return out

def read_view(path):
    from rescue_verify_localize_v1 import components,project,matrix
    r=json.loads(path.read_text());require(r['status']=='VERIFY_CAPTURE_COMPLETE' and r['profile']=='compatibility' and len(r['samples'])>=3,'VIEW_INCOMPLETE')
    from rescue_v4_expert_capture_v2 import V2_HASHES
    require(r['runtime_hashes']==V2_HASHES,'RUNTIME_HASH_MISMATCH')
    rows=[];clouds=[];hashes=[]
    for s in r['samples']:
        rt=s['runtime'];stamp=s['stamp_ns'];require(rt['max_sensor_skew_ns']==0 and set(rt['sensor_stamps_ns'].values())=={stamp},'SYNC')
        require(abs(s['odom_stamp_ns']-stamp)<=500_000_000 and np.isfinite(s['odom_velocity']).all() and math.hypot(*s['odom_velocity'][:2])<=.02 and abs(s['odom_velocity'][2])<=.03,'ODOM')
        require(len(rt['candidates'])==1 and len([h for h in rt['thermal_hypotheses'] if h['status']=='THERMAL_DEPTH_HYPOTHESIS'])==1,'AMBIGUOUS_VALID_CANDIDATE')
        c=rt['candidates'][0];require(c['status']=='RGB_THERMAL_CANDIDATE' and c['thermal_support'] is True and c['confidence']>=.8,'RGB_THERMAL')
        ev=c['evidence']['depth_evidence'];require(ev['local_continuity']>=.9 and ev['valid_warm_depth_fraction']>=.95,'LOCAL_DEPTH_QUALITY')
        require(Path(s['file']).name==s['file'],'UNSAFE_FILE');f=path.parent/s['file'];require(hashlib.sha256(f.read_bytes()).hexdigest()==s['sha256'],'FILE_HASH')
        with np.load(f,allow_pickle=False) as a:
            require(a['rgb'].shape==(240,320,3) and a['rgb'].dtype==np.uint8 and a['thermal'].dtype==np.uint16 and a['depth'].dtype==np.float32,'RAW_FORMAT')
            h=hashlib.sha256(b''.join(a[k].tobytes() for k in TOPICS)).hexdigest();require(h==s['sensor_content_sha256'],'CONTENT_HASH');hashes.append(h)
            hs=list(components(a['thermal'],a['depth']));require(len(hs)==1,'AMBIGUOUS_COMPONENT');rec,u,v,z=hs[0]
            require(len(z)>=100 and rec['valid_depth_fraction']>=.95,'INSUFFICIENT_SURFACE')
            x1,y1,x2,y2=c['bbox_xyxy'];inside=(u>=x1)&(u<x2)&(v>=y1)&(v<y2);overlap=float(inside.mean());require(overlap>=.95,'RGB_THERMAL_OVERLAP')
            cam=s['cameras']['depth'];require(set(s['cameras'])==set(TOPICS),'CAMERA_KEYS')
            for cm in s['cameras'].values():
                require(np.allclose(cm['intrinsics'],cam['intrinsics'],atol=1e-5,rtol=0) and np.linalg.norm(np.asarray(cm['map_translation'])-cam['map_translation'])<.001 and np.max(np.abs(matrix(cm['map_quaternion'])-matrix(cam['map_quaternion'])))<.001,'CAMERA_ALIGNMENT')
            pts=project(u,v,z,cam['intrinsics'],cam['map_translation'],cam['map_quaternion']);require(np.isfinite(pts).all() and np.allclose(np.median(pts,axis=0),s['surfaces'][0]['provisional_map_surface_m'],atol=1e-8),'SURFACE_MISMATCH')
        require(np.isfinite(s['map_pose']).all(),'POSE_INVALID');rows.append((s,overlap));clouds.append(pts)
    require(all(x[0]['stamp_ns']<y[0]['stamp_ns'] for x,y in zip(rows,rows[1:])),'FRAME_ORDER')
    require(all(np.linalg.norm(np.asarray(x[0]['map_pose'][:2])-rows[-1][0]['map_pose'][:2])<=.025 and yawdiff(x[0]['map_pose'][2],rows[-1][0]['map_pose'][2])<=math.radians(1) for x in rows),'POSE_DRIFT')
    require(all(np.linalg.norm(np.median(x,0)-np.median(clouds[-1],0))<=.10 for x in clouds),'STATIONARY_SURFACE_DRIFT')
    return rows[-1][0],clouds[-1],rows[-1][1],set(hashes),r

def load_pair(path):
    require(path.parent.name=='after','AFTER_REPORT_REQUIRED');base=path.parent.parent
    b=base/'before'/'VERIFY_LOCALIZE_REPORT.json';m=json.loads((b.parent/'OBSERVATION_EXECUTE.json').read_text())
    require(m['status']=='OBSERVATION_MOVE_SUCCEEDED' and m['terminal_verified'] and m['odometry_stopped_verified'] and m['final_action_status']==4,'PREVIOUS_MOVE_NOT_VERIFIED')
    s0,p0,o0,h0,r0=read_view(b);s1,p1,o1,h1,r1=read_view(path)
    require(not h0.intersection(h1),'DUPLICATE_VIEW')
    require(s0['stamp_ns']<m['goal_request_stamp_ns']<r1['samples'][0]['stamp_ns'],'PAIR_ORDER')
    require(0<r1['samples'][0]['stamp_ns']-m['goal_request_stamp_ns']<=90_000_000_000,'PAIR_AGE')
    baseline=float(np.linalg.norm(np.asarray(s0['map_pose'][:2])-s1['map_pose'][:2]));require(.30<=baseline<=.70,'BASELINE')
    require(np.linalg.norm(np.asarray(s0['map_pose'][:2])-m['anchor'][:2])<=.025 and np.linalg.norm(np.asarray(s1['map_pose'][:2])-m['final_pose'][:2])<=.025 and yawdiff(s1['map_pose'][2],m['final_pose'][2])<=math.radians(1),'MOVE_POSE_LINK')
    distances=match(p0,p1);require(np.linalg.norm(np.median(p0,0)-np.median(p1,0))<=.25,'CENTER_DRIFT')
    return s1,np.vstack((p0,p1)),min(o0,o1),{'baseline_m':baseline,'bidirectional':distances,'legacy_depth_quality_all':all(r['stationary_surface_summary']['depth_quality_all'] for r in (r0,r1))}

def choose(anchor,points):
    require(np.isfinite(points).all() and nearest(anchor,points)>=MIN_SURFACE+MAX_PATH,'START_SURFACE_CLEARANCE')
    p=np.asarray(anchor[:2]);center=np.median(points[:,:2],axis=0);d=center-p;require(np.linalg.norm(d)>1.5,'TARGET_TOO_CLOSE');g=p+STEP*d/np.linalg.norm(d)
    clear=nearest(g,points);require(clear>=1.6 and nearest(anchor,points)-clear>=.25,'GOAL_SURFACE_CLEARANCE')
    return dict(x=float(g[0]),y=float(g[1]),yaw=float(math.atan2(center[1]-g[1],center[0]-g[0])),backtrack=False,strict_known_route=True,max_route_length_m=MAX_PATH,nearest_observed_surface_xy_m=clear)

def selftest():
    pts=np.array([[2.0,-.1,0],[2.3,.1,0],[2.4,0,0]])
    g=choose([0,0,0],pts);assert abs(math.hypot(g['x'],g['y'])-STEP)<1e-8
    assert bounded([g['x'],g['y'],g['yaw']],[0,0,0],pts)
    assert not bounded([.51,0,0],[0,0,0],pts)
    assert not bounded([float('nan'),0,0],[0,0,0],pts)
    try:choose([0,0,0],pts-.5);raise AssertionError('unsafe starting clearance')
    except RuntimeError:pass
    assert match(pts,pts+.01)[0]['within_10cm']==1
    try:match(pts,pts+1);raise AssertionError('different surface')
    except RuntimeError:pass
    print('STANDOFF_SELFTEST_OK 7',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--report',type=Path);ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--controlled-fixture',action='store_true');ap.add_argument('--offline',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return 0
    if not a.report or not (a.offline or (a.execute_sim and a.controlled_fixture)):ap.error('require --report, --offline OR --execute-sim --controlled-fixture')
    s,points,overlap,evidence=load_pair(a.report);anchor=s['map_pose'];g=choose(anchor,points)
    if a.offline:
        print('STANDOFF_OFFLINE_ONLY',json.dumps({'goal':g,'evidence':evidence,'initial_surface_distance_m':nearest(anchor,points),'motion_authorized':False}));return 0
    require(os.environ.get('RESCUE_SIM_ROUTE_V63')=='0' and os.environ.get('RESCUE_SIM_ESCAPE_V64')=='0','STRICT_ROUTE_ENV_REQUIRED')
    require(available_mib()>=2048,'LOW_RAM')
    output=a.report.parent/'STANDOFF_EXECUTE.json'
    require(not output.exists(),'REPORT_ALREADY_USED')
    r={'status':'STARTED','source_report':str(a.report),'goal':g,'anchor':anchor,'overlap':overlap,'purpose':'controlled fixture standoff inspection only','multiview_evidence':evidence,'initial_surface_distance_m':nearest(anchor,points),'motion_authorized_for_approach':False,'registration_validated':False,'localization_validated':False,'approved_training_samples':0,'legacy_depth_gate_passed':evidence['legacy_depth_quality_all'],'alternate_experimental_gate':True,'terminal_verified':False,'odometry_stopped_verified':False,'limits':{'path_m':MAX_PATH,'displacement_m':MAX_DISPLACEMENT,'observed_surface_clearance_m':MIN_SURFACE,'wall_timeout_s':45}}
    sys.path[:0]=[str(Path.home()/'rescue_ugv'),str(Path.home()/'fusion_v3_dev')]
    require(hashlib.sha256((Path.home()/'rescue_ugv/rescue_nav2_otonom_arama.py').read_bytes()).hexdigest()==NAV_SHA,'NAV_SOURCE_HASH_MISMATCH')
    import rescue_nav2_otonom_arama as search
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy,qos_profile_sensor_data
    from action_msgs.msg import GoalStatusArray
    from nav2_msgs.action import NavigateToPose
    from sensor_msgs.msg import Image
    from collections import OrderedDict
    node=ex=thread=handle=pending=future=None
    active=[];received=[False];buffers={k:OrderedDict() for k in TOPICS};lock=threading.Lock();history=[]
    def cb_status(msg):
        active[:]=[int(x.status) for x in msg.status_list if x.status in (1,2,3)];received[0]=True
    def cb_image(k,m):
        ns=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
        if ns<=0:return
        with lock:
            b=buffers[k];b[ns]=time.monotonic()
            while len(b)>16:b.popitem(last=False)
    def image_fresh():
        now=time.monotonic();sim=node.get_clock().now().nanoseconds
        with lock:
            common=set.intersection(*(set(b) for b in buffers.values()))
            return any(0<=sim-n<=1_700_000_000 and all(now-b[n]<=1.7 for b in buffers.values()) for n in common)
    def stationary():
        d,st=node.snapshot()
        if 'odom' not in d or time.monotonic()-st.get('odom',0)>1.0:return False
        v=d['odom'].twist.twist;vals=[v.linear.x,v.linear.y,v.angular.z]
        return np.isfinite(vals).all() and math.hypot(*vals[:2])<=.02 and abs(vals[2])<=.03
    def healthy():
        return (node.ready() and node.graph_ok() and available_mib()>=2048 and image_fresh()
                and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2'])
    def guard():
        require(healthy() and stationary() and not active,'IDLE_SENSOR_GRAPH_RAM_GUARD')
        p=node.pose();require(math.hypot(p[0]-anchor[0],p[1]-anchor[1])<=.025 and yawdiff(p[2],anchor[2])<=math.radians(1),'POSE_CHANGED')
        age=(node.get_clock().now().nanoseconds-s['stamp_ns'])/1e9
        require(0<=age<=10,'SOURCE_STALE')
    def wait(f,sec):return search.await_future(f,sec)
    def close_goal():
        nonlocal handle,future
        if handle is None:return
        if future is None:future=handle.get_result_async()
        if not future.done():wait(handle.cancel_goal_async(),6)
        if wait(future,8) and future.result() is not None and int(future.result().status) in (4,5,6):
            r['final_action_status']=int(future.result().status);r['terminal_verified']=True;handle=None
    try:
        rclpy.init();node=search.SearchNode()
        sub=node.create_subscription(GoalStatusArray,'/navigate_to_pose/_action/status',cb_status,QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        subs=[node.create_subscription(Image,t,lambda m,k=k:cb_image(k,m),qos_profile_sensor_data) for k,t in TOPICS.items()]
        ex=SingleThreadedExecutor();ex.add_node(node);thread=threading.Thread(target=ex.spin,daemon=True);thread.start()
        end=time.monotonic()+12
        while time.monotonic()<end and not healthy():time.sleep(.1)
        require(node.plan.wait_for_server(timeout_sec=3) and node.nav.wait_for_server(timeout_sec=3),'NAV_SERVER_UNAVAILABLE')
        guard();r['initial_nav_status_received']=received[0]
        # Fresh action servers may not publish before their first goal. Operator must own the session.
        # An observed active goal always blocks this move.
        goal_dict={k:v for k,v in g.items() if k!='nearest_observed_surface_xy_m'}
        ok,why=search.preflight_path(node,goal_dict);r['route_check']={'accepted':bool(ok),'reason':str(why)}
        require(ok,'ROUTE_REJECTED');guard()
        goal=NavigateToPose.Goal();goal.pose=search.make_goal(node,g['x'],g['y'],g['yaw'])
        r['goal_request_stamp_ns']=node.get_clock().now().nanoseconds
        pending=node.nav.send_goal_async(goal);require(wait(pending,8),'GOAL_ACCEPT_TIMEOUT')
        handle=pending.result();pending=None
        if handle is None or not handle.accepted:handle=None;raise RuntimeError('GOAL_REJECTED')
        future=handle.get_result_async();start=time.monotonic();r['status']='NAVIGATING'
        while not future.done() and rclpy.ok():
            require(healthy(),'SENSOR_GRAPH_RAM_LOSS')
            p=node.pose();require(bounded(p,anchor,points),'OBSERVATION_BOUND_EXCEEDED')
            history.append({'elapsed_s':time.monotonic()-start,'pose':list(p)})
            require(time.monotonic()-start<=45,'GOAL_TIMEOUT');time.sleep(.1)
        close_goal();require(r['terminal_verified'],'GOAL_TERMINAL_UNVERIFIED')
        require(r['final_action_status']==4,'NAV2_NOT_SUCCEEDED')
        end=time.monotonic()+5;stable=None
        while time.monotonic()<end:
            if healthy() and stationary():
                if stable is None:stable=time.monotonic()
                if time.monotonic()-stable>=.6:break
            else:stable=None
            time.sleep(.1)
        require(stable is not None and time.monotonic()-stable>=.6 and stationary(),'STOP_UNVERIFIED')
        r['odometry_stopped_verified']=True
        p=node.pose();r['final_pose']=list(p);r['goal_error_m']=math.hypot(p[0]-g['x'],p[1]-g['y']);r['baseline_m']=math.hypot(p[0]-anchor[0],p[1]-anchor[1]);r['goal_yaw_error_rad']=yawdiff(p[2],g['yaw'])
        require(bounded(p,anchor,points) and r['goal_error_m']<=.20 and r['baseline_m']>=.15 and nearest(anchor,points)-nearest(p,points)>=.15 and r['goal_yaw_error_rad']<=.35,'OBSERVATION_POSE_NOT_REACHED')
        r['final_observed_surface_distance_m']=nearest(p,points);r['surface_distance_reduction_m']=nearest(anchor,points)-nearest(p,points);r['status']='STANDOFF_MOVE_SUCCEEDED'
    except (Exception,KeyboardInterrupt) as e:r['status']='STANDOFF_MOVE_BLOCKED';r['error']=repr(e)
    finally:
        if pending is not None:
            try:
                if wait(pending,8):
                    h=pending.result()
                    if h is not None and h.accepted:handle=h
                else:r['goal_acceptance_unresolved']=True
            except Exception:r['goal_acceptance_unresolved']=True
        if handle is not None:
            try:close_goal()
            except Exception:r['terminal_verified']=False
        if handle is not None or r.get('goal_acceptance_unresolved'):
            r['stop_session_required']=True;print('STOP_SESSION_REQUIRED: run rescue_durdur.sh',flush=True)
        r['pose_trace']=history;r['nav_status_received']=received[0]
        output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        print(r['status'],json.dumps({k:v for k,v in r.items() if k!='pose_trace'}),flush=True)
        if ex:ex.shutdown(timeout_sec=3)
        if thread:thread.join(timeout=3)
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    return 0 if r['status']=='STANDOFF_MOVE_SUCCEEDED' else 2

if __name__=='__main__':raise SystemExit(main())
