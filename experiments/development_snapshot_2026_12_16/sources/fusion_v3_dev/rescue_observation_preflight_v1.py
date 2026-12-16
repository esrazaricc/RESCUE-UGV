#!/usr/bin/env python3
"""Read-only Nav2 preflight for a short alternate observation pose.
Never sends NavigateToPose or cmd_vel. Not an APPROACH authorization.
"""
import argparse, json, hashlib, math, time, threading, sys
from pathlib import Path
import numpy as np
from rescue_verify_localize_v1 import components, project, available_mib

def require(ok,why):
    if not ok: raise RuntimeError(why)

def geometry(pose, points):
    p=np.asarray(pose[:2],float); xy=np.asarray(points,float)[:,:2]
    center=np.median(xy,axis=0); delta=center-p; distance=np.linalg.norm(delta)
    require(np.isfinite(xy).all() and distance>1.5,'OBSERVATION_GEOMETRY_INVALID')
    direction=delta/distance; side=np.array([-direction[1],direction[0]])
    goals=[]
    # Two short oblique observation positions, not a victim approach.
    for sign in (1,-1):
        g=p+.30*direction+sign*.40*side
        nearest=float(np.min(np.linalg.norm(xy-g,axis=1)))
        if nearest<1.5:continue
        yaw=math.atan2(center[1]-g[1],center[0]-g[0])
        goals.append(dict(x=float(g[0]),y=float(g[1]),yaw=yaw,
                          backtrack=False,strict_known_route=True,max_route_length_m=1.2,
                          nearest_observed_surface_xy_m=nearest))
    return goals

def load_evidence(path):
    r=json.loads(path.read_text())
    require(r['status']=='VERIFY_CAPTURE_COMPLETE' and len(r['samples'])>=3,'VERIFY_INCOMPLETE')
    s=r['samples'][-1]; rt=s['runtime']
    require(rt['max_sensor_skew_ns']==0 and set(rt['sensor_stamps_ns'].values())=={s['stamp_ns']},'SYNC_INVALID')
    require(len(rt['candidates'])==1 and len(rt['thermal_hypotheses'])==1,'AMBIGUOUS_TARGET')
    c=rt['candidates'][0]; require(c['status']=='RGB_THERMAL_CANDIDATE' and c['thermal_support'] is True and c['confidence']>=.5,'RGB_THERMAL_REQUIRED')
    f=path.parent/s['file']; require(hashlib.sha256(f.read_bytes()).hexdigest()==s['sha256'],'HASH_MISMATCH')
    with np.load(f,allow_pickle=False) as a:
        hs=list(components(a['thermal'],a['depth']))
        require(len(hs)==1,'AMBIGUOUS_COMPONENT')
        rec,u,v,z=hs[0]; x1,y1,x2,y2=c['bbox_xyxy']
        overlap=float(np.mean((u>=x1)&(u<x2)&(v>=y1)&(v<y2)))
        require(overlap>=.9,'OVERLAP_LOW')
        cam=s['cameras']['depth']
        points=project(u,v,z,cam['intrinsics'],cam['map_translation'],cam['map_quaternion'])
    return s,points,overlap

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--report',type=Path)
    ap.add_argument('--offline',action='store_true')
    a=ap.parse_args()
    test=np.array([[2.,-.1,0],[2.2,.2,0],[2.3,0,0]])
    g=geometry([0,0,0],test)
    assert len(g)==2 and all(abs(math.hypot(x['x'],x['y'])-.5)<1e-8 for x in g)
    assert all(x['strict_known_route'] and x['nearest_observed_surface_xy_m']>=1.5 for x in g)
    assert not geometry([0,0,0],np.array([[1.1,0,0],[2,0,0],[2.1,0,0]]))
    print('OBSERVATION_GEOMETRY_SELFTEST_OK 3',flush=True)
    if a.self_test:return 0
    if not a.report:ap.error('--report required')
    s,pts,overlap=load_evidence(a.report)
    goals=geometry(s['map_pose'],pts)
    result={'status':'OFFLINE_GEOMETRY_ONLY','source_report':str(a.report),'stamp_ns':s['stamp_ns'],
            'overlap':overlap,'goals':goals,'route_checks':[],
            'motion_authorized':False,'registration_validated':False,'localization_validated':False,
            'approved_training_samples':0,'depth_gate_bypassed':False,'purpose':'new observation, not approach'}
    output=a.report.parent/'OBSERVATION_PREFLIGHT.json'
    if a.offline:
        print(json.dumps(result,indent=2));return 0
    require(bool(goals),'NO_OBSERVATION_GEOMETRY')
    require(available_mib()>=2048,'LOW_RAM')
    sys.path[:0]=[str(Path.home()/'rescue_ugv'),str(Path.home()/'fusion_v3_dev')]
    import rescue_nav2_otonom_arama as search
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from action_msgs.msg import GoalStatusArray
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
    node=None; ex=None; thread=None; active=[]; status_received=[False]
    def status_cb(msg):
        active[:]=[x.status for x in msg.status_list if x.status in (1,2,3)]
        status_received[0]=True
    def guard():
        require(node.ready() and node.graph_ok() and available_mib()>=2048,'GRAPH_SENSOR_RAM_GUARD')
        require([p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2'],'MOTOR_GRAPH_INVALID')
        require(not active,'ACTIVE_NAV_GOAL')
        d,st=node.snapshot()
        require('odom' in d and time.monotonic()-st.get('odom',0)<=1.7,'ODOM_STALE')
        tw=d['odom'].twist.twist
        require(math.hypot(tw.linear.x,tw.linear.y)<=.02 and abs(tw.angular.z)<=.03,'ROBOT_NOT_IDLE')
        pose=node.pose(); old=s['map_pose']
        require(math.hypot(pose[0]-old[0],pose[1]-old[1])<=.025 and abs(math.atan2(math.sin(pose[2]-old[2]),math.cos(pose[2]-old[2])))<=math.radians(1),'POSE_CHANGED')
        age=(node.get_clock().now().nanoseconds-s['stamp_ns'])/1e9
        require(0<=age<=10,'OBSERVATION_STALE')
    try:
        rclpy.init();node=search.SearchNode()
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        sub=node.create_subscription(GoalStatusArray,'/navigate_to_pose/_action/status',status_cb,qos)
        ex=SingleThreadedExecutor();ex.add_node(node);thread=threading.Thread(target=ex.spin,daemon=True);thread.start()
        end=time.monotonic()+15
        while time.monotonic()<end and not node.ready():time.sleep(.1)
        require(node.plan.wait_for_server(timeout_sec=3),'PLANNER_UNAVAILABLE')
        # No active goal is expected in this controlled, operator-owned session.
        # A new action server may not have published status yet; never execute motion.
        for g in goals:
            guard()
            candidate={k:v for k,v in g.items() if k!='nearest_observed_surface_xy_m'}
            ok,why=search.preflight_path(node,candidate)
            guard()
            row={'goal':g,'accepted':bool(ok),'reason':str(why)}
            result['route_checks'].append(row)
            print('OBSERVATION_ROUTE',json.dumps(row),flush=True)
        result['status']='OBSERVATION_ROUTE_PREFLIGHT_ONLY' if any(x['accepted'] for x in result['route_checks']) else 'NO_SAFE_OBSERVATION_ROUTE'
    except (Exception,KeyboardInterrupt) as e:
        result['status']='PREFLIGHT_BLOCKED';result['error']=repr(e)
    finally:
        result['nav_status_received']=status_received[0]
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('OBSERVATION_PREFLIGHT_COMPLETE',json.dumps(result),flush=True)
        if ex:ex.shutdown(timeout_sec=3)
        if thread:thread.join(timeout=3)
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    return 0 if result['status']=='OBSERVATION_ROUTE_PREFLIGHT_ONLY' else 2

if __name__=='__main__':raise SystemExit(main())
