#!/usr/bin/env python3
"""One bounded observation move in operator-owned Gazebo fixture, not victim approach.
Requires fresh stationary verification, known route, exclusive session and explicit opt-in.
No direct velocity publisher, no training-label approval, no ground-truth decision inputs.
"""
import argparse, json, math, os, sys, threading, time
from pathlib import Path
import numpy as np
from rescue_observation_preflight_v1 import load_evidence, geometry, require
from rescue_verify_localize_v1 import available_mib, TOPICS

MAX_PATH=.70
MAX_DISPLACEMENT=.70
MIN_SURFACE=1.40

def yawdiff(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))
def bounded(pose,anchor,points):
    xy=np.asarray(pose[:2],float)
    return (np.isfinite(pose).all() and np.linalg.norm(xy-np.asarray(anchor[:2]))<=MAX_DISPLACEMENT
            and np.min(np.linalg.norm(points[:,:2]-xy,axis=1))>=MIN_SURFACE)

def choose(anchor,points):
    goals=geometry(anchor,points)
    require(bool(goals),'NO_OBSERVATION_GOAL')
    g=max(goals,key=lambda x:x['nearest_observed_surface_xy_m'])
    require(g['nearest_observed_surface_xy_m']>=1.5,'GOAL_SURFACE_CLEARANCE')
    require(np.min(np.linalg.norm(points[:,:2]-np.asarray(anchor[:2]),axis=1))>=MIN_SURFACE+MAX_PATH,'START_SURFACE_CLEARANCE')
    return {**g,'max_route_length_m':MAX_PATH}

def selftest():
    pts=np.array([[2.2,-.1,0],[2.3,.1,0],[2.4,0,0]])
    g=choose([0,0,0],pts)
    assert abs(math.hypot(g['x'],g['y'])-.5)<1e-8 and g['max_route_length_m']==.7
    assert bounded([g['x'],g['y'],g['yaw']],[0,0,0],pts)
    assert not bounded([.71,0,0],[0,0,0],pts)
    assert not bounded([float('nan'),0,0],[0,0,0],pts)
    try:choose([0,0,0],pts-.5);raise AssertionError('unsafe starting clearance')
    except RuntimeError:pass
    print('OBSERVATION_EXECUTE_SELFTEST_OK 5',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--report',type=Path);ap.add_argument('--execute-sim',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return 0
    if not a.report or not a.execute_sim:ap.error('fresh --report and --execute-sim required')
    require(os.environ.get('RESCUE_SIM_ROUTE_V63')=='0' and os.environ.get('RESCUE_SIM_ESCAPE_V64')=='0','STRICT_ROUTE_ENV_REQUIRED')
    require(available_mib()>=2048,'LOW_RAM')
    s,points,overlap=load_evidence(a.report);anchor=s['map_pose'];g=choose(anchor,points)
    output=a.report.parent/'OBSERVATION_EXECUTE.json'
    require(not output.exists(),'REPORT_ALREADY_USED')
    r={'status':'STARTED','source_report':str(a.report),'goal':g,'anchor':anchor,'overlap':overlap,'purpose':'new observation only','motion_authorized_for_approach':False,'registration_validated':False,'localization_validated':False,'approved_training_samples':0,'depth_gate_bypassed':False,'terminal_verified':False,'odometry_stopped_verified':False,'limits':{'path_m':MAX_PATH,'displacement_m':MAX_DISPLACEMENT,'observed_surface_clearance_m':MIN_SURFACE,'wall_timeout_s':45}}
    sys.path[:0]=[str(Path.home()/'rescue_ugv'),str(Path.home()/'fusion_v3_dev')]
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
        require(bounded(p,anchor,points) and r['goal_error_m']<=.20 and r['baseline_m']>=.30 and r['goal_yaw_error_rad']<=.35,'OBSERVATION_POSE_NOT_REACHED')
        r['status']='OBSERVATION_MOVE_SUCCEEDED'
    except (Exception,KeyboardInterrupt) as e:r['status']='OBSERVATION_MOVE_BLOCKED';r['error']=repr(e)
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
    return 0 if r['status']=='OBSERVATION_MOVE_SUCCEEDED' else 2

if __name__=='__main__':raise SystemExit(main())
