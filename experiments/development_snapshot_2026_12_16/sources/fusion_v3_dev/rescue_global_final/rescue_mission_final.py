#!/usr/bin/env python3
"""Bounded Gazebo-only execution of freshly validated global-guide prefixes.
No direct motor publisher; no victim arrival claim from aerial hypotheses.
"""
import argparse, json, math, subprocess, sys, time, threading, signal, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from mission_exploration_policy import conservative_plans
from mission_graph_policy import graph_plans, graph_selected, graph_progress, migrate_a7, MODE
from mission_partial_policy import PARTIAL, partial_ok, partial_state, migrate_a6
from rescue_local_policy import MapGuard, local_shift
from staging_heading_policy import arrival_heading
from mission_progress_policy import classify, CONTINUE
from stop_region_policy import point_report, STOP_MARGIN_M
from mission_target_policy import ordered_plans, deferred_after_attempt, same_target_no_progress

from mission_rotation_policy import eligible, rotation_state, ROTATION_REPLAN, MAX_ROTATION_REPLANS

from mission_transit_policy import epoch_history, selected_state, transit_decision, progress_state, MAX_SWITCHES

BASE=Path(__file__).resolve().parent
MISSION_ROOT=Path.home()/'fusion_v3_dev'

def need(ok,why):
    if not ok: raise RuntimeError(why)
def load(p): return json.loads(Path(p).read_text())
def save(p,o):
    p=Path(p); t=p.with_suffix('.tmp');t.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');t.replace(p)
def ram(): return int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])/1024
def emit(tag,o): print(tag,json.dumps(o,allow_nan=False),flush=True)
def angle(x):return abs(math.atan2(math.sin(x),math.cos(x)))
def dxy(a,b):return math.dist(a[:2],b[:2])
def world(p,reg):
    tr=reg['world_from_map']; a=math.radians(tr['yaw_deg']);c,s=math.cos(a),math.sin(a)
    return (np.array([[c,-s],[s,c]])@np.asarray(p[:2])+np.asarray(tr['xy_m'])).tolist()
def match(rows,anchor):
    found=[r for r in rows if dxy(r['world_xy_m'],anchor)<=.50]
    need(len(found)==1,'AERIAL_TARGET_ASSOCIATION_UNCERTAIN');return found[0]
def path_distance(p,points):
    q=np.asarray(p[:2]);v=np.asarray(points);a=v[:-1];b=v[1:];d=b-a
    u=np.clip(np.sum((q-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
    z=a+u[:,None]*d;i=int(np.argmin(np.linalg.norm(z-q,axis=1)))
    return float(np.linalg.norm(z[i]-q)),np.vstack((q,z[i],v[i+1:]))
def standoff(points,targets,minimum=1.8):
    return all(path_distance(t,points)[0]>=minimum for t in targets)
def repeat(q,visited):return any(dxy(q,v)<.45 for v in visited)

def wait_stationary_tf(idle, probe, transient, timeout=30., stable=.5,
                       clock=time.monotonic, sleep=time.sleep):
    """Bounded stationary-only gate; never reuse a cached transform."""
    deadline=clock()+timeout; since=None; last='NOT_IDLE'
    while clock()<deadline:
        if idle():
            try:
                probe()
            except transient as e:
                since=None;last=str(e)
            else:
                if since is None:since=clock()
                if clock()-since>=stable:return
        else:
            since=None;last='NOT_IDLE'
        sleep(.1)
    raise RuntimeError('STATIONARY_TF_NOT_READY:'+last)

def check_resume(guard,pose,op,now):
    need(now>guard['clock_ns'] and dxy(pose,guard['pose'])<=.25 and dxy(op,guard['odom'])<=.25
         and angle(pose[2]-guard['pose'][2])<=math.radians(10)
         and angle(op[2]-guard['odom'][2])<=math.radians(10),'RESUME_SESSION_OR_POSE_CHANGED')

class Runtime:
    """One SearchNode, TF buffer, executor and FollowPath client for the mission."""
    def __init__(self):
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.action import ActionClient
        from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy,qos_profile_sensor_data
        from action_msgs.msg import GoalStatusArray
        from geometry_msgs.msg import Twist
        from nav2_msgs.action import FollowPath
        sys.path.insert(0,str(Path.home()/'rescue_ugv'))
        import rescue_nav2_otonom_arama as s
        self.rclpy=rclpy;self.s=s;self.node=self.ex=self.th=None
        self.statuses={};self.command_samples={};self.subs=[]
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        try:
            self.node=s.SearchNode();node=self.node
            qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
            def cb(k,msg):self.statuses[k]=[bytes(x.goal_info.goal_id.uuid).hex() for x in msg.status_list if x.status in (1,2,3)]
            self.subs=[node.create_subscription(GoalStatusArray,'/'+k+'/_action/status',lambda m,k=k:cb(k,m),qos) for k in ('navigate_to_pose','navigate_through_poses','follow_waypoints','follow_path','spin','backup','drive_on_heading','assisted_teleop','dock_robot','undock_robot')]
            def command_cb(k,m):self.command_samples[k]=(time.monotonic(),float(m.linear.x),float(m.angular.z))
            # Never subscribe to the exclusive watchdog request channel.
            self.cmd_topics=('/cmd_vel_nav','/cmd_vel_smoothed','/cmd_vel','/model/rescue_ugv/cmd_vel')
            self.subs.extend(node.create_subscription(Twist,k,lambda m,k=k:command_cb(k,m),qos_profile_sensor_data) for k in self.cmd_topics)
            self.follow=ActionClient(node,FollowPath,'/follow_path')
            self.ex=SingleThreadedExecutor();self.ex.add_node(node);self.th=threading.Thread(target=self.ex.spin,daemon=True);self.th.start()
            emit('MISSION_RUNTIME_CREATED',{'node':node.get_name(),'persistent_tf':True,'request_channel_observed':False})
        except BaseException:
            self.close();raise
    def close(self):
        if self.ex:self.ex.shutdown(timeout_sec=3)
        if self.th:self.th.join(timeout=3)
        if self.node:self.node.destroy_node()
        if self.rclpy.ok():self.rclpy.shutdown()

def segment(a,runtime):
    from rclpy.time import Time
    from tf2_ros import TransformException
    from lifecycle_msgs.srv import GetState
    from nav2_msgs.action import FollowPath
    s=runtime.s;node=runtime.node;statuses=runtime.statuses;command_samples=runtime.command_samples;follow=runtime.follow
    rep={'status':'STARTED','arrived_count':0,'semantic_confirmed':False,'checks':[],'snapshot':str(a.snapshot),'error':None,'final_idle_verified':False}
    handle=pending=future=None;chosen=None
    def health():
        return node.ready() and node.graph_ok() and ram()>=1800 and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2'] and not any(v for k,v in list(statuses.items()) if k!='follow_path')
    def idle_raw():
        if not health() or any(list(statuses.values())):return False
        data,seen=node.snapshot();v=data['odom'].twist.twist;z=[v.linear.x,v.linear.y,v.angular.z]
        return all(math.isfinite(x) for x in z) and time.monotonic()-seen['odom']<1.7 and math.hypot(*z[:2])<=.02 and abs(z[2])<=.03
    last_idle_diagnostic=[0.0]
    def idle():
        # Keep the original gate intact; diagnostics never authorize motion.
        ok=idle_raw()
        now=time.monotonic()
        if not ok and now-last_idle_diagnostic[0]>=2.0:
            last_idle_diagnostic[0]=now
            try:
                data,seen=node.snapshot()
                v=data['odom'].twist.twist if 'odom' in data else None
                emit('IDLE_GATE_REJECTED', {
                    'sensor_ready':node.ready(), 'graph_ok':node.graph_ok(),
                    'available_ram_mib':ram(),
                    'sensor_age_s':{k:now-seen[k] if k in seen else None for k in ('map','scan','odom','frame')},
                    'active_actions':dict(statuses),
                    'motor_publishers':[p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')],
                    'request_subscribers':[p.node_name for p in node.get_subscriptions_info_by_topic('/rescue_ugv/cmd_vel_request')],
                    'graph_publishers':{k:[p.node_name for p in node.get_publishers_info_by_topic(k)] for k in ('/clock','/cmd_vel','/rescue_ugv/cmd_vel_request','/rescue_ugv/scan','/model/rescue_ugv/odometry')},
                    'linear_m_s':math.hypot(v.linear.x,v.linear.y) if v is not None else None,
                    'angular_rad_s':v.angular.z if v is not None else None,
                })
            except Exception as e:
                print('IDLE_GATE_DIAGNOSTIC_ERROR',type(e).__name__,str(e),flush=True)
        return ok
    def wait_idle():
        end=time.monotonic()+8;since=None
        while time.monotonic()<end:
            if idle():
                since=since or time.monotonic()
                if time.monotonic()-since>=.5:return True
            else:since=None
            time.sleep(.1)
        return False
    def tf(parent,child):
        t=node.buffer.lookup_transform(parent,child,Time());p=t.transform.translation;q=t.transform.rotation
        stamp=int(t.header.stamp.sec)*10**9+int(t.header.stamp.nanosec);now=node.get_clock().now().nanoseconds
        if not (stamp>0 and abs(now-stamp)<=2_500_000_000):raise TransformException('TF_STALE:'+parent)
        return {'translation':[p.x,p.y,p.z],'quat':[q.x,q.y,q.z,q.w]}
    def pose_from_tf(parent):
        t=tf(parent,'rescue_ugv/chassis');return (*t['translation'][:2],float(Rotation.from_quat(t['quat']).as_euler('xyz')[2]))
    def odom():return pose_from_tf('rescue_ugv/odom')
    def map_pose():return pose_from_tf('map')
    def tf_probe():
        map_pose();odom();tf('map','rescue_ugv/odom')
    def stationary_gate(timeout=30.):
        wait_stationary_tf(idle,tf_probe,TransformException,timeout=timeout)

    cache=[None,None]
    def grid_data():
        m=node.snapshot()[0]['map'];need(m.header.frame_id=='map','INVALID_MAP_FRAME');i=m.info;g=np.asarray(m.data,dtype=np.int16).reshape(i.height,i.width);o=[i.origin.position.x,i.origin.position.y];yaw=s.yaw_of(i.origin.orientation)
        if m is not cache[0]:cache[:]=[m,MapGuard(g,float(i.resolution),o,yaw)]
        return g,float(i.resolution),o,np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
    def stop():
        nonlocal handle,pending,future
        rep['final_idle_verified']=False
        if pending is not None:
            need(s.await_future(pending,8),'GOAL_ACCEPTANCE_UNRESOLVED');handle=pending.result();pending=None
            if handle is not None and not handle.accepted:handle=None
        if handle is not None:
            future=future or handle.get_result_async()
            if not future.done():s.await_future(handle.cancel_goal_async(),6)
            need(s.await_future(future,10) and future.result() is not None,'GOAL_TERMINAL_UNRESOLVED')
            rr=future.result();code=int(rr.status);need(code in (4,5,6),'NONTERMINAL_ACTION');rep['action_status']=code;rep['action_error_code']=int(getattr(rr.result,'error_code',0));rep['action_error_msg']=str(getattr(rr.result,'error_msg',''));handle=None
        need(wait_idle(),'IDLE_UNVERIFIED');stationary_gate(8.);rep['final_pose']=list(node.pose());rep['final_odom_pose']=list(odom());rep['final_idle_verified']=True;return rep.get('action_status')
    try:
        need(a.execute_sim and a.same_session,'SIM_ONLY_EXPLICIT');need(ram()>=2600,'LOW_RAM_BEFORE_START')
        meta=load(a.snapshot/'capture/MAP_REPORT.json');reg=load(a.snapshot/'REGISTRATION_GEOMETRY_V1_REPORT.json');report=load(a.snapshot/'HEADING_REPORT.json');rows=load(a.snapshot/'AERIAL_MAP_PREVIEW.json')['candidates']
        need(reg['status']=='GEOMETRY_CANDIDATE' and report['source']==a.snapshot.name and report['motion_authorized'] is False,'INVALID_SNAPSHOT')
        targets=[r['candidate_map_xy_m'] for r in rows]
        anchor=load(a.state).get('anchor_world_xy') if a.state.exists() else None
        state=load(a.state) if a.state.exists() else {};visited=state.get('visited_world_xy',[]);deferred=state.get('deferred_world_xy',[]);previous_anchor=anchor;failed_targets=[]
        node.pose=map_pose
        for name in ('bt_navigator','controller_server','planner_server','collision_monitor','velocity_smoother','slam_toolbox'):
            c=node.create_client(GetState,'/'+name+'/get_state');need(c.wait_for_service(timeout_sec=5),'LIFECYCLE_MISSING:'+name);f=c.call_async(GetState.Request());need(s.await_future(f,5) and f.result() is not None and f.result().current_state.id==3,'LIFECYCLE_NOT_ACTIVE:'+name);node.destroy_client(c)
        stationary_gate();emit('STATIONARY_TF_READY',{'map_pose':list(node.pose()),'odom_pose':list(odom())});pose=node.pose();oldyaw=Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2];now=node.get_clock().now().nanoseconds
        need(0<=now-int(meta['receipt_clock_ns'])<=300_000_000_000 and dxy(pose,meta['map_chassis_xyz'])<=.25 and angle(pose[2]-oldyaw)<=math.radians(10),'SNAPSHOT_ANCHOR_CHANGED_OR_STALE')
        if state.get('resume_guard'):check_resume(state['resume_guard'],pose,odom(),now)
        wp=world(pose,reg);rep['start_pose']=list(pose);rep['start_odom_pose']=list(odom());rep['start_world_xy']=wp
        # Every segment, including migration, must start from a currently verified stationary location.
        grid_data();need(cache[1].check([pose[:2],pose[:2]]) and point_report(cache[1],pose,targets)['verified'],'CURRENT_STOP_ZONE_UNVERIFIED')
        if visited:need(dxy(wp,visited[-1])<=.60,'REGISTRATION_OR_POSE_DISCONTINUITY')
        if anchor is not None:target=match(rows,anchor);rep['target_id']=target['frame_local_id']
        ranked=conservative_plans(*grid_data(),pose,report, candidate_ok=lambda tid,q: point_report(cache[1],q,targets,STOP_MARGIN_M)["verified"] and not repeat(world(q,reg),epoch_history(state,next(v["world_xy_m"] for v in rows if v["frame_local_id"]==tid),wp)+[wp]))
        ranked=ordered_plans(ranked,rows,anchor)
        rep['conservative_supported_targets']=[r['id'] for r in ranked]
        emit('CONSERVATIVE_GUIDE_TARGETS',{'ids':rep['conservative_supported_targets']})
        # Once a candidate is selected, persist world association; never silently switch victims.
        nearby=[r for r in rows if dxy(pose,r['candidate_map_xy_m'])<=2.3]
        if nearby:
            near=min(nearby,key=lambda r:dxy(pose,r['candidate_map_xy_m']))
            rep.update(status='NEAR_HYPOTHESIS_REQUIRES_GROUND_VERIFICATION',target_id=near['frame_local_id'],target_world_xy=near['world_xy_m']);stop();return 0
        need(follow.wait_for_server(timeout_sec=5) and node.plan.wait_for_server(timeout_sec=5),'ACTION_MISSING')
        captured=[];original=s.validate_full_route
        def capture(n,p,c):
            ok,detail=original(n,p,c)
            if not ok:return ok,detail
            pts=[list(n.pose()[:2])]+[[q.pose.position.x,q.pose.position.y] for q in p.poses]+[[c['x'],c['y']]]
            if not detail.get('known_footprint_verified') or detail.get('escape_used') or detail.get('minimum_clearance_m',0)<1 or detail.get('route_length_m',999)>6:return False,{'reason':'STRICT_ROUTE_REQUIRED'}
            grid_data()
            if not cache[1].check(pts) or not standoff(pts,targets):return False,{'reason':'SLAM_OR_STANDOFF_REJECTED'}
            terminal=[point_report(cache[1],q,targets,STOP_MARGIN_M) for q in (pts[-2],pts[-1])]
            if not all(t['verified'] for t in terminal):
                emit('STAGING_STOP_REGION_REJECTED',{'regions':terminal})
                return False,{'reason':'STAGING_STOP_REGION_UNSAFE','regions':terminal}
            detail=dict(detail,terminal_regions=terminal)
            captured[:]=[p,pts,detail];return ok,detail
        s.validate_full_route=capture
        def try_goals(r,goals):
            for c in goals:
                if r.get("guide_mode")!=MODE and repeat(world([c['x'],c['y']],reg),epoch_history(state,next(v['world_xy_m'] for v in rows if v['frame_local_id']==r['id']),wp)+[wp]):
                    rep.setdefault('skipped_revisited',0);rep['skipped_revisited']+=1;continue
                need(idle(),'PREFLIGHT_IDLE_LOST');captured.clear();ok,why=s.preflight_path(node,c);rep['checks'].append({'id':r['id'],'goal':c,'accepted':bool(ok),'reason':why})
                if ok and captured:
                    try:
                        tangent=arrival_heading([[q.pose.position.x,q.pose.position.y] for q in captured[0].poses])
                    except ValueError as e:
                        rep['checks'].append({'id':r['id'],'goal':c,'accepted':False,'reason':str(e)});continue
                    adjusted=dict(c,yaw=tangent,original_staging_yaw=c['yaw'])
                    need(idle(),'STAGING_REPLAN_NOT_IDLE');captured.clear()
                    ok,why=s.preflight_path(node,adjusted)
                    if ok and captured:
                        pp=captured[0].poses;lastq=pp[-1].pose.orientation
                        try:
                            tang2=arrival_heading([[q.pose.position.x,q.pose.position.y] for q in pp])
                            finalyaw=float(Rotation.from_quat([lastq.x,lastq.y,lastq.z,lastq.w]).as_euler('xyz')[2])
                            ok=angle(tang2-tangent)<=.25 and angle(finalyaw-tangent)<=.05
                            if not ok:why='STAGING_PATH_HEADING_MISMATCH'
                        except ValueError:ok=False;why='STAGING_PATH_HEADING_UNCERTAIN'
                    else:ok=False
                    rep['checks'].append({'id':r['id'],'goal':adjusted,'accepted':bool(ok),'reason':why})
                    if ok:
                        emit('STAGING_HEADING_ALIGNED',{'original_yaw':c['yaw'],'arrival_yaw':tangent,'difference_deg':math.degrees(angle(tangent-c['yaw']))})
                        return (r,adjusted)
            return None
        try:
            rep['ordinary_candidate_counts']={r['id']:len(r['goals']) for r in ranked}
            rep['target_attempts']=[]
            need(idle() and ram()>=2600,'GLOBAL_GRAPH_NOT_IDLE_OR_RAM')
            scan=node.snapshot()[0]['scan']
            gp,diag=graph_plans(*grid_data(),pose,rows,reg,state,scan.range_max)
            rep['global_graph_diagnostic']=diag;emit('GLOBAL_GRAPH_DIAGNOSTIC',diag)
            need(idle() and dxy(node.pose(),pose)<=.10 and angle(node.pose()[2]-pose[2])<=math.radians(5),'GLOBAL_GRAPH_POSE_CHANGED')
            for r in gp+ranked:
                row=next(v for v in rows if v['frame_local_id']==r['id'])
                if state.get('target_switches',0)>=MAX_SWITCHES and previous_anchor is not None and dxy(previous_anchor,row['world_xy_m'])>.50:
                    rep.setdefault('target_switch_budget_skips',[]).append(r['id']);continue
                if dxy(pose,row['candidate_map_xy_m'])<=2.3:
                    rep.update(status='NEAR_HYPOTHESIS_REQUIRES_GROUND_VERIFICATION',target_id=r['id'],target_world_xy=row['world_xy_m']);stop();return 0
                chosen=try_goals(r,r['goals'])
                rep['target_attempts'].append({'id':r['id'],'world_xy_m':row['world_xy_m'],'guide_mode':r['guide_mode'],'candidate_count':len(r['goals']),'accepted':bool(chosen)})
                if chosen:break
                failed_targets.append(row['world_xy_m'])
            if not chosen:emit('GLOBAL_GRAPH_EXHAUSTED',{'reason':diag['reason'],'arrived_count':0})
        finally:s.validate_full_route=original
        if not chosen:rep['status']='NO_VERIFIED_FORWARD_PREFIX';stop();return 2
        r,c=chosen;target=next(v for v in rows if v['frame_local_id']==r['id']);anchor=(anchor if anchor is not None and dxy(anchor,target['world_xy_m'])<=.50 else target['world_xy_m']);deferred=deferred_after_attempt(deferred,previous_anchor,anchor,failed_targets);rep['deferred_world_xy']=deferred;emit('TARGET_SELECTED',{'id':r['id'],'world_xy_m':anchor,'deferred_world_xy':deferred,'arrived_count':0});rep.update(target_id=r['id'],target_world_xy=anchor,guide_mode=r['guide_mode'],goal=c,hypothesis_length_m=r['hypothesis_length_m'],route_safety=captured[2],checked_path_xy=captured[1])
        state=selected_state(state,anchor,wp)
        if r['guide_mode']==MODE:state=graph_selected(state,rep)
        else:state=dict(state,graph_commitment=None)
        rep["epoch_visited_before"]=state["epoch_visited_world_xy"];rep["target_switches"]=state["target_switches"]
        path,pts,_=captured;plan_tf=tf('map','rescue_ugv/odom');op=odom();need(idle() and dxy(node.pose(),pose)<=.10 and angle(node.pose()[2]-pose[2])<=math.radians(5),'FINAL_DISPATCH_GUARD');grid_data();need(cache[1].check(pts) and standoff(pts,targets),'FINAL_MAP_GUARD');need(all(point_report(cache[1],q,targets,STOP_MARGIN_M)['verified'] for q in (pts[-2],pts[-1])),'FINAL_STAGING_REGION_GUARD')
        g=FollowPath.Goal();g.path=path;g.controller_id='FollowPath';g.goal_checker_id='general_goal_checker'
        if hasattr(g,'progress_checker_id'):g.progress_checker_id='progress_checker'
        # Follow exactly the path that passed the checks, not an independently replanned BT route.
        rep['status']='FOLLOWING_VERIFIED_PREFIX';save(a.result,rep);emit('GLOBAL_EXEC_GOAL',c);pending=follow.send_goal_async(g);need(s.await_future(pending,8),'GOAL_ACCEPT_TIMEOUT');handle=pending.result();pending=None
        if handle is None or not handle.accepted:handle=None;raise RuntimeError('GOAL_REJECTED')
        future=handle.get_result_async();own=bytes(handle.goal_id.uuid).hex();start=time.monotonic();progress=start;last=op;travel=0.;prev=op;reason=None;trace=[];rep['command_trace']=trace;last_trace=-1.
        while not future.done():
            need(health(),'SENSOR_GRAPH_RAM_OR_OTHER_ACTION');need(not any(v!=own for v in statuses.get('follow_path',[])),'OTHER_FOLLOW_PATH_ACTION')
            p=node.pose();o=odom();travel+=dxy(o,prev);prev=o;need(travel<=6.5,'TRAVEL_BOUND');dev,remaining=path_distance(p,pts);grid_data();shift=local_shift(remaining,plan_tf,tf('map','rescue_ugv/odom'))
            if time.monotonic()-start-last_trace>=.5:
                last_trace=time.monotonic()-start;sample={'elapsed_s':last_trace,'pose':list(p),'odom_pose':list(o),'commands':{}}
                for k,(at,v,w) in list(command_samples.items()):
                    if math.isfinite(v) and math.isfinite(w):sample['commands'][k]={'age_s':time.monotonic()-at,'v':v,'w':w}
                trace.append(sample)
                if len(trace)%10==1:save(a.result,rep)
            remaining_ok=bool(cache[1].check(remaining)); standoff_ok=bool(standoff(remaining,targets))
            causes=[k for k,bad in [('PATH_DEVIATION',dev>.25),('TF_SHIFT',shift>.15),('MAP_GUARD',not remaining_ok),('STANDOFF',not standoff_ok)] if bad]
            if causes:
                reason='LOCAL_ROUTE_REPLAN';rep['guard']={'deviation_m':dev,'local_shift_m':shift,'causes':causes,'remaining_map_verified':remaining_ok,'remaining_standoff_verified':standoff_ok};emit('ROUTE_CANCEL_GUARD',rep['guard']);break
            if dxy(o,last)>=.10 or angle(o[2]-last[2])>=math.radians(10):last=o;progress=time.monotonic()
            if time.monotonic()-progress>20 or time.monotonic()-start>90:reason='PROGRESS_OR_TIME_BOUND';break
            time.sleep(.1)
        if future.done():
            try:rep['action_result_observed_pose']=list(node.pose());rep['action_result_observed_odom_pose']=list(odom())
            except TransformException as e:rep['action_result_pose_error']=str(e)
        code=stop();endp=rep['final_pose'];endworld=world(endp,reg);rep.update(final_world_xy=endworld,odometry_travel_m=travel,net_motion_m=dxy(rep['start_pose'],endp),estimated_target_range_m=dxy(endp,target['candidate_map_xy_m']))
        # Final idle and actual stop-zone checks are independent of controller success.
        grid_data();dev,_=path_distance(endp,pts)
        details=point_report(cache[1],endp,targets)
        details['map_guard_verified']=bool(cache[1].check([endp[:2],endp[:2]]))
        details['path_deviation_m']=dev
        if dev>.25:details['reasons'].append('PATH_DEVIATION')
        if not details['map_guard_verified'] and not details['reasons']:details['reasons'].append('MAP_GUARD_DISAGREEMENT')
        safe=bool(details['verified'] and details['map_guard_verified'] and dev<=.25)
        details['verified']=safe;rep['final_stop_diagnostic']=details
        emit('FINAL_STOP_DIAGNOSTIC',details)
        rep['final_stop_zone_verified']=safe;rep['final_path_deviation_m']=dev
        rep['endpoint_error_m']=dxy(endp,[c['x'],c['y']]);rep['endpoint_yaw_error_rad']=angle(endp[2]-c['yaw']);rep['net_odom_motion_m']=dxy(rep['start_odom_pose'],rep['final_odom_pose'])
        rep['cancel_reason']=reason
        rep['status']=classify(rep,reason,safe)
        if partial_ok(rep):
            save(a.state,partial_state(rep,state,node.get_clock().now().nanoseconds));rep['status']=PARTIAL
            emit(PARTIAL,{'net_odom_motion_m':rep['net_odom_motion_m'],'arrived_count':0});return 0
        if eligible(rep,reason,safe):
            count=int(state.get('rotation_replans',0))+1
            if count>MAX_ROTATION_REPLANS:
                rep['status']='ROTATION_REPLAN_BUDGET_EXHAUSTED';return 2
            new_state=dict(state,**rotation_state(rep,state,node.get_clock().now().nanoseconds,count))
            save(a.state,new_state);rep['status']=ROTATION_REPLAN
            rep['rotation_replans']=count
            emit(ROTATION_REPLAN,{'attempt':count,'maximum':MAX_ROTATION_REPLANS,'yaw_delta_deg':math.degrees(angle(rep['final_odom_pose'][2]-rep['start_odom_pose'][2])),'net_odom_motion_m':rep['net_odom_motion_m'],'arrived_count':0})
            return 0
        if rep['status']=='PREFIX_REPLAN_AFTER_MOTION' and any(k in rep.get('guard',{}).get('causes',[]) for k in ('MAP_GUARD','STANDOFF','PATH_DEVIATION')):
            rep['status']='ROUTE_GUARD_REJECTED';return 2
        if rep['status'] in CONTINUE and rep.get('guide_mode')==MODE:
            try:new_state=graph_progress(rep,state,node.get_clock().now().nanoseconds)
            except ValueError as e:
                rep['status']='GLOBAL_GRAPH_TRANSIT_UNVERIFIED';rep['graph_progress_error']=str(e);return 2
            save(a.state,new_state);emit('GLOBAL_GRAPH_PROGRESS',{'site_world_xy':c['site_world_xy'],'site_kind':c['site_kind'],'commitment':new_state['graph_commitment'],'net_odom_motion_m':rep['net_odom_motion_m'],'arrived_count':0});return 0
        if rep['status'] in CONTINUE:
            decision=transit_decision(rep,state['epoch_visited_world_xy'])
            rep['history_decision']=decision
            emit('HISTORY_DECISION',{'decision':decision,'world_displacement_m':dxy(wp,endworld),'target_gain_m':dxy(wp,anchor)-dxy(endworld,anchor)})
            if decision not in ('NEW_POSITION','SHORT_FORWARD_PROGRESS'):
                rep['status']='REPEATED_POSITION_STOP';return 2
            save(a.state,progress_state(rep,state,node.get_clock().now().nanoseconds))
            emit('MISSION_PROGRESS',{'status':rep['status'],'endpoint_error_m':rep['endpoint_error_m'],'net_odom_motion_m':rep['net_odom_motion_m'],'arrived_count':0})
            return 0
        return 2
    except (Exception,KeyboardInterrupt) as e:
        rep['error']=f'{type(e).__name__}: {e}';rep['status']='EXECUTION_STOPPED'
        if node is not None:
            try:stop()
            except Exception as stop_error:rep['status']='STOP_SESSION_REQUIRED';rep['stop_error']=str(stop_error)
        return 2
    finally:
        save(a.result,rep);emit('GLOBAL_EXEC_RESULT',{k:rep[k] for k in ('status','error','stop_error','cancel_reason','guard','action_status','action_error_code','final_idle_verified','endpoint_error_m','net_odom_motion_m','estimated_target_range_m','final_stop_zone_verified','arrived_count','target_id') if k in rep})

def main():
    import fcntl
    # Explicitly prohibit legacy relaxed sim-only modes.
    os.environ['RESCUE_SIM_ROUTE_V63']='0';os.environ['RESCUE_SIM_ESCAPE_V64']='0';os.environ['RESCUE_SIM_BACKUP']='0'
    from types import SimpleNamespace
    ap=argparse.ArgumentParser(description='Persistent simulation-only mission runtime, phase 1')
    ap.add_argument('--resume-mission',type=Path);ap.add_argument('--fresh',action='store_true');ap.add_argument('--same-session',action='store_true');ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--max-segments',type=int,default=8);a=ap.parse_args()
    if not a.execute_sim or not a.same_session or not 1<=a.max_segments<=20 or (bool(a.resume_mission)==a.fresh):ap.error('choose --resume-mission PATH or --fresh; explicit --same-session --execute-sim; max-segments 1..20')
    lock=open(MISSION_ROOT/'.rescue_mission_runtime.lock','a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:ap.error('Another persistent mission is running')
    out=MISSION_ROOT/'persistent_mission_runs'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);state=out/'STATE.json';results=[];summary={'status':'STARTED','arrived_count':0,'segments':results,'architecture':'persistent_runtime_FINAL'};runtime=None;print('PERSISTENT_MISSION_DIR',out,flush=True)
    try:
        if a.resume_mission:
            prior=a.resume_mission.resolve();m=load(prior);old=load(prior.parent/'STATE.json');last=m['segments'][-1];meta=load(Path(last['snapshot'])/'capture/MAP_REPORT.json')
            if m.get('architecture')=='persistent_runtime_A7':migrated=migrate_a7(m,old,meta)
            elif m.get('architecture')=='persistent_runtime_A6':migrated=migrate_a6(m,old,meta)
            else:raise ValueError('RESUME_REQUIRES_VERIFIED_A6_OR_A7')
            save(state,migrated);summary['resumed_from']=str(prior);emit('MISSION_MIGRATED',{'status':migrated['migration'],'arrived_count':0})
        need(ram()>=2600,'LOW_RAM_BEFORE_START');runtime=Runtime()
        for i in range(a.max_segments):
            need(ram()>=2600,'LOW_RAM_BEFORE_SNAPSHOT');snap=out/f'snapshot_{i:02d}'
            # Collect read-only evidence, keeping execution node and TF buffer alive.
            subprocess.run([sys.executable,'-u',str(BASE/'registration_snapshot_v1.py'),'--out',str(snap)],cwd=BASE,check=True,timeout=200)
            subprocess.run([sys.executable,'-u',str(BASE/'rescue_heading_audit.py'),'--snapshot',str(snap),'--out',str(snap/'HEADING_REPORT.json')],cwd=BASE,check=True,timeout=150)
            result=out/f'SEGMENT_{i:02d}.json'
            code=segment(SimpleNamespace(snapshot=snap,result=result,state=state,execute_sim=True,same_session=True),runtime)
            r=load(result);results.append(r);summary['status']=r['status'];save(out/'MISSION_REPORT.json',summary)
            if r['status']=='NEAR_HYPOTHESIS_REQUIRES_GROUND_VERIFICATION' and r.get('final_idle_verified') is True:
                # No new motion while collecting close-range RGB/thermal/depth evidence.
                ground=out/'ground_verification';feed=out/'GROUND_LIVE_TRACK.json'
                try:
                    subprocess.run([sys.executable,'-u',str(BASE/'rescue_verify_observer.py'),'--out',str(ground),'--live-feed',str(feed),'--frames','12','--timeout','60'],cwd=BASE,check=True,timeout=75)
                    summary['ground_report']=str(ground/'GROUND_LIVE_REPORT.json');summary['status']='GROUND_EVIDENCE_CAPTURED_REQUIRES_ASSOCIATION'
                except (Exception,KeyboardInterrupt) as e:
                    summary['status']='GROUND_EVIDENCE_UNAVAILABLE';summary['ground_error']=str(e)
                break
            if code or r['status'] not in CONTINUE | {ROTATION_REPLAN,PARTIAL}:break
            # Keep the original bounded no-progress gate; no endless retries.
            if len(results)>=3 and all(x.get("guide_mode")=="CONSERVATIVE_AERIAL" for x in results[-3:]) and same_target_no_progress(results):summary['status']='GLOBAL_GUIDE_NO_PROGRESS';break
        else:summary['status']='SEGMENT_BUDGET_EXHAUSTED'
    except (Exception,KeyboardInterrupt) as e:summary['status']='MISSION_STOPPED';summary['error']=str(e);emit('MISSION_STOP_REASON',{'error':str(e)})
    finally:
        if runtime:
            try:runtime.close()
            except Exception as e:summary['runtime_close_error']=str(e);summary['status']='STOP_SESSION_REQUIRED'
        save(out/'MISSION_REPORT.json',summary);emit('GLOBAL_MISSION_RESULT',{'status':summary['status'],'arrived_count':0,'segments':len(results),'report':str(out/'MISSION_REPORT.json')});lock.close()
    return 0 if summary['status']=='GROUND_EVIDENCE_CAPTURED_REQUIRES_ASSOCIATION' else 2
if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    raise SystemExit(main())
