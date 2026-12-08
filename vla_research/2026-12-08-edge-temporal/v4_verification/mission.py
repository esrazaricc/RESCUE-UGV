#!/usr/bin/env python3
"""Simulation-only closed loop; no cmd_vel publisher, no ground truth input."""
import argparse, json, math, os, signal, time, collections, subprocess, traceback
from pathlib import Path
import numpy as np
from PIL import Image as PILImage, ImageDraw
from policy import Policy,PROMPT,INTENTS,ACTIONS,state
from mission_core import Track,observation,Grid,candidates,path_safe,wrap,match_stationary,remember_terminal
from record_utils import decode,stamp,pose as odom_pose
from spin_policy import scan_gate,map_gate
from bootstrap_guard import sparse_unknown_spin,spin_allowed
from sahra_evidence import thermal_surface_evidence
from recovery import MapRefreshRequired,recoverable
from verification import Corroboration
ROOT=Path(__file__).parent

def main(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy,qos_profile_sensor_data
    from rclpy.action import ActionClient
    from rclpy.time import Time
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image,LaserScan
    from nav_msgs.msg import Odometry,OccupancyGrid
    from nav2_msgs.msg import Costmap
    from nav2_msgs.action import ComputePathToPose,FollowPath,Spin
    from action_msgs.msg import GoalStatusArray
    from tf2_ros import Buffer,TransformListener
    from ultralytics import YOLO
    import torch
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);policy=Policy();intent,lang=policy.intent(a.prompt)
    result={'prompt':a.prompt,'intent':intent,'language_scores':dict(zip(INTENTS,map(float,lang))),'status':'STARTED','steps':[],'simulation_only':True,'teacher_at_runtime':False,'depth_projection':'candidate only; RGB/depth registration and depth convention not independently validated','task_success_verified':False,'no_raw_motor_publisher':True}
    def save():
        p=out/'MISSION_REPORT.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
    def log(tag,**v):print(tag,json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)
    save();log('PROMPT',intent=intent,scores=result['language_scores'])
    if intent in ('STOP','UNSUPPORTED'):result['status']='NO_MOTION_INTENT';save();return 0
    if os.environ.get('RESCUE_SIM_SESSION')!='1' or not os.environ.get('GZ_PARTITION','').startswith('rescue_vla_'):raise RuntimeError('isolated simulation launcher required')
    torch.set_num_threads(3);device=0 if torch.cuda.is_available() else 'cpu';det=YOLO(str(ROOT/'arzu_best.pt'))
    if det.names!={0:'victim'}:raise RuntimeError('wrong YOLO weights')
    # Warm-up before subscribing/dispatching. No network or model download.
    det.predict(np.zeros((240,320,3),np.uint8),imgsz=640,conf=.65,classes=[0],device=device,verbose=False)
    result['device']=str(device)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=Node('rescue_hierarchical_vla',parameter_overrides=[Parameter('use_sim_time',Parameter.Type.BOOL,True)])
    stopped_flag=False
    def signal_handler(*_):
        nonlocal stopped_flag;stopped_flag=True
    signal.signal(signal.SIGINT,signal_handler);signal.signal(signal.SIGTERM,signal_handler)
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    thermal_buffer=collections.deque(maxlen=48);buffers={k:collections.deque(maxlen=48) for k in ('rgb','depth','lidar','odom')};last={};rx={};statuses={};subs=[];active=None;pending=None;buf=Buffer();listener=TransformListener(buf,node)
    topics={'rgb':(Image,'/rescue_ugv/camera'),'depth':(Image,'/rescue_ugv/depth'),'lidar':(LaserScan,'/rescue_ugv/scan'),'odom':(Odometry,'/model/rescue_ugv/odometry')}
    expected={'rgb':'rescue_ugv/chassis/front_camera','depth':'rescue_ugv/chassis/victim_depth_camera','lidar':'rescue_ugv/chassis/lidar','odom':'rescue_ugv/odom'}
    def cb(k,m):
        t=stamp(m)
        if t<=0 or m.header.frame_id!=expected[k]:return
        if buffers[k] and t<=buffers[k][-1][0]:return
        buffers[k].append((t,m));last[k]=m;rx[k]=time.monotonic()
    for k,(typ,topic) in topics.items():subs.append(node.create_subscription(typ,topic,lambda m,k=k:cb(k,m),qos_profile_sensor_data))
    def thermal_cb(msg):
        t=stamp(msg)
        if msg.header.frame_id=='rescue_ugv/chassis/thermal_camera' and t>0 and (not thermal_buffer or t>thermal_buffer[-1][0]):
            thermal_buffer.append((t,msg))
    subs.append(node.create_subscription(Image,'/rescue_ugv/thermal',thermal_cb,qos_profile_sensor_data))
    map_cadence={k:collections.deque(maxlen=128) for k in ('global','local','slam')}
    for k,typ,topic in [('global',Costmap,'/global_costmap/costmap_raw'),('local',Costmap,'/local_costmap/costmap_raw'),('slam',OccupancyGrid,'/map')]:
        def mapcb(m,k=k):
            t=stamp(m);w=time.monotonic()
            if k in last and t<=stamp(last[k]):return
            if k in last:map_cadence[k].append({'wall_gap_s':w-rx[k],'sim_gap_s':(t-stamp(last[k]))/1e9})
            last[k]=m;rx[k]=w
        subs.append(node.create_subscription(typ,topic,mapcb,qos))
    action_names=('navigate_to_pose','navigate_through_poses','follow_path','spin','backup','drive_on_heading','follow_waypoints','assisted_teleop','dock_robot','undock_robot')
    for k in action_names:subs.append(node.create_subscription(GoalStatusArray,'/'+k+'/_action/status',lambda m,k=k:statuses.update({k:[s.status for s in m.status_list]}),qos))
    planner=ActionClient(node,ComputePathToPose,'/compute_path_to_pose');follow=ActionClient(node,FollowPath,'/follow_path');spin=ActionClient(node,Spin,'/spin')
    def tick():rclpy.spin_once(node,timeout_sec=.05)
    def now():return node.get_clock().now().nanoseconds
    def wait(f,seconds,interrupt=True):
        end=time.monotonic()+seconds
        while not f.done() and time.monotonic()<end:
            if interrupt and stopped_flag:raise KeyboardInterrupt
            tick()
        if not f.done():raise RuntimeError('ACTION_FUTURE_TIMEOUT')
        return f.result()
    def graph():
        expected_pubs={'/model/rescue_ugv/cmd_vel':{'rescue_safety_watchdog_v2'},'/cmd_vel_smoothed':{'velocity_smoother'},'/cmd_vel':{'collision_monitor'},'/rescue_ugv/cmd_vel_request':{'rescue_nav2_watchdog_bridge'}}
        for topic,exp in expected_pubs.items():
            p=node.get_publishers_info_by_topic(topic)
            if len(p)!=1 or {x.node_name for x in p}!=exp:raise RuntimeError('GRAPH '+topic)
        src={x.node_name for x in node.get_publishers_info_by_topic('/cmd_vel_nav')}
        if not src or not src<={'controller_server','behavior_server'}:raise RuntimeError('GRAPH /cmd_vel_nav '+str(src))
        for topic,name in [('/cmd_vel_nav','velocity_smoother'),('/cmd_vel_smoothed','collision_monitor'),('/cmd_vel','rescue_nav2_watchdog_bridge'),('/rescue_ugv/cmd_vel_request','rescue_safety_watchdog_v2')]:
            if name not in {x.node_name for x in node.get_subscriptions_info_by_topic(topic)}:raise RuntimeError('GRAPH_SUB '+topic)
        for topic in ['/clock']+[v[1] for v in topics.values()]:
            if node.count_publishers(topic)!=1:raise RuntimeError('SENSOR_PUBLISHER_COUNT '+topic)
    def idle(except_action=None):return not any(s in (1,2,3) for k,v in statuses.items() if k!=except_action for s in v)
    def fresh(k,wall=2.5,sim=.8):
        if k not in last:raise RuntimeError('STALE '+k+' missing')
        wa=time.monotonic()-rx[k];sa=(now()-stamp(last[k]))/1e9
        if wa>wall or not -.1<=sa<=sim:raise RuntimeError(f'STALE {k} wall={wa:.3f}s sim={sa:.3f}s')
        return last[k]
    def yaw(q):return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
    def tfpose(frame='map'):
        t=buf.lookup_transform(frame,'rescue_ugv/chassis',Time());age=(now()-stamp(t))/1e9
        if not -.1<=age<=.7:raise RuntimeError('STALE_TF '+frame)
        v=t.transform.translation;q=t.transform.rotation;return (float(v.x),float(v.y),yaw(q))
    def grids():
        ret=[]
        for k,frame in [('global','map'),('slam','map'),('local','rescue_ugv/odom')]:
            m=fresh(k,7 if k=='slam' else 3,4 if k=='slam' else 2)
            if m.header.frame_id!=frame:raise RuntimeError('MAP_FRAME '+k)
            meta=m.info if k=='slam' else m.metadata;shape=(meta.height,meta.width) if k=='slam' else (meta.size_y,meta.size_x)
            if abs(yaw(meta.origin.orientation))>.001:raise RuntimeError('MAP_ROTATED')
            ret.append(Grid(np.asarray(m.data,dtype=np.int16 if k=='slam' else np.uint8).reshape(shape),meta.resolution,[meta.origin.position.x,meta.origin.position.y],k=='slam'))
        return ret
    def await_grids(seconds=15):
        # Only outside an active goal; never wait out a stale-map event during motion.
        if active is not None or pending is not None:raise RuntimeError('MAP_WAIT_WITH_ACTIVE_GOAL')
        end=time.monotonic()+seconds;err=None
        while time.monotonic()<end:
            if stopped_flag:raise KeyboardInterrupt
            tick()
            try:
                guard(stationary=True)
                return grids()
            except RuntimeError as e:
                err=str(e)
                if not err.startswith(('STALE ','STALE_TF ')):raise
        raise RuntimeError('MAP_REFRESH_TIMEOUT '+str(err))
    def spin_gates(p,op,gg):
        g,s,l=gg
        gates={name:map_gate(grid.a,grid.res,grid.origin,xy,grid.slam)
                for name,grid,xy in [('global',g,p[:2]),('slam',s,p[:2]),('local',l,op[:2])]}
        if not gates['slam']['ok'] and gates['global']['ok'] and gates['local']['ok']:
            try:
                sc=fresh('lidar')
                tr=buf.lookup_transform('rescue_ugv/chassis',sc.header.frame_id,Time.from_msg(sc.header.stamp)).transform
                v=tr.translation;q=tr.rotation
                geom=all(math.isfinite(x) for x in (v.x,v.y,v.z,q.x,q.y,q.z,q.w)) and math.hypot(v.x,v.y)<=.02 and abs(v.z-.12)<=.03 and abs(q.x)<=.01 and abs(q.y)<=.01 and abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)<=.01
                gates['sensor_support']=sparse_unknown_spin(gg,p,op,sc.ranges,sc.range_min,sc.range_max,sc.angle_increment,geom,(now()-stamp(sc))/1e9,time.monotonic()-rx['lidar'])
            except Exception as e:gates['sensor_support']={'ok':False,'reason':'EVIDENCE_UNAVAILABLE','error':repr(e)}
        return gates
    def grid_evidence(row,p,op,gg):
        for name,grid,xy in [('global',gg[0],p[:2]),('slam',gg[1],p[:2]),('local',gg[2],op[:2])]:
            np.savez_compressed(out/f"{row['step']:03d}_{name}_map.npz",grid=grid.a,res=grid.res,origin=grid.origin,xy=xy)
        row['spin_preflight']=spin_gates(p,op,gg)
        row['path_preflight']={name:{'clearance_m':grid.clearance(xy),'safe':bool(grid.safe(xy,clear))}
          for name,grid,xy,clear in [('global',gg[0],p[:2],1.15),('slam',gg[1],p[:2],.88),('local',gg[2],op[:2],.88)]}
        save()
    def guard(action=None,stationary=False):
        graph()
        if not idle(action):raise RuntimeError('OTHER_ACTION_ACTIVE')
        od=fresh('odom');p=odom_pose(od);sc=fresh('lidar');fresh('rgb');fresh('depth')
        if stationary and (abs(p[3])>.02 or abs(p[4])>.03):raise RuntimeError('ROBOT_NOT_STATIONARY')
        sg=scan_gate(sc.ranges,sc.range_min,sc.range_max,sc.angle_increment)
        if not sg['ok']:raise RuntimeError('LIDAR_GUARD '+str(sg))
        return tfpose()
    def stationary():
        end=time.monotonic()+20;first=None;anchor=None;last_t=-1
        while time.monotonic()<end:
            tick()
            try:
                p=odom_pose(fresh('odom'));t=stamp(last['odom'])
                if t<=last_t:continue
                last_t=t
                if not idle() or abs(p[3])>.02 or abs(p[4])>.03:first=None;continue
                if first is None or math.dist(anchor[:2],p[:2])>.02 or abs(wrap(anchor[2]-p[2]))>.03:first=t;anchor=p
                if t-first>=500_000_000:return True
            except RuntimeError:first=None
        return False
    def capture(after):
        end=time.monotonic()+50
        while time.monotonic()<end:
            if stopped_flag:raise KeyboardInterrupt
            tick();s=match_stationary(buffers,now(),after)
            if s:
                p=odom_pose(s['odom'][1]);r=decode(s['rgb'][1]);d=decode(s['depth'][1]);
                if r.shape!=(240,320,3) or d.shape!=(240,320):raise RuntimeError('RGBD_SHAPE')
                if abs(p[3])>.02 or abs(p[4])>.03:continue
                return s,r,d
        raise RuntimeError('RGBD_SYNC_TIMEOUT '+str({k:len(v) for k,v in buffers.items()}))
    def cancel():
        nonlocal pending,active
        if pending is not None:
            h=wait(pending,10,False);pending=None
            if h is not None and h.accepted:active=h
        if active is not None:
            wait(active.cancel_goal_async(),6,False);v=wait(active.get_result_async(),12,False);log('CANCEL_TERMINAL',status=int(v.status))
            if int(v.status) not in (4,5,6):raise RuntimeError('CANCEL_NOT_TERMINAL')
            active=None
        return stationary()
    map_recoveries=0
    def dispatch(client,goal,kind,points=None):
        nonlocal active,pending,map_recoveries
        anchor=guard(stationary=True);pending=client.send_goal_async(goal);active=wait(pending,8);pending=None
        if active is None or not active.accepted:active=None;return False
        f=active.get_result_async();end=time.monotonic()+90;next_check=0
        try:
            while not f.done():
                tick()
                if stopped_flag or time.monotonic()>end:raise RuntimeError('ACTION_INTERRUPTED_OR_TIMEOUT')
                if time.monotonic()>=next_check:
                    p=guard(kind);g,s,l=grids();op=tfpose('rescue_ugv/odom')
                    if kind=='spin':
                        if math.dist(p[:2],anchor[:2])>.05:raise RuntimeError('SPIN_DRIFT')
                        gates=spin_gates(p,op,(g,s,l))
                        if not spin_allowed(gates):
                            log('SPIN_LIVE_REJECT',gates=gates);raise RuntimeError('LIVE_SPIN_MAP_CLEARANCE')
                    elif not g.safe(p[:2],1.15) or not s.safe(p[:2],.88) or not l.safe(op[:2],.88):raise RuntimeError('LIVE_MAP_CLEARANCE')
                    if points is not None:
                        q=np.asarray(points);j=int(np.argmin(np.linalg.norm(q-np.asarray(p[:2]),axis=1)));remaining=np.vstack([p[:2],q[j:]])
                        if not path_safe(remaining,g,s):raise RuntimeError('LIVE_PATH_GUARD')
                    next_check=time.monotonic()+.25
            r=f.result();active=None
            if not stationary():raise RuntimeError('TERMINAL_NOT_STATIONARY')
            return r.status==4 and int(getattr(r.result,'error_code',0))==0
        except BaseException as e:
            verified=cancel()
            if recoverable(e,verified,stopped_flag,map_recoveries) and active is None and pending is None:
                map_recoveries+=1
                result['map_recoveries']=map_recoveries
                log('MOTION_CANCELLED_MAP_REFRESH',reason=str(e),count=map_recoveries,stationary=True)
                raise MapRefreshRequired(str(e)) from e
            raise
    def path_execute(c,attempt):
        from geometry_msgs.msg import PoseStamped
        p=guard(stationary=True);g=ComputePathToPose.Goal();g.goal=PoseStamped();g.goal.header.frame_id='map';g.goal.header.stamp=node.get_clock().now().to_msg();g.goal.pose.position.x=float(c['xy'][0]);g.goal.pose.position.y=float(c['xy'][1]);g.goal.pose.orientation.z=math.sin(c['yaw']/2);g.goal.pose.orientation.w=math.cos(c['yaw']/2);g.planner_id='GridBased';g.use_start=False
        h=wait(planner.send_goal_async(g),6)
        if h is None or not h.accepted:attempt['reason']='planner_goal_rejected';return None
        try:r=wait(h.get_result_async(),12)
        except BaseException:wait(h.cancel_goal_async(),5,False);raise
        if r.status!=4 or getattr(r.result,'error_code',0)!=0:attempt.update(reason='planner_failed',nav_status=int(r.status),error_code=int(getattr(r.result,'error_code',0)));return None
        path=r.result.path
        if path.header.frame_id!='map' or len(path.poses)<2:attempt['reason']='invalid_planner_path';return None
        points=[p[:2]]+[[v.pose.position.x,v.pose.position.y] for v in path.poses]+[c['xy']];globalg,slam,local=await_grids()
        q=guard(stationary=True)
        if math.dist(p[:2],q[:2])>.02 or abs(wrap(q[2]-p[2]))>.03:raise RuntimeError('PATH_START_CHANGED')
        if not path_safe(points,globalg,slam):attempt['reason']='path_clearance_or_length';return None
        if c.get('target') is not None:
            from mission_core import samples
            if min(math.dist(q,c['target']) for q in samples(points))<1.85:attempt['reason']='victim_standoff';return None
        op=tfpose('rescue_ugv/odom')
        if not local.safe(op[:2],.88):attempt['reason']='local_start_clearance';return None
        # Execute the exact audited path; no BT recovery or unaudited replanning.
        goal=FollowPath.Goal();goal.path=path;goal.controller_id='FollowPath';goal.goal_checker_id='general_goal_checker';goal.progress_checker_id='progress_checker'
        return dispatch(follow,goal,'follow_path',points)
    def spin_execute(c,attempt):
        g,s,l=await_grids();p=guard(stationary=True);op=tfpose('rescue_ugv/odom')
        if math.dist(p[:2],c['xy'])>.02 or abs(wrap(p[2]-(c['yaw']-c['delta'])))>.03:raise RuntimeError('SPIN_ANCHOR_CHANGED')
        gates=spin_gates(p,op,(g,s,l));attempt['gates']=gates
        if not spin_allowed(gates):attempt['reason']='spin_footprint_gate';return None
        log('SPIN_PREFLIGHT_PASS',gates=gates)
        goal=Spin.Goal();goal.target_yaw=float(c['delta']);goal.time_allowance.sec=30
        ok=dispatch(spin,goal,'spin');q=tfpose()
        return bool(ok and math.dist(p[:2],q[:2])<=.05 and abs(wrap(q[2]-p[2]-c['delta']))<=math.radians(5))
    track=Track();corroboration=Corroboration();visited=[];spun=[];fail=0;after=0;reported=False;start=time.monotonic();result['status']='RUNNING'
    try:
        deadline=time.monotonic()+100
        while time.monotonic()<deadline:
            if stopped_flag:raise KeyboardInterrupt
            tick()
            try:
                if all(c.server_is_ready() for c in (planner,follow,spin)):
                    guard(stationary=True);grids();break
            except Exception as e:result['startup_wait']=str(e)
        else:raise RuntimeError('STARTUP_NOT_READY '+str(result.get('startup_wait')))
        if not stationary():raise RuntimeError('INITIAL_STOP_NOT_VERIFIED')
        result['initial_odom_pose']=list(odom_pose(fresh('odom'))[:3]);result['initial_odom_stamp_ns']=stamp(last['odom']);save()
        for i in range(a.max_steps):
            if stopped_flag or time.monotonic()-start>a.max_minutes*60:break
            sample,rgb,depth=capture(after);after=sample['rgb'][0];p=guard(stationary=True)
            pred=det.predict(np.ascontiguousarray(rgb[:,:,::-1]),imgsz=640,conf=.65,classes=[0],max_det=20,device=device,verbose=False)[0]
            for _ in range(12):rclpy.spin_once(node,timeout_sec=0.0)
            boxes=[dict(xyxy=b,conf=float(c)) for b,c in zip(pred.boxes.xyxy.cpu().tolist(),pred.boxes.conf.cpu().tolist())]
            obs=observation(boxes,depth,p);n=track.update(obs,after);repeat=track.confirmed()
            row=dict(step=i,stamps_ns={k:int(t) for k,(t,m) in sample.items()},pose=list(p),boxes=boxes,candidate=obs,track_count=n,repeat_depth_evidence=repeat,execution='pending');result['steps'].append(row);save()
            tm=min(thermal_buffer,key=lambda x:abs(x[0]-sample['depth'][0])) if thermal_buffer else None
            row['sahra_surface_evidence']={'status':'THERMAL_NOT_SYNCED','motion_authorized':False}
            if tm is not None and abs(tm[0]-sample['depth'][0])<=20_000_000 and tm[0]>0 and 0<=now()-tm[0]<=600_000_000:
                # Verify the same stationary interval including thermal stamp; no ground truth.
                times=[t for t,_ in sample.values()]+[tm[0]]
                od=[(t,odom_pose(msg)) for t,msg in buffers['odom'] if min(times)-100_000_000<=t<=max(times)+100_000_000]
                if len(od)>=3 and od[0][0]<=min(times) and od[-1][0]>=max(times) and all(abs(o[3])<=.02 and abs(o[4])<=.03 and math.dist(o[:2],od[0][1][:2])<=.02 and abs(wrap(o[2]-od[0][1][2]))<=.03 for _,o in od):
                    try:
                        raw=decode(tm[1])
                        np.save(out/f'{i:03d}_thermal.npy',raw,allow_pickle=False)
                        ev=thermal_surface_evidence(raw,depth,boxes,p)
                        ev.update(thermal_stamp_ns=int(tm[0]),depth_sync_ms=abs(tm[0]-sample['depth'][0])/1e6)
                        row['sahra_surface_evidence']=ev
                    except Exception as e:row['sahra_surface_evidence']={'status':'EVIDENCE_ERROR','error':repr(e),'motion_authorized':False}
            supported,support_count,corroborated=corroboration.update(obs,row['sahra_surface_evidence'],row['stamps_ns'])
            confirmed=repeat and corroborated
            dist=obs['distance'] if confirmed else None
            # Evidence may withhold distance from the learned policy; it does not choose a goal.
            st=state(obs['conf'] if obs else 0,n,dist,obs['bearing'] if obs else 0,fail,i,reported);scores=policy.scores(lang,st);act=ACTIONS[int(scores.argmax())]
            row.update(thermal_support=supported,corroborated_frames=support_count,identity_corroborated=confirmed,action=act,scores=dict(zip(ACTIONS,map(float,scores))))
            save();log('VLA_DECISION',step=i,action=act,score=float(scores.max()),track=n,distance=dist,identity_corroborated=confirmed)
            log('SAHRA_EVIDENCE',step=i,**row['sahra_surface_evidence'])
            np.save(out/f'{i:03d}_depth.npy',depth,allow_pickle=False);sc=sample['lidar'][1];np.savez_compressed(out/f'{i:03d}_lidar.npz',ranges=np.asarray(sc.ranges),angle_min=sc.angle_min,angle_increment=sc.angle_increment,range_min=sc.range_min,range_max=sc.range_max);row['odom']=odom_pose(sample['odom'][1]);row['source']='policy_execution_not_expert';
            image=PILImage.fromarray(rgb);image.save(out/f'{i:03d}_rgb.png');draw=ImageDraw.Draw(image)
            for b in boxes:draw.rectangle(b['xyxy'],outline='lime',width=2);draw.text((b['xyxy'][0],max(0,b['xyxy'][1]-12)),f"{b['conf']:.2f}",fill='lime')
            image.save(out/f'{i:03d}_boxes.png')
            if act=='STOP':row['execution']='stopped';result['status']='STOP_POLICY';break
            if act=='VERIFY':row['execution']='fresh_stationary_observation';fail=fail+1 if n>=3 and not confirmed else 0;save();continue
            if act=='REPORT':
                if not confirmed or (intent=='FIND_APPROACH_REPORT' and (dist is None or dist>2.3)):
                    row['execution']='report_veto_unconfirmed_or_not_close';fail+=1;continue
                if intent=='FIND_APPROACH_REPORT':
                    row['execution']='report_blocked_unvalidated_approach';result['status']='LOCALIZATION_CALIBRATION_REQUIRED';save();break
                result['victim_candidate']={'map_xy_estimate':obs['xy'],'camera_depth_lower_quantile_m':dist,'robot_map_pose':list(p),'confidence':obs['conf'],'consistent_frames':n,'ground_truth_confirmed':False,'location_uncertainty':'unvalidated projection and box depth','sahra_surface_evidence':row['sahra_surface_evidence']};reported=True;row['execution']='candidate_reported';result['status']='CANDIDATE_REPORTED';log('VICTIM_CANDIDATE',**result['victim_candidate']);break
            if act=='APPROACH':
                row['execution']='approach_blocked_unvalidated_projection';result['status']='LOCALIZATION_CALIBRATION_REQUIRED';save();break
            globalg,slam,local=await_grids()
            q=guard(stationary=True)
            if math.dist(p[:2],q[:2])>.02 or abs(wrap(q[2]-p[2]))>.03:raise RuntimeError('OBSERVATION_POSE_CHANGED')
            p=q;target=obs['xy'] if act=='APPROACH' else None
            if not visited:visited.append(p[:2])
            # Current observed pose is real; rejected intentions are NOT observations.
            if not spun or all(math.dist(p[:2],v[:2])>.05 or abs(wrap(p[2]-v[2]))>.05 for v in spun):
                spun.append(p)
            cs=candidates(p,globalg,slam,visited,spun,target)
            grid_evidence(row,p,tfpose('rescue_ugv/odom'),(globalg,slam,local))
            scores2=policy.rank([c['features'] for c in cs]) if cs else []
            row['ranked_candidates']=len(cs);executed=False;row['candidate_attempts']=[]
            refresh_required=False
            for j in np.argsort(scores2)[::-1][:10]:
                c=cs[int(j)];c['target']=target
                attempt={'candidate':c,'score':float(scores2[int(j)]),'reason':'pending'}
                row['candidate_attempts'].append(attempt);row['selected_candidate']=c;row['candidate_score']=attempt['score'];save()
                try:
                    if c['kind']=='spin':ok=spin_execute(c,attempt)
                    else:ok=path_execute(c,attempt)
                except MapRefreshRequired as e:
                    q=tfpose();attempt.update(reason='cancelled_stale_global',error=str(e),terminal_pose=list(q))
                    remember_terminal(visited,spun,p,q)
                    row['execution']='cancelled_stale_global';refresh_required=True;save();break
                if ok is None:
                    log('CANDIDATE_REJECT',step=i,**attempt);save();continue
                # Record measured terminal pose only after actual dispatch.
                q=tfpose()
                remember_terminal(visited,spun,p,q)
                attempt['reason']='succeeded' if ok else 'controller_failed'
                attempt['terminal_pose']=list(q)
                row['execution']=attempt['reason'];executed=bool(ok);save();break
            if refresh_required:
                # No retry of old goal; wait while stationary, discard track and take a new observation.
                await_grids(15);track.clear();corroboration.clear();after=max(after,now());save();continue
            if row['execution']=='pending':row['execution']='no_safe_candidate'
            if executed:fail=0;track.clear();corroboration.clear()
            else:fail+=1
            after=max(after,now());save()
            if not executed and fail<3:
                until=now()+1_000_000_000; wall_end=time.monotonic()+12
                while now()<until and time.monotonic()<wall_end and not stopped_flag:tick()
            if fail>=3:result['status']='NO_SAFE_PROGRESS';break
        else:result['status']='STEP_LIMIT'
        if result['status']=='RUNNING':result['status']='TIME_LIMIT_OR_INTERRUPT'
    except (Exception,KeyboardInterrupt) as e:
        result['status']='SAFE_ABORT';result['error']=repr(e)
        if result['steps'] and result['steps'][-1]['execution']=='pending':result['steps'][-1]['execution']='aborted_before_verified_completion'
        traceback.print_exc()
    finally:
        try:
            result['final_stationary']=cancel()
            if result['final_stationary']:
                result['final_odom_pose']=list(odom_pose(fresh('odom'))[:3]);result['final_odom_stamp_ns']=stamp(last['odom'])
        except Exception as e:result['final_stationary']=False;result['cancel_error']=repr(e)
        result['map_cadence']={k:list(v) for k,v in map_cadence.items()};save();log('MISSION_END',status=result['status'],final_stationary=result['final_stationary'],report=str(out/'MISSION_REPORT.json'));node.destroy_node();rclpy.shutdown()
    return 2  # research candidate never constitutes verified mission success

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--prompt',default=PROMPT);p.add_argument('--max-steps',type=int,default=36);p.add_argument('--max-minutes',type=float,default=20);a=p.parse_args();raise SystemExit(main(a))
