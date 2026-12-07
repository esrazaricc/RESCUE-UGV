"""Bounded simulation staging with live overhead position and odom-frame FollowPath.
Never publishes motor commands or transforms; no robot/victim model pose reads.
"""
import copy, hashlib, json, math, os, sys, threading, time, subprocess
from collections import deque, Counter
from pathlib import Path
import cv2
import numpy as np
from localize import detect, decode, check_camera, route_preview, stamp, yaw, angle
from stage_geometry import clearance, check_path, rot, emit, BASE, ROOT, SPAWN, candidate
from fusion_policy import disagreement, known_route, recoverable, recovery_progress, MAX_REPLANS
from v5_policy import candidates, resume_match
from terminal_policy import terminal_candidates, terminal_verified, STAGE_RADIUS

ODOM='rescue_ugv/odom'; CHASSIS='rescue_ugv/chassis'

def select_heading(axis, reference):
    options=[angle(axis),angle(axis+math.pi)]
    return min(options,key=lambda a:abs(angle(a-reference)))

def transform(p, origin, heading):return np.asarray(origin)+rot(heading)@np.asarray(p)
def anchor_for(xy, wyaw, oxy, oyaw):
    theta=angle(wyaw-oyaw)
    return np.asarray(xy)-rot(theta)@np.asarray(oxy),theta

def samples_on_path(points):
    return np.concatenate([np.linspace(a,b,max(2,math.ceil(np.linalg.norm(b-a)/.025)+1)) for a,b in zip(points,points[1:])])

class CostAudit:
    def __init__(self,cm,frame='map'):
        if cm.header.frame_id!=frame:raise RuntimeError('COSTMAP_FRAME')
        m=cm.metadata;self.res=float(m.resolution);self.origin=np.array([m.origin.position.x,m.origin.position.y]); self.grid=np.asarray(cm.data,dtype=np.uint8).reshape(m.size_y,m.size_x)
        if self.res<=0 or abs(yaw(m.origin.orientation))>.001:raise RuntimeError('COSTMAP_GEOMETRY')
        self.dist=cv2.distanceTransform(np.pad((self.grid!=254).astype('uint8'),1,constant_values=1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]*self.res-math.sqrt(2)*self.res
    def known_at(self,p):
        gx,gy=(np.asarray(p)-self.origin)/self.res
        radius=(math.hypot(.58,.57)+self.res/4)/self.res
        h,w=self.grid.shape
        if not np.isfinite([gx,gy]).all() or gx-radius<0 or gy-radius<0 or gx+radius>=w or gy+radius>=h:return False
        c0=max(0,math.floor(gx-radius));c1=min(w,math.ceil(gx+radius)+1)
        r0=max(0,math.floor(gy-radius));r1=min(h,math.ceil(gy+radius)+1)
        rr,cc=np.nonzero(self.grid[r0:r1,c0:c1]==255)
        dx=np.maximum(np.abs(cc+c0+.5-gx)-.5,0);dy=np.maximum(np.abs(rr+r0+.5-gy)-.5,0)
        return not bool(np.any(np.hypot(dx,dy)<=radius))
    def stop_ok(self,p):
        if not self.known_at(p):return False
        x,y=np.floor((np.asarray(p)-self.origin)/self.res).astype(int)
        return bool(self.grid[y,x]<253 and self.dist[y,x]>=1.15)
    def verify(self,points):
        samples=samples_on_path(points)
        xy=np.floor((samples-self.origin)/self.res).astype(int);x,y=xy.T
        if not ((x>=0)&(y>=0)&(x<self.grid.shape[1])&(y<self.grid.shape[0])).all():return False,0.
        d=self.dist[y,x]; good=(self.grid[y,x]<253).all() and d.min()>=.85 and d[-1]>=1.15 and all(self.known_at(p) for p in samples)
        return bool(good),float(d.min())

def main():
    mode=os.environ.get('RESCUE_PREFLIGHT_ONLY','1')
    if mode not in ('0','1'):raise RuntimeError('INVALID_PREFLIGHT_MODE')
    preflight_only=mode=='1'
    resume=os.environ.get('RESCUE_RESUME','0')
    if resume not in ('0','1'):raise RuntimeError('INVALID_RESUME_MODE')
    if resume!='0':raise RuntimeError('V53_FRESH_SESSION_REQUIRED')
    cp=None
    emit('V5_MODE',preflight_only=preflight_only,resume=bool(cp),max_replans=MAX_REPLANS,shift_limit_m=.15)
    world=ROOT/'sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf'
    if hashlib.sha256(world.read_bytes()).hexdigest()!=json.loads((BASE/'physics_manifest.json').read_text())['new_world_sha256']:raise RuntimeError('WORLD_HASH_MISMATCH')
    emit('CAMERA_POSE_PASS',pose=check_camera())
    sys.path.insert(0,str(ROOT)); import rescue_nav2_otonom_arama as m
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.time import Time
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy,qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from nav2_msgs.msg import Costmap
    from nav2_msgs.action import ComputePathToPose, FollowPath
    from action_msgs.msg import GoalStatusArray
    os.environ['RESCUE_SIM_ROUTE_V63']='1';os.environ['RESCUE_SIM_ESCAPE_V64']='0'
    rclpy.init();node=m.SearchNode();ex=SingleThreadedExecutor();ex.add_node(node)
    # Dedicated executor for large aerial images and their matching odometry.
    aerial_node=Node('rescue_aerial_sync_v2')
    aerial_ex=SingleThreadedExecutor();aerial_ex.add_node(aerial_node)
    queues={k:deque(maxlen=12) for k in ('rgb','depth')}; odoms=deque(maxlen=512)
    lk=threading.Lock();raw=[None,0.];local_raw=[None,0.];statuses={};subs=[];counts=Counter();last_rx={};last_gap={};last_ns={};last_sim_gap={};last_diag=0.
    def receive(k,msg):
        now=time.monotonic()
        with lk:
            counts[k]+=1
            if k in last_rx:last_gap[k]=now-last_rx[k]
            last_rx[k]=now
            ns=stamp(msg)
            if k in last_ns:last_sim_gap[k]=(ns-last_ns[k])/1e9
            last_ns[k]=ns
            (odoms if k=='odom' else queues[k]).append((stamp(msg),now,msg))
    aerial_qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)
    subs.append(aerial_node.create_subscription(Odometry,'/model/rescue_ugv/odometry',lambda a:receive('odom',a),aerial_qos))
    def diag(force=False):
        nonlocal last_diag
        now=time.monotonic()
        if force or now-last_diag>=2:
            with lk:
                emit('AERIAL_STREAM',counts=dict(counts),last_rx_age_s={k:round(now-v,3) for k,v in last_rx.items()},raw_gap_s={k:round(v,3) for k,v in last_gap.items()},raw_stamp_gap_sim_s={k:round(v,3) for k,v in last_sim_gap.items()},last_stamp_ns=dict(last_ns))
            last_diag=now
    def cmrecv(msg,target):
        with lk:target[:]=[msg,time.monotonic()]
    camera_mode=os.environ.get('RESCUE_CAMERA_MODE','ros')
    native_errors=[];native_camera=None
    if camera_mode=='native':
        from native_camera import subscribe
        def native_fail(k,e):
            with lk: native_errors.append((k,e))
            emit('NATIVE_CAMERA_ERROR',kind=k,error=e)
        native_camera=subscribe(receive,native_fail)
        emit('CAMERA_TRANSPORT',mode='native_gz',ros_image_bridge=False)
    elif camera_mode=='ros':
        # Discover actual publisher QoS instead of requesting BEST_EFFORT unconditionally.
        for k in queues:
            until=time.monotonic()+12;pubs=[]
            while time.monotonic()<until:
                pubs=aerial_node.get_publishers_info_by_topic('/aerial/'+k)
                if len(pubs)==1:break
                time.sleep(.1)
            if len(pubs)!=1:raise RuntimeError('CAMERA_PUBLISHER_COUNT:'+k)
            rel=pubs[0].qos_profile.reliability
            if rel not in (ReliabilityPolicy.RELIABLE,ReliabilityPolicy.BEST_EFFORT):raise RuntimeError('CAMERA_QOS_UNKNOWN:'+k)
            cq=QoSProfile(depth=10,reliability=rel)
            subs.append(aerial_node.create_subscription(Image,'/aerial/'+k,lambda a,k=k:receive(k,a),cq))
            emit('CAMERA_TRANSPORT',mode='ros',kind=k,reliability=rel.name,publisher=pubs[0].node_name)
    else:raise RuntimeError('CAMERA_MODE_INVALID')
    aerial_th=threading.Thread(target=aerial_ex.spin,daemon=True);aerial_th.start()
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
    subs.append(node.create_subscription(Costmap,'/global_costmap/costmap_raw',lambda msg:cmrecv(msg,raw),qos))
    subs.append(node.create_subscription(Costmap,'/local_costmap/costmap_raw',lambda msg:cmrecv(msg,local_raw),qos))
    for name in ('navigate_to_pose','navigate_through_poses','follow_path','spin','backup','follow_waypoints'):
        subs.append(node.create_subscription(GoalStatusArray,'/'+name+'/_action/status',lambda a,n=name:statuses.update({n:[s.status for s in a.status_list]}),qos))
    follow=ActionClient(node,FollowPath,'/follow_path');th=threading.Thread(target=ex.spin,daemon=True);th.start();handle=None;pending=None
    last_stamp=-1;last_obs=None;cm_cache=[None,None];prior=None
    def idle():return not any(s in (1,2,3) for a in list(statuses.values()) for s in a)
    def graph():return node.graph_ok() and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2'] and (not native_errors and all(node.count_publishers('/aerial/'+k)==(0 if camera_mode=='native' else 1) for k in queues))
    def align():
        t=node.buffer.lookup_transform('map',ODOM,Time()).transform
        return np.array([t.translation.x,t.translation.y]),yaw(t.rotation)
    def odom():
        d,s=node.snapshot();o=d['odom'];p=o.pose.pose
        if o.header.frame_id!=ODOM or o.child_frame_id!=CHASSIS:raise RuntimeError('ODOM_FRAME')
        return np.array([p.position.x,p.position.y]),yaw(p.orientation)
    def observe():
        nonlocal last_stamp,last_obs,prior
        with lk: rr=list(queues['rgb']); dd=list(queues['depth']); oo=list(odoms)
        diag()
        if not dd or not oo:return last_obs
        for ts,rt,rm in reversed(rr):
            if ts<=last_stamp or ts<=0 or time.monotonic()-rt>4:continue
            ds,dt,dm=min(dd,key=lambda a:abs(a[0]-ts));ot,orr,om=min(oo,key=lambda a:abs(a[0]-ts))
            if max(abs(ds-ts),abs(ot-ts),abs(ot-ds))>70_000_000 or abs(ds-ts)>20_000_000:
                with lk:counts['sync_poll_reject']+=1
                continue
            if time.monotonic()-dt>4 or time.monotonic()-orr>4:
                with lk:counts['age_poll_reject']+=1
                continue
            sim_age=(node.get_clock().now().nanoseconds-ts)/1e9
            if not -.2<=sim_age<=2.0:
                with lk:counts['stamp_poll_reject']+=1
                continue
            if om.header.frame_id!=ODOM or om.child_frame_id!=CHASSIS:raise RuntimeError('ODOM_FRAME')
            last_stamp=ts;det=detect(decode(rm,'rgb'),decode(dm,'depth'));p=om.pose.pose;oxy=np.array([p.position.x,p.position.y]);oy=yaw(p.orientation)
            if prior is None:
                # Restart after a small in-place turn: still require near-spawn position.
                if cp is not None:
                    if not resume_match(cp,det['xy'],det['axis_yaw_rad'],oxy,oy,ts):raise RuntimeError('V5_RESUME_CHECKPOINT_MISMATCH')
                    reference=angle(cp['heading']+angle(oy-cp['odom_yaw']))
                    emit('V5_RESUME_MATCH',reference=reference,stamp_ns=ts,independent_heading=False)
                else:
                    if np.linalg.norm(oxy)>.10 or abs(oy)>.35 or np.linalg.norm(np.array(det['xy'])-SPAWN)>.15:raise RuntimeError('NEAR_SPAWN_REQUIRED')
                    reference=oy
                    emit('AERIAL_INITIAL_HEADING',reference=reference,source='known_spawn_heading_plus_odom',independent_heading=False)
            else:reference=angle(prior['heading']+angle(oy-prior['odom_yaw']))
            heading=select_heading(det['axis_yaw_rad'],reference)
            if abs(angle(heading-reference))>.45:raise RuntimeError('AERIAL_AXIS_DISAGREEMENT')
            tw=om.twist.twist
            obs=dict(det,odom_linear_speed=math.hypot(tw.linear.x,tw.linear.y),odom_angular_speed=abs(tw.angular.z),stamp_ns=ts,received=rt,odom_xy=oxy.tolist(),odom_yaw=oy,heading=heading,heading_reference=reference,rgb_depth_skew_ms=abs(ds-ts)/1e6,odom_skew_ms=abs(ot-ts)/1e6)
            with lk:counts['accepted']+=1
            last_obs=prior=obs;emit('AERIAL_TRACK',**obs);break
        return last_obs
    def fresh_obs():
        a=observe()
        if a is None or time.monotonic()-a['received']>4 or not -.2<=(node.get_clock().now().nanoseconds-a['stamp_ns'])/1e9<=2.0:
            diag(True);raise RuntimeError('AERIAL_STALE')
        return a
    def new_observation(after,timeout=15):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            a=observe()
            if a and a['stamp_ns']>after and time.monotonic()-a['received']<=.8 and -.2<=(node.get_clock().now().nanoseconds-a['stamp_ns'])/1e9<=2.0:return a
            time.sleep(.06)
        diag(True);raise RuntimeError('NEW_AERIAL_FRAME_MISSING')
    def qualify_stream():
        end=time.monotonic()+60;prev=None;after=last_stamp;gaps=[]
        while time.monotonic()<end:
            if not node.ready() or not graph() or not idle():raise RuntimeError('STREAM_QUALIFICATION_GUARD')
            a=observe()
            if a and a['stamp_ns']>after and time.monotonic()-a['received']<=.8:
                after=a['stamp_ns'];r=a['received']
                if prev is not None:
                    gap=r-prev
                    gaps=(gaps+[gap]) if gap<=3.2 else []
                    emit('AERIAL_CADENCE',gap_s=round(gap,3),consecutive_good=len(gaps))
                prev=r
                if len(gaps)>=4:
                    emit('AERIAL_STREAM_PASS',max_gap_s=max(gaps),samples=5);return
            time.sleep(.06)
        diag(True);raise RuntimeError('AERIAL_STREAM_NOT_READY_NO_MOTION')
    def audit():
        with lk:cm,rt=raw
        if cm is None or time.monotonic()-rt>4:raise RuntimeError('GLOBAL_COSTMAP_STALE')
        age=(node.get_clock().now().nanoseconds-stamp(cm))/1e9
        if age<-.2 or age>4:raise RuntimeError('GLOBAL_COSTMAP_STAMP_STALE')
        if cm is not cm_cache[0]:cm_cache[:]=[cm,CostAudit(cm)]
        return cm_cache[1]
    def stopped():
        end=time.monotonic()+7;since=None
        while time.monotonic()<end:
            d,s=node.snapshot();o=d.get('odom')
            if o is not None and time.monotonic()-s['odom']<1.2 and math.hypot(o.twist.twist.linear.x,o.twist.twist.linear.y)<.02 and abs(o.twist.twist.angular.z)<.03:
                since=since or time.monotonic()
                if time.monotonic()-since>.8:return True
            else:since=None
            time.sleep(.1)
        return False
    def wait(f,sec):
        if not m.await_future(f,sec):raise RuntimeError('ACTION_TIMEOUT')
        return f.result()
    def stationary_anchor():
        if not stopped():raise RuntimeError('STOP_NOT_VERIFIED')
        stopped_at=time.monotonic();deadline=stopped_at+20;seen=set();rows=[];after=last_stamp
        while time.monotonic()<deadline:
            a=observe()
            if not node.ready() or not graph() or not idle():raise RuntimeError('STATIONARY_GUARD')
            if a and a['stamp_ns']>after and a['stamp_ns'] not in seen and a['received']>stopped_at and time.monotonic()-a['received']<4:
                if a['odom_linear_speed']>=.02 or a['odom_angular_speed']>=.03:raise RuntimeError('MOVING_AERIAL_SAMPLE')
                seen.add(a['stamp_ns']);rows.append(a)
                if len(rows)==3:break
            time.sleep(.08)
        if len(rows)!=3:raise RuntimeError('STATIONARY_AERIAL_SAMPLES_MISSING')
        pts=np.array([a['xy'] for a in rows]);center=np.median(pts,axis=0)
        if np.max(np.linalg.norm(pts-center,axis=1))>.12 or max(abs(angle(a['heading']-rows[-1]['heading'])) for a in rows)>.20:raise RuntimeError('AERIAL_NOT_STATIONARY')
        a=rows[-1];o,oy=odom()
        if any(np.linalg.norm(np.array(r['odom_xy'])-o)>.05 or abs(angle(r['odom_yaw']-oy))>.05 for r in rows):raise RuntimeError('STATIONARY_ODOM_SPREAD')
        if np.linalg.norm(o-np.array(a['odom_xy']))>.05 or abs(angle(oy-a['odom_yaw']))>.05:raise RuntimeError('ODOM_NOT_STATIONARY')
        T,Y=anchor_for(center,a['heading'],a['odom_xy'],a['odom_yaw']);emit('AERIAL_REANCHOR',xy=center.tolist(),heading=a['heading'],odom_to_aerial_xy=T.tolist(),odom_to_aerial_yaw=Y)
        return T,Y,center
    def to_odom_path(path,t,y,goal_yaw):
        p=copy.deepcopy(path);p.header.frame_id=ODOM;p.header.stamp=node.get_clock().now().to_msg()
        for q in p.poses:
            pos=q.pose.position;xy=rot(-y)@(np.array([pos.x,pos.y])-t);a=angle(yaw(q.pose.orientation)-y)
            q.header.frame_id=ODOM;q.header.stamp=p.header.stamp;pos.x,pos.y=map(float,xy);q.pose.orientation.x=q.pose.orientation.y=0.;q.pose.orientation.z=math.sin(a/2);q.pose.orientation.w=math.cos(a/2)
        a=angle(goal_yaw-y);p.poses[-1].pose.orientation.z=math.sin(a/2);p.poses[-1].pose.orientation.w=math.cos(a/2)
        return p
    def cost_snapshot(box,frame):
        with lk: cm,rx=box
        if cm is None or time.monotonic()-rx>3:raise RuntimeError(frame+'_COSTMAP_RX_STALE')
        age=(node.get_clock().now().nanoseconds-stamp(cm))/1e9
        if not -.2<=age<=2.:raise RuntimeError(frame+'_COSTMAP_STAMP_STALE')
        return cm,CostAudit(cm,frame),age

    def check_map_pose(a):
        gc,ga,g_age=cost_snapshot(raw,'map')
        lc,la,l_age=cost_snapshot(local_raw,ODOM)
        # Lookup transform at the actual time of each costmap. Never silently
        # fall back to latest or extrapolate if transform history is insufficient.
        gt=node.buffer.lookup_transform('map',ODOM,Time(nanoseconds=stamp(gc)))
        t=gt.transform
        # Robot is stationary, checked against odom and all aerial samples.
        o,oy=odom()
        p=transform(o,[t.translation.x,t.translation.y],yaw(t.rotation))
        tf_ns=stamp(gt)
        if abs(tf_ns-stamp(gc))>50_000_000:raise RuntimeError('COSTMAP_TF_STAMP_MISMATCH')
        # Also require a recent latest transform (not just buffered history).
        latest=node.buffer.lookup_transform('map',ODOM,Time())
        tf_age=(node.get_clock().now().nanoseconds-stamp(latest))/1e9
        if not -.3<=tf_age<=.5:raise RuntimeError('LATEST_TF_STALE:'+str(round(tf_age,3)))
        lt=latest.transform
        p_now=transform(o,[lt.translation.x,lt.translation.y],yaw(lt.rotation))
        if np.linalg.norm(p_now-p)>.05 or abs(angle(yaw(lt.rotation)-yaw(t.rotation)))>.035:
            raise RuntimeError('MAP_ALIGNMENT_UNSTABLE')
        def details(c,pos):
            ix,iy=np.floor((np.asarray(pos)-c.origin)/c.res).astype(int)
            if not (0<=ix<c.grid.shape[1] and 0<=iy<c.grid.shape[0]):
                return dict(known=False,clearance_m=None,stop_ok=False)
            return dict(known=c.known_at(pos),clearance_m=float(c.dist[iy,ix]),stop_ok=c.stop_ok(pos))
        gd=details(ga,p);ld=details(la,o)
        d=float(np.linalg.norm(np.asarray(a['xy'])-np.asarray(candidate['endpoint_xy'])))
        aerial_clear=float(clearance(a['xy']))
        good=bool(gd['stop_ok'] and ld['stop_ok'] and aerial_clear>=1.27 and d<=.20)
        return dict(stamp_ns=a['stamp_ns'],world_xy=a['xy'],distance_m=d,aerial_clearance_m=aerial_clear,
                    global_map=gd,local_map=ld,global_stamp_ns=stamp(gc),local_stamp_ns=stamp(lc),
                    global_age_sim_s=g_age,local_age_sim_s=l_age,latest_tf_age_sim_s=tf_age,
                    map_xy=p.tolist(),odom_xy=o.tolist(),safe_and_in_region=good)

    def stationary_guard(ref_o,ref_y):
        o,oy=odom()
        if np.linalg.norm(o-ref_o)>.05 or abs(angle(oy-ref_y))>.05:
            raise RuntimeError('POSTSTOP_ODOM_CHANGED')
        if not node.ready() or not graph() or not idle() or 'follow_path' not in statuses:
            raise RuntimeError('POSTSTOP_GRAPH_OR_IDLE_NOT_VERIFIED')

    def verify_final(reason):
        if not stopped():raise RuntimeError('POSTSTOP_NOT_STOPPED')
        ref_o,ref_y=odom();stationary_guard(ref_o,ref_y)
        rows=[];after=last_stamp;deadline=time.monotonic()+45
        while time.monotonic()<deadline and len(rows)<3:
            stationary_guard(ref_o,ref_y)
            a=observe()
            if not a or a['stamp_ns']<=after or time.monotonic()-a['received']>.8:
                time.sleep(.06);continue
            after=a['stamp_ns']
            if a['odom_linear_speed']>=.02 or a['odom_angular_speed']>=.03:raise RuntimeError('POSTSTOP_MOVING_SAMPLE')
            try:row=check_map_pose(a)
            except Exception as e:
                emit('V53_SAMPLE_RETRY',reason=str(e));continue
            if rows and (row['global_stamp_ns']<=rows[-1]['global_stamp_ns'] or row['local_stamp_ns']<=rows[-1]['local_stamp_ns']):continue
            rows.append(row);emit('V53_STATIONARY_SAMPLE',**row)
        if len(rows)!=3:raise RuntimeError('POSTSTOP_FRESH_EVIDENCE_INSUFFICIENT')
        stationary_guard(ref_o,ref_y)
        if not stopped():raise RuntimeError('POSTSTOP_FINAL_STOP_NOT_VERIFIED')
        final_row=None;deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            stationary_guard(ref_o,ref_y)
            final_a=new_observation(last_stamp,timeout=min(15,max(.1,deadline-time.monotonic())))
            if final_a['odom_linear_speed']>=.02 or final_a['odom_angular_speed']>=.03:raise RuntimeError('POSTSTOP_MOVING_FINAL_SAMPLE')
            stationary_guard(ref_o,ref_y)
            try:row=check_map_pose(final_a)
            except Exception as e:
                emit('V53_SAMPLE_RETRY',reason=str(e));continue
            if row['global_stamp_ns']>rows[-1]['global_stamp_ns'] and row['local_stamp_ns']>rows[-1]['local_stamp_ns']:
                final_row=row;break
        if final_row is None:raise RuntimeError('POSTSTOP_FINAL_FRESH_MAP_MISSING')
        emit('V53_FINAL_SAMPLE',**final_row)
        from mission_policy import final_verified
        success,spread=final_verified(rows+[final_row])
        emit('V53_POSTSTOP_RESULT',verified=success,samples=4,spread_m=spread,reason=reason,person_confirmed=False,observation_verified=False)
        if not success:raise RuntimeError('STAGE_NOT_VERIFIED_NO_MOTION')
        emit('V53_STAGE_SENSOR_VERIFIED',person_confirmed=False,observation_verified=False)

    # Change only the goal checker XY tolerance, only while stationary and idle.
    # Write the old value before attempting a change; no change in preflight.
    old_tol=None
    param='general_goal_checker.xy_goal_tolerance'
    def cli(*args):
        return subprocess.run(['ros2','param',*args],capture_output=True,text=True,timeout=10,check=True).stdout
    def read_tol():
        val=float(cli('get','/controller_server',param).strip().split(':')[-1])
        if not math.isfinite(val) or not 0<val<=1:raise RuntimeError('INVALID_GOAL_TOLERANCE')
        return val
    def precise():
        nonlocal old_tol
        if preflight_only or old_tol is not None:return
        if not node.ready() or not graph() or not idle() or not stopped():raise RuntimeError('PRECISE_PARAM_GUARD')
        if 'nav2_controller::SimpleGoalChecker' not in cli('get','/controller_server','general_goal_checker.plugin'):
            raise RuntimeError('GOAL_CHECKER_PLUGIN_MISMATCH')
        original=read_tol()
        if original>.15:raise RuntimeError('UNEXPECTED_INITIAL_TOLERANCE')
        (BASE/'previous_xy_goal_tolerance.txt').write_text(str(original)+'\n')
        old_tol=original
        target=min(old_tol,.05)
        cli('set','/controller_server',param,str(target))
        if abs(read_tol()-target)>1e-9:raise RuntimeError('V53_TOLERANCE_SET_FAIL')
        emit('V53_XY_GOAL_TOLERANCE',old=old_tol,new=target)
    def restore():
        if old_tol is None:
            emit('V53_TOLERANCE_UNCHANGED');return
        cli('set','/controller_server',param,str(old_tol))
        if abs(read_tol()-old_tol)>1e-9:raise RuntimeError('V53_RESTORE_FAILED')
        emit('V53_TOLERANCE_RESTORED',value=old_tol)

    try:
        end=time.monotonic()+40
        while time.monotonic()<end:
            if node.ready() and graph() and idle():
                try:align();audit();break
                except Exception:pass
            time.sleep(.2)
        else:raise RuntimeError('ROS_READY_FAIL')
        if not follow.wait_for_server(timeout_sec=5) or not node.plan.wait_for_server(timeout_sec=5):raise RuntimeError('ACTION_SERVER_FAIL')
        if not stopped():raise RuntimeError('INITIAL_STOP_NOT_VERIFIED')
        qualify_stream()
        overall=time.monotonic()+720
        recovery_count=cp['replans_used'] if cp else 0
        # Reanchor only while stopped; live observations guard the frozen odom segment.
        for step in range(cp['completed_step']+1 if cp else 1,21):
            if time.monotonic()>overall:raise RuntimeError('MISSION_TIME_LIMIT')
            T,Y,cur=stationary_anchor(); o,oy=odom();t,y=align();end=np.array(candidate['endpoint_xy'])
            if np.linalg.norm(cur-end)<=.20:
                if clearance(cur)<1.27 or not audit().stop_ok(transform(o,t,y)):raise RuntimeError('V5_STAGE_STOP_ZONE_UNSAFE')
                if preflight_only:emit('V5_PREFLIGHT_AT_STAGE',world_estimate=cur.tolist());return
                verify_final('STATIONARY_IN_STAGE');return
            if not node.ready() or not graph() or not idle():raise RuntimeError('PREPLAN_GUARD')
            if np.linalg.norm(cur-end)<=.65 and not preflight_only and old_tol is None:
                precise();T,Y,cur=stationary_anchor();o,oy=odom();t,y=align()
            preview=route_preview(cur)
            if preview['status']!='STAGE_ROUTE_PREVIEW_ONLY':raise RuntimeError('NO_SAFE_AERIAL_ROUTE')
            pathw=np.asarray(preview['path_world_xy']);accepted=None
            # Choose only short targets from the newly calculated sensor-derived route.
            terminal_mode=np.linalg.norm(cur-end)<=.65
            choices=terminal_candidates(cur,end,pathw) if terminal_mode else candidates(cur,end,pathw)
            emit('V51_TERMINAL_POLICY',active=bool(terminal_mode),count=len(choices))
            emit('V5_CANDIDATE_POOL',step=step,count=len(choices),remaining_m=float(np.linalg.norm(cur-end)))
            attempts=0
            for q in choices:
                if time.monotonic()>overall:raise RuntimeError('MISSION_TIME_LIMIT')
                if not node.ready() or not graph() or not idle():raise RuntimeError('V5_CANDIDATE_GUARD')
                if clearance(q)<1.27:continue
                target_o=rot(-Y)@(q-T);mq=transform(target_o,t,y)
                if not audit().stop_ok(mq):
                    emit('V5_CANDIDATE_REJECT',step=step,world_goal=q.tolist(),reason='STOP_ZONE_OR_UNKNOWN');continue
                attempts+=1
                if attempts>12:break
                emit('V5_CANDIDATE_TRY',step=step,world_goal=q.tolist(),attempt=attempts)
                idx=int(np.argmin(np.linalg.norm(pathw-q,axis=1)))
                direction=pathw[min(idx+3,len(pathw)-1)]-q
                if np.linalg.norm(cur-end)<=.65 or idx==len(pathw)-1:direction=np.array(candidate['target_world_xy'])-q
                gy=angle(math.atan2(direction[1],direction[0])-Y+y)
                g=ComputePathToPose.Goal();g.goal=m.make_goal(node,*mq,gy);g.planner_id='GridBased';g.use_start=False
                ph=wait(node.plan.send_goal_async(g),5)
                if not ph or not ph.accepted:continue
                rf=ph.get_result_async()
                if not m.await_future(rf,10):ph.cancel_goal_async();raise RuntimeError('PLANNER_TIMEOUT')
                r=rf.result();p=r.result.path
                if r.status!=4 or getattr(r.result,'error_code',0)!=0 or len(p.poses)<2:continue
                ok,details=m.validate_full_route(node,p,{'x':float(mq[0]),'y':float(mq[1]),'yaw':gy,'clearance_threshold_m':.85})
                op=to_odom_path(p,t,y,gy);pts=np.array([[a.pose.position.x,a.pose.position.y] for a in op.poses]);worldpts=[cur]+[transform(a,T,Y) for a in pts]+[q]
                aerial=check_path(worldpts);emit('GLOBAL_PREFLIGHT',step=step,local=details,aerial_ok=aerial)
                local_known=known_route(details)
                emit('V4_LOCAL_FOOTPRINT',step=step,known=local_known,unknown_samples=details.get('unknown_footprint_samples'),checked_samples=details.get('checked_points'))
                if terminal_mode and np.linalg.norm(transform(pts[-1],T,Y)-end)>STAGE_RADIUS:continue
                if ok and aerial and local_known and not details.get('escape_used') and details.get('route_length_m',99)<=1.0:
                    accepted=(q,op,pts);break
            if accepted is None:raise RuntimeError('NO_DUAL_MAP_SAFE_SEGMENT_V5')
            q,p,pts=accepted
            if not node.ready() or not graph() or not idle() or not stopped():raise RuntimeError('PREFLIGHT_GUARD')
            a=new_observation(last_stamp);nt,ny=align();o,oy=odom();aT,aY=anchor_for(a['xy'],a['heading'],a['odom_xy'],a['odom_yaw'])
            if np.linalg.norm(transform(o,aT,aY)-transform(o,T,Y))>.15 or np.linalg.norm(transform(pts[-1],aT,aY)-transform(pts[-1],T,Y))>.15:raise RuntimeError('PREFLIGHT_AERIAL_SHIFT')
            if np.linalg.norm(nt-t)>.10 or abs(angle(ny-y))>.035:raise RuntimeError('PREFLIGHT_ALIGNMENT_CHANGED')
            if not check_path([transform(o,aT,aY)]+[transform(v,aT,aY) for v in pts]+[q]) or not audit().verify([transform(o,nt,ny)]+[transform(v,nt,ny) for v in pts])[0]:raise RuntimeError('PREFLIGHT_LIVE_MAP_FAIL')
            if time.monotonic()-a['received']>.8 or not node.ready() or not graph() or not idle():raise RuntimeError('FRESH_DISPATCH_GUARD')
            if preflight_only:
                emit('V5_PREFLIGHT_PASS_NO_MOTION',step=step,world_goal=q.tolist(),path_points=len(pts));return
            g=FollowPath.Goal();g.path=p;g.controller_id='FollowPath';g.goal_checker_id='general_goal_checker';g.progress_checker_id='progress_checker'
            emit('GLOBAL_ODOM_SEGMENT',step=step,world_goal=q.tolist(),frame=p.header.frame_id,path_points=len(pts))
            pending=follow.send_goal_async(g)
            handle=wait(pending,6);pending=None
            if not handle or not handle.accepted:raise RuntimeError('FOLLOW_REJECTED')
            rf=handle.get_result_async();deadline=min(overall,time.monotonic()+85);nextlog=0.;replan_requested=False
            while not rf.done():
                if time.monotonic()>deadline:raise RuntimeError('SEGMENT_DEADLINE')
                if not node.ready() or not graph():raise RuntimeError('SENSOR_OR_GRAPH_FAIL')
                a=fresh_obs();o,oy=odom();aT,aY=anchor_for(a['xy'],a['heading'],a['odom_xy'],a['odom_yaw']);nt,ny=align()
                pos=transform(o,aT,aY);pred=transform(o,T,Y);remaining=pts[int(np.argmin(np.linalg.norm(pts-o,axis=1))):];remaining=np.vstack([o,remaining]);wpts=[transform(v,aT,aY) for v in remaining];mappts=[transform(v,nt,ny) for v in remaining]
                drift=float(np.linalg.norm(pos-pred));target_shift=float(np.linalg.norm(transform(pts[-1],aT,aY)-transform(pts[-1],T,Y)))
                good,gap=audit().verify(mappts)
                failure=[]
                if disagreement(drift,target_shift):failure.append('AERIAL_ODOM_DISAGREEMENT')
                if clearance(pos)<.96 or not check_path(wpts):failure.append('AERIAL_ROUTE_CLEARANCE')
                if not good:failure.append('LIVE_GLOBAL_COSTMAP')
                if np.min(np.linalg.norm(pts-o,axis=1))>.25:failure.append('ODOM_PATH_DEVIATION')
                if time.monotonic()>=nextlog or failure:
                    emit('AERIAL_SEGMENT_GUARD',step=step,world_estimate=pos.tolist(),drift_m=drift,target_shift_m=target_shift,map_shift_m=float(np.linalg.norm(nt-t)),map_turn_rad=abs(angle(ny-y)),global_clearance_m=gap,failures=failure);nextlog=time.monotonic()+1
                if failure:
                    terminal_map_stop=(terminal_mode and failure==['LIVE_GLOBAL_COSTMAP'])
                    if not terminal_map_stop and not recoverable(failure,recovery_count):raise RuntimeError('SEGMENT_SAFETY_STOP:'+','.join(failure))
                    # Do not change the in-flight path or the frozen anchor. Cancel first.
                    emit('V4_REPLAN_STOP_REQUEST',step=step,reason=failure[0],attempt=recovery_count+1)
                    wait(handle.cancel_goal_async(),5)
                    terminal=wait(rf,10)
                    emit('CANCEL_TERMINAL',status=terminal.status)
                    if terminal.status!=5:raise RuntimeError('REPLAN_CANCEL_NOT_CONFIRMED')
                    handle=None
                    if not stopped() or not idle():raise RuntimeError('REPLAN_STOP_NOT_VERIFIED')
                    _,_,new=stationary_anchor()
                    old_d=float(np.linalg.norm(cur-end));new_d=float(np.linalg.norm(new-end));disp=float(np.linalg.norm(new-cur))
                    if terminal_map_stop:
                        if new_d<=STAGE_RADIUS:
                            verify_final('CANCELLED_LIVE_GLOBAL_COSTMAP');return
                        # A new motion requires budget, progress and fresh safe stop maps.
                        if recovery_count>=MAX_REPLANS or old_d-new_d<.04 or disp<.04:
                            raise RuntimeError('TERMINAL_MAP_STOP_NO_SAFE_REPLAN')
                        current=check_map_pose(fresh_obs())
                        if not current['global_map']['stop_ok'] or not current['local_map']['stop_ok'] or current['aerial_clearance_m']<1.27:
                            raise RuntimeError('TERMINAL_MAP_STOP_ZONE_UNSAFE')
                    elif not recovery_progress(old_d,new_d,disp):raise RuntimeError('REPLAN_INSUFFICIENT_AERIAL_PROGRESS')
                    if clearance(new)<1.11 or not node.ready() or not graph() or not idle():raise RuntimeError('REPLAN_SAFETY_GUARD')
                    recovery_count+=1
                    emit('V4_REPLAN_READY',attempt=recovery_count,world_estimate=new.tolist(),displacement_m=disp,progress_m=old_d-new_d)
                    replan_requested=True;break
                time.sleep(.15)
            if replan_requested:continue
            r=rf.result();handle=None
            if not stopped():raise RuntimeError('SEGMENT_STOP_NOT_VERIFIED')
            _,_,new=stationary_anchor();error=float(np.linalg.norm(new-q));disp=float(np.linalg.norm(new-cur));emit('GLOBAL_SEGMENT_RESULT',step=step,status=r.status,error_code=int(getattr(r.result,'error_code',0)),world_estimate=new.tolist(),physical_estimate_displacement_m=disp,goal_error_m=error)
            remaining_m=float(np.linalg.norm(new-end))
            if terminal_mode and remaining_m<=STAGE_RADIUS:
                if not node.ready() or not graph() or not idle() or not stopped():raise RuntimeError('V51_FINAL_STOP_GUARD')
                oo,_=odom();tt,yy=align()
                safe=bool(clearance(new)>=1.27 and audit().stop_ok(transform(oo,tt,yy)))
                emit('V51_TERMINAL_RESULT',remaining_m=remaining_m,displacement_m=disp,goal_error_m=error,stop_safe=safe)
                if not terminal_verified(r.status,getattr(r.result,'error_code',0),error,remaining_m,safe):raise RuntimeError('V51_TERMINAL_NOT_VERIFIED')
                verify_final('NAV2_SUCCESS');return
            if terminal_mode and r.status==4 and getattr(r.result,'error_code',0)==0 and error<=.25 and remaining_m>STAGE_RADIUS:
                if float(np.linalg.norm(cur-end))-remaining_m>=.04 and disp>=.04:
                    current=check_map_pose(fresh_obs())
                    if current['global_map']['stop_ok'] and current['local_map']['stop_ok'] and current['aerial_clearance_m']>=1.27:
                        emit('V53_TERMINAL_PROGRESS_ONLY',remaining_m=remaining_m,displacement_m=disp);continue
                raise RuntimeError('V53_TERMINAL_NO_VERIFIED_PROGRESS')
            if r.status!=4 or getattr(r.result,'error_code',0)!=0 or error>.25 or disp<.15:raise RuntimeError('SEGMENT_NOT_AERIAL_VERIFIED')
        raise RuntimeError('SEGMENT_LIMIT')
    finally:
        cleanup_ok=True
        if pending is not None:
            try:handle=wait(pending,8)
            except Exception as e:
                cleanup_ok=False;emit('PENDING_ACTION_ERROR',error=str(e));pending.add_done_callback(lambda f: f.result().cancel_goal_async() if f.result() and f.result().accepted else None)
        if handle is not None and handle.accepted:
            try:
                wait(handle.cancel_goal_async(),5);terminal_status=wait(handle.get_result_async(),10).status
                emit('CANCEL_TERMINAL',status=terminal_status);cleanup_ok=cleanup_ok and terminal_status in (4,5,6)
            except Exception as e:cleanup_ok=False;emit('CANCEL_ERROR',error=str(e))
        try:
            try:
                diag(True);stop_ok=bool(cleanup_ok and stopped() and idle());emit('FINAL_ODOM_STOP',verified=stop_ok)
            finally:restore()
            if not stop_ok:raise RuntimeError('FINAL_STOP_OR_IDLE_NOT_VERIFIED')
        finally:
            aerial_ex.shutdown();aerial_th.join(timeout=3);aerial_node.destroy_node();ex.shutdown();th.join(timeout=3);node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
