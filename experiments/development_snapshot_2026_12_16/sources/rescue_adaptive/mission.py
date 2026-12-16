"""ROS 2 Jazzy simulation only. No velocity publisher, no custom exploration."""
import argparse, json, math, os, signal, time
from pathlib import Path
from collections import deque
import numpy as np

def goals(robot, target):
    a=math.atan2(robot[1]-target[1],robot[0]-target[0])
    for delta in (0,45,-45):
        b=a+math.radians(delta)
        yield (target[0]+2*math.cos(b),target[1]+2*math.sin(b),math.atan2(-math.sin(b),-math.cos(b)))

def area(grid,origin,res,p,stop=True):
    # Conservative distance to cell edges, no changes to Nav2 inflation.
    x,y=((p[i]-origin[i])/res for i in (0,1))
    h,w=grid.shape
    if not (0<=x<w and 0<=y<h): return 'OUTSIDE'
    if grid[int(y),int(x)]!=0: return 'UNKNOWN' if grid[int(y),int(x)]<0 else 'OCCUPIED'
    known=math.hypot(.58,.57)+res/4+(.25 if stop else 0)
    clear=1.35 if stop else 1.
    if min(x,y,w-x,h-y)*res<known: return 'EDGE'
    r=math.ceil(clear/res)+1
    i,j=max(0,int(x)-r),max(0,int(y)-r)
    sub=grid[j:int(y)+r+1,i:int(x)+r+1]
    yy,xx=np.ogrid[:sub.shape[0],:sub.shape[1]]
    d=np.hypot(xx+i+.5-x,yy+j+.5-y)*res-res/math.sqrt(2)
    if np.any((sub<0)&(d<known)): return 'UNKNOWN_MARGIN'
    if np.any((sub>0)&(d<clear)): return 'STOP_CLEARANCE' if stop else 'ROUTE_CLEARANCE'
    return 'FREE'

def depth_range(img):
    # For rescue_ugv's 320x240 level camera only. Central rays near chassis height.
    if (img.width,img.height)!=(320,240): return None
    dtype={'16UC1':'u2','32FC1':'f4'}.get(img.encoding)
    if not dtype: return None
    dt=np.dtype(('>' if img.is_bigendian else '<')+dtype)
    data=np.ndarray((240,320),dtype=dt,buffer=bytes(img.data),strides=(img.step,dt.itemsize))
    z=data[116:127,150:170].astype(float)
    if dtype=='u2': z*=.001
    z=z[np.isfinite(z)&(z>.10)&(z<30)]
    return float(np.median(z)) if z.size>=110 else None

def stamp(t): return t.sec+t.nanosec*1e-9
def yaw(q): return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def xy(p): return (p.x,p.y)
def require(ok,why):
    if not ok: raise RuntimeError(why)
def path_ok(m,points,goal):
    if not points or math.dist(points[-1],goal[:2])>.15: return 'ENDPOINT'
    for a,b in zip([points[0]]+points,points):
        steps=max(1,math.ceil(math.dist(a,b)/m[2]))
        for i in range(1,steps+1):
            p=tuple(u+(v-u)*i/steps for u,v in zip(a,b))
            reason=area(*m,p,False)
            if reason!='FREE': return reason
    return area(*m,points[-1])

def run(args,log,record):
    import rclpy
    from rclpy.node import Node
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from nav2_msgs.action import ComputePathToPose, NavigateToPose
    from nav_msgs.msg import OccupancyGrid,Odometry
    from sensor_msgs.msg import Image,LaserScan
    from geometry_msgs.msg import PoseStamped
    from action_msgs.msg import GoalStatusArray
    from tf2_ros import Buffer, TransformListener,TransformException
    from rosgraph_msgs.msg import Clock
    rclpy.init(args=[],signal_handler_options=SignalHandlerOptions.NO)
    n=Node('rescue_min_goal',parameter_overrides=[Parameter('use_sim_time',value=True)])
    buf=Buffer(); listener=TransformListener(buf,n)
    now=time.monotonic
    state={}; idle=deque(maxlen=10); frames=deque(maxlen=12)
    def sub(cls,topic,key,qos=qos_profile_sensor_data):
        def cb(m):
            if key=='clock':
                t=stamp(m.clock)
                if t<state.get('clock',0): state['reset']=True
                if t<=state.get('clock',0): return
                state['clock']=t
            elif key=='odom':
                v=m.twist.twist
                state['odom_stamp']=stamp(m.header.stamp)
                idle.append((stamp(m.header.stamp),math.hypot(v.linear.x,v.linear.y)<.02 and abs(v.angular.z)<.04))
            elif key=='map':
                o=m.info.origin
                state['frame']=m.header.frame_id=='map' and abs(yaw(o.orientation))<1e-5
                state['map']=(np.asarray(m.data,dtype=np.int8).reshape(m.info.height,m.info.width),xy(o.position),m.info.resolution)
            elif key=='depth': frames.append((stamp(m.header.stamp),depth_range(m)))
            elif key.startswith('busy'): state[key]=any(x.status in (1,2,3) for x in m.status_list)
            state[key+'_wall']=now()
        n.create_subscription(cls,topic,cb,qos)
    latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    sub(OccupancyGrid,'/map','map',latched)
    sub(Clock,'/clock','clock')
    sub(Odometry,'/model/rescue_ugv/odometry','odom')
    sub(LaserScan,'/rescue_ugv/scan','scan')
    sub(Image,'/rescue_ugv/depth','depth')
    for name in ('navigate_to_pose','follow_path','navigate_through_poses'):
        sub(GoalStatusArray,'/'+name+'/_action/status','busy_'+name,latched)
    plan=ActionClient(n,ComputePathToPose,'/compute_path_to_pose')
    nav=ActionClient(n,NavigateToPose,'/navigate_to_pose')
    target=(args.x,args.y)
    def wait(fn,seconds,why):
        end=now()+seconds
        while not fn():
            require(now()<end,why)
            rclpy.spin_once(n,timeout_sec=.04)
    def pose():
        try: t=buf.lookup_transform('map','rescue_ugv/chassis',Time())
        except TransformException: return None
        if not -.35<=state.get('clock',0)-stamp(t.header.stamp)<=.6: return None
        return (*xy(t.transform.translation),yaw(t.transform.rotation))
    def timing():
        info={}
        for parent,child in [('map','rescue_ugv/odom'),('rescue_ugv/odom','rescue_ugv/chassis')]:
            try:
                ts=stamp(buf.lookup_transform(parent,child,Time()).header.stamp)
                info[parent]=round(1000*(state['clock']-ts),2) if ts else 'static'
            except TransformException:
                info[parent]='unavailable'
        log('TF_AGE_MS',sim=state['clock'],age=info)
    def stopped():
        return len(idle)>=6 and idle[-1][0]>idle[0][0] and all(v for _,v in idle) and now()-state.get('odom_wall',0)<1
    def graph():
        for topic,name in [('/clock','rescue_bridge_clock'),('/cmd_vel','collision_monitor'),('/rescue_ugv/cmd_vel_request','rescue_nav2_watchdog_bridge'),('/model/rescue_ugv/cmd_vel','rescue_safety_watchdog_v2')]:
            if [x.node_name for x in n.get_publishers_info_by_topic(topic)]!=[name]: return topic
        return ''
    def health():
        require(not state.get('reset'),'CLOCK_RESET')
        for k in ('clock','scan','odom'):
            require(now()-state.get(k+'_wall',0)<1.5,k+'_STALE')
        require(state.get('frame'),'MAP_FRAME')
        require(pose() is not None,'TF_STALE')
        problem=graph()
        require(not problem,'GRAPH '+problem)
    def action(client,msg,limit):
        f=client.send_goal_async(msg)
        wait(f.done,10,'GOAL_RESPONSE_UNKNOWN_CHECK_SERVER')
        handle=f.result()
        require(handle.accepted,'GOAL_REJECTED')
        result=handle.get_result_async()
        end=now()+limit; check=0
        try:
            while not result.done():
                rclpy.spin_once(n,timeout_sec=.05)
                require(now()<end,'ACTION_TIMEOUT')
                if now()>=check:
                    timing(); health(); check=now()+.5
                    p=pose()
                    if p: record['remaining_m']=round(math.dist(p[:2],target),3)
            r=result.result()
            log('ACTION',status=r.status,code=r.result.error_code,message=getattr(r.result,'error_msg',''))
            return r
        except BaseException:
            if not result.done():
                handle.cancel_goal_async()
                wait(result.done,8,'CANCEL_UNCONFIRMED')
                require(result.result().status in (4,5,6),'CANCEL_UNCONFIRMED')
            raise
    def save_pose():
        p=pose(); require(p,'TF_UNAVAILABLE')
        record.update(pose=p,remaining_m=round(math.dist(p[:2],target),3))
        return p
    try:
        wait(lambda:'map' in state and pose() and stopped() and 'scan_wall' in state and not graph() and plan.server_is_ready() and nav.server_is_ready(),45,'PREFLIGHT')
        health()
        start=save_pose()
        timing()
        log('START',target=target,pose=start,remaining_m=record['remaining_m'])
        if args.room: require(math.hypot(*start[:2])<.2 and abs(start[2])<.15,'ROOM_ORIGIN')
        require(record['remaining_m']>2.2,'ALREADY_NEAR_CHECK')
        if args.execute_sim:
            wait(lambda: now()-state.get('depth_wall',0)<1.5,8,'NO_DEPTH')
            require(area(*state['map'],start)=='FREE','START_STOP_REVIEW')
        require(math.dist(start[:2],args.expected_start)<=.20,'START_TF_MISMATCH')
        if args.initial:require(math.dist(start[:2],[-12.77,-1.19])<=.1 and abs(start[2])<=.1,'ORIGIN')
        require(not (args.plan_from and args.execute_sim),'INVALID_MODE')
        for g in [args.waypoint]:
            health()
            require(stopped() and not any(v for k,v in state.items() if k.startswith('busy_') and not k.endswith('_wall')),'ROBOT_BUSY')
            why=area(*state['map'],g)
            log('CANDIDATE',goal=g,cell=why)
            if why!='FREE': continue
            s=PoseStamped(); s.header.frame_id='map'
            s.pose.position.x,s.pose.position.y=g[:2]
            s.pose.orientation.z=math.sin(g[2]/2); s.pose.orientation.w=math.cos(g[2]/2)
            q=ComputePathToPose.Goal(); q.goal=s; q.use_start=False
            if args.plan_from:
                x,y,h=args.plan_from
                q.use_start=True
                q.start.header.frame_id='map'
                q.start.pose.position.x=x
                q.start.pose.position.y=y
                q.start.pose.orientation.z=math.sin(h/2)
                q.start.pose.orientation.w=math.cos(h/2)
            r=action(plan,q,15)
            if r.status!=4 or r.result.error_code:
                if r.status==6 and r.result.error_code in (204,206,208): continue
                raise RuntimeError('PLAN_FAILED_'+str(r.result.error_code))
            require(r.result.path.header.frame_id=='map','PLAN_FRAME')
            pts=[xy(v.pose.position) for v in r.result.path.poses]
            why=path_ok(state['map'],pts,g)
            log('PATH',points=len(pts),result=why)
            if why!='FREE': continue
            if not args.execute_sim: return 'PLAN_OK'
            health(); require(stopped(),'NOT_IDLE')
            require(area(*state['map'],pose())=='FREE','START_STOP_REVIEW')
            require(not any(v for k,v in state.items() if k.startswith('busy_') and not k.endswith('_wall')),'OTHER_GOAL')
            require(now()-state.get('depth_wall',0)<1.5,'DEPTH_STALE')
            a=NavigateToPose.Goal(); a.pose=s
            record['sent']+=1
            log('SEND',index=record['sent'],goal=g)
            r=action(nav,a,180)
            idle.clear()
            wait(stopped,8,'STOP_UNCONFIRMED')
            health(); p=save_pose()
            require(area(*state['map'],p)=='FREE' and record['remaining_m']>=1.8,'STOP_REVIEW')
            if r.status!=4 or r.result.error_code:
                if r.status==6 and r.result.error_code in (204,206,208): continue
                return 'NAV_FAILED_'+str(r.result.error_code)
            require(math.dist(p[:2],g[:2])<=.20 and abs(math.remainder(p[2]-g[2],2*math.pi))<=.25,'POSE_MISMATCH')
            log('POSE_STOP',depth_axial_m=frames[-1][1] if frames else None,arrival_verified=False)
            return 'POSE_ODOM_STOPPED'
        return 'NO_VALID_GOAL'
    finally:
        if 'map' not in state or not record.get('pose'):
            log('DIAGNOSTIC',received=list(state),bad_topic=graph(),tf=str(pose()),plan=plan.server_is_ready(),nav=nav.server_is_ready())
        if pose(): save_pose()
        elif record['sent']: record['remaining_m']=None
        n.destroy_node(); rclpy.shutdown()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('x',type=float);ap.add_argument('y',type=float)
    ap.add_argument('--execute-sim',action='store_true')
    ap.add_argument('--waypoint',type=float,nargs=3,required=True)
    ap.add_argument('--expected-start',type=float,nargs=2,required=True)
    ap.add_argument('--initial',action='store_true')
    ap.add_argument('--plan-from',type=float,nargs=3)
    ap.add_argument('--room',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('runs')/time.strftime('%Y%m%d_%H%M%S'))
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    record=dict(target=[a.x,a.y],sent=0,remaining_m=None,execute=a.execute_sim)
    def log(event,**kw):
        line=json.dumps(dict(event=event,**kw),allow_nan=False)
        print(line,flush=True)
        with (a.out/'events.jsonl').open('a') as f: print(line,file=f)
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        if not math.isfinite(a.x) or not math.isfinite(a.y):
            record['target']=None
            raise ValueError('BAD_TARGET')
        if a.execute_sim: require(os.getenv('GZ_PARTITION')=='rescue_min_73' and os.getenv('ROS_DOMAIN_ID')=='73','WRONG_ROOM')
        record['result']=run(a,log,record)
    except (Exception,KeyboardInterrupt) as exc:
        record['result']=type(exc).__name__+' '+str(exc)
    log('SUMMARY',**record)
    (a.out/'result.json').write_text(json.dumps(record,indent=2))
    return 0 if record['result'] in ('POSE_ODOM_STOPPED','PLAN_OK') else 1
if __name__=='__main__': raise SystemExit(main())
