"""Test-only follower for the isolated R54 Gazebo model."""
import os,math,time,json,re
from pathlib import Path
from geometry import inspect_path
def check(ok,s):
    if not ok:raise RuntimeError(s)
def uncertainty(p,var):
    if len(p)!=3 or not all(map(math.isfinite,p)):return 'POSE_NONFINITE'
    if len(var)!=3:return 'VARIANCE_COUNT'
    return ','.join(label for label,v in zip(('X','Y','YAW'),var) if not math.isfinite(v) or not 0<=v<.05)

def stopped(s):
    return 0<=s['speed']<.02 and 0<=s['turn']<.03

def stop_check(n,publish,state):
    import rclpy
    start=state.get('odom_ns',0);last=start;count=0
    end=time.monotonic()+3
    state['stop_confirmed']=False
    while rclpy.ok() and time.monotonic()<end:
        publish()
        for _ in range(10):
            rclpy.spin_once(n,timeout_sec=.01)
            if state.get('odom_ns',0)>last:
                last=state['odom_ns']
                count=count+1 if stopped(state) else 0
                break
        if count>=5 and last-start>=200000000:
            state['stop_confirmed']=True
            break
    state['final_odometry']=dict(t=last,speed=state.get('speed'),turn=state.get('turn'),consecutive=count)
    print('STOP_CONFIRMED',state['stop_confirmed'],state['final_odometry'],flush=True)

from geometry import read
from functools import lru_cache
@lru_cache(None)
def allowed():
    import numpy as np
    y,x=np.indices((640,640))*.05-15.975
    grid=np.frombuffer(read("test.pgm"),np.uint8).reshape(640,640)[::-1].copy()
    for u,v in json.loads(Path('targets.json').read_text())['aerial'].values():
        grid[(x-u)**2+(y-v)**2<=1.30**2]=0
    return grid[::-1].tobytes()

def route():
    data=json.loads(Path('targets.json').read_text())
    legs=json.loads(Path('plan.json').read_text())['legs']
    check([l['target'] for l in legs]==['V001','V003','V004','V002'],'ORDER')
    a=data['start'][:2];src='START';routes=[]
    for l in legs:
        k=l['target'];goal=data['goals'][k];corners=l['points']
        check(l['source']==src and a==corners[0] and goal[:2]==corners[-1],'LINK')
        for grid in (read('reference.pgm'),read('enkaz.pgm'),allowed()):
            check(inspect_path(corners,a,goal,grid)['passed'],'GEOMETRY '+k)
        segments=[]
        for u,v in zip(corners,corners[1:]):
            size=math.ceil(math.dist(u,v)/.025)
            segments.append([[x+(y-x)*i/size for x,y in zip(u,v)] for i in range(size)]+[v])
        routes.append((k,segments,goal));src=k;a=goal[:2]
    return routes

def steer(p,segments,goal,cursor):
    x,y,yaw=p
    dist=math.dist(p[:2],goal[:2])
    limit=.16 if dist<=2.0 else .32
    while cursor[0]<len(segments)-1 and math.dist(p[:2],segments[cursor[0]][-1])<.085:
        cursor[0]+=1
    points=segments[cursor[0]]
    final=cursor[0]==len(segments)-1
    j=min(range(len(points)),key=lambda i:math.dist(p[:2],points[i]))
    check(math.dist(p[:2],points[j])<.25,'PATH_DEVIATION')
    if final and dist<.07:
        e=math.remainder(goal[2]-yaw,math.tau)
        return 0.,max(-limit,min(limit,1.4*e)) if abs(e)>.07 else 0.,dist
    while j<len(points)-1 and math.dist(p[:2],points[j])<.48:j+=1
    e=math.remainder(math.atan2(points[j][1]-y,points[j][0]-x)-yaw,math.tau)
    v=min(.18,math.dist(p[:2],points[-1])*.65,dist*.48 if final else .18) if abs(e)<.28 else 0.
    if v:
        ahead=[x+.4*v*math.cos(yaw),y+.4*v*math.sin(yaw)]
        check(inspect_path([p[:2],ahead],p,ahead,allowed())['passed'],'PREDICTED_MAP_HOLD')
    return v,max(-limit,min(limit,1.4*e)),dist

def drive(n,buf,state,out,yaw):
    import rclpy
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    key=os.environ.get('R54_SIM_KEY','')
    check(re.fullmatch('sim_r54_[a-f0-9]{20}',key) and os.environ.get('GZ_PARTITION','').startswith('r54_'),'SIMULATION_ONLY')
    pub=n.create_publisher(Twist,'/'+key,1)
    refresh=n.create_client(Empty,"/request_nomotion_update")
    completed=[]
    def report(status):
        item=dict(status=status,completed=completed,active=state.get("target"),reason=state.get('reason'),physical_motion_authorized=False,registration_validated=False)
        (out/'mission.json').write_text(json.dumps(item,indent=2))
    for k,segments,goal in route():
        for field in ('frames','stationary_ns','stop_ns','remaining_m','estimated_pose','stop_minus_last_frame_ns','skipped_tf','final_odometry'):
            state.pop(field,None)
        state.update(target=k,status='HOLD',stop_confirmed=False)
        folder=out/k;folder.mkdir()
        subscriptions=[]
        report('RUNNING')
        print('BEGIN',k,flush=True)
        try:
            leg(n,buf,state,folder,yaw,k,segments,goal,pub,refresh,subscriptions)
            check(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','INCOMPLETE')
        except BaseException as exc:
            state.update(status='HOLD',reason=str(exc));report('HOLD');raise
        finally:
            pub.publish(Twist())
            for sub in subscriptions:n.destroy_subscription(sub)
            (folder/'localization.json').write_text(json.dumps(state))
        completed.append(k)
        print('CAPTURED',k,len(state['frames']),flush=True)
        report('RUNNING')
        if len(completed)<4:
            # Drain queued callbacks while stopped. Require fresh odometry, scan and AMCL.
            prev=state['final_odometry']['t'];until=time.monotonic()+10;sent=0.
            while time.monotonic()<until:
                pub.publish(Twist());rclpy.spin_once(n,timeout_sec=.02)
                if time.monotonic()-sent>.8 and refresh.service_is_ready():
                    refresh.call_async(Empty.Request());sent=time.monotonic()
                if min(state['amcl_ns'],state['scan_ns'],state['odom_ns'])>prev and stopped(state) and not uncertainty(state['amcl'],state['variance']):break
            else:
                state.update(status='HOLD',reason='RESTART_INPUT_TIMEOUT');report('HOLD');raise RuntimeError(state['reason'])
    state.update(status='SIM_FOUR_STOPS_CAPTURED',target=None)
    report(state['status'])

def leg(n,buf,state,out,yaw,k,segments,goal,pub,refresh,subscriptions):
    import rclpy
    import numpy as np
    from rclpy.time import Time
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image
    from rclpy.qos import qos_profile_sensor_data
    from cv_bridge import CvBridge
    from std_srvs.srv import Empty
    request_at=0;cursor=[0]
    key=os.environ.get('R54_SIM_KEY','')
    check(re.fullmatch('sim_r54_[a-f0-9]{20}',key) and os.environ.get('GZ_PARTITION','').startswith('r54_'),'SIMULATION_ONLY')

    def send(v=0.,w=0.):
        msg=Twist();msg.linear.x=float(v);msg.angular.z=float(w);pub.publish(msg)
    import burst
    audit=state["scan_audit"]=[];pending=[];last_scan=-1
    from tf2_ros import TransformException
    pending_save=None
    subscribed=False;images={};cv=CvBridge();stopstamp=0
    def receive(m,k):
        t=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        if t>0:images.setdefault(t,{})[k]=m
        if len(images)>112:del images[min(images)]
    def subscribe():
        for k,topic in [('rgb','camera'),('thermal','thermal'),('depth','depth')]:
            subscriptions.append(n.create_subscription(Image,'/rescue_ugv/'+topic,lambda m,k=k:receive(m,k),qos_profile_sensor_data))
    active=False;last=-1;wall=time.monotonic();deadline=wall+600;stationary=None;trace=state['trace']=[]
    state['status']='HOLD';state['goal']=goal;state['monitoring']=True;state['refresh_count']=0
    try:
        while time.monotonic()<deadline:
            rclpy.spin_once(n,timeout_sec=.04)
            check('first_uncertain' not in state,'POSE_UNCERTAIN '+str(state.get('first_uncertain')))
            now=n.get_clock().now().nanoseconds
            if now-last<50000000:
                check(now>=last and time.monotonic()-wall<2,'CLOCK_STALLED');continue
            last=now;wall=time.monotonic()
            if stopped(state) and now-request_at>800000000 and refresh.service_is_ready():
                refresh.call_async(Empty.Request());request_at=now;state["refresh_count"]+=1
            check(-.4e9<=now-state["amcl_ns"]<=3e9,"AMCL_STALE")
            if not active and pub.get_subscription_count()==0:
                check(wall<deadline-590,'NO_SIM_BRIDGE');continue
            check(pub.get_subscription_count()==1 and n.count_publishers('/'+key)==1 and n.count_publishers('/clock')==1,'ROS_ISOLATION')
            check(-.3e9<=now-state['scan_ns']<=.75e9 and -.3e9<=now-state['odom_ns']<=.4e9,'STALE_INPUT')
            valid=[v for v in state['ranges'] if v is not None]
            check(len(valid)>720 and min(valid)>.55,'LIDAR_HOLD')
            tf=buf.lookup_transform('map','rescue_ugv/chassis',Time())
            lag=now-tf.header.stamp.sec*10**9-tf.header.stamp.nanosec
            check(-.4e9<=lag<=.65e9,'STALE_TF')
            h=tf.transform;p=[h.translation.x,h.translation.y,yaw(h.rotation)]
            check(not uncertainty(p,state['variance']),'POSE_UNCERTAIN '+uncertainty(p,state['variance']))
            if trace:
                check(inspect_path([trace[-1][1],p[:2]],trace[-1][1],p[:2])['passed'],'MAP_HOLD')
            check(inspect_path([p[:2],p[:2]],p,p,allowed())['passed'],'CURRENT_MAP_HOLD')
            v,w,dist=steer(p,segments,goal,cursor)
            if not v and not w:
                if state['speed']<.02 and state['turn']<.03:
                    if stationary is None:stationary=now
                    if now-stationary>800000000 and not stopstamp:
                        stopstamp=now
                else:stationary=None
            if stopstamp:
                check(dist<.15 and abs(math.remainder(goal[2]-p[2],math.tau))<.12 and state['speed']<.02 and state['turn']<.03,'ARRIVAL_DRIFT')
                v=w=0.
            elif v or w:stationary=None
            active=True;send(v,w);trace.append([now,p[:2],p[2],v,w,min(valid),state['variance'],state['amcl_ns'],state['odom_ns'],state['scan_ns']])
            if len(trace)%60==1:print(k,round(dist,2),'m',flush=True)
            # Diagnostics only. Never use delayed scans for driving.
            st=state["scan_ns"]
            if st-last_scan>=500000000:
                pending.append((st,state["ranges"]));last_scan=st
            if pending:
                ts,ranges=pending[0]
                try:
                    h=buf.lookup_transform("map","rescue_ugv/chassis",Time(nanoseconds=ts)).transform
                    audit.append(dict(t=ts,map_pose=[h.translation.x,h.translation.y,yaw(h.rotation)],ranges=ranges))
                    pending.pop(0)
                except TransformException:
                    if now-ts>1000000000:pending.pop(0)
            if dist<1.85 and not subscribed:
                subscribe();subscribed=True
            if stopstamp:
                times=burst.select(images,stopstamp,now)
                check(now-stopstamp<6000000000,'CAPTURE_TIMEOUT')
                if not burst.ready(times,stationary):continue
                send()
                def pose(t):
                    try:
                        def xy(frame):
                            h=buf.lookup_transform(frame,'rescue_ugv/chassis',Time(nanoseconds=t)).transform
                            return [h.translation.x,h.translation.y,yaw(h.rotation)]
                        return dict(map_pose=xy('map'),odom_pose=xy('rescue_ugv/odom'))
                    except TransformException:return None
                coords={t:pose(t) for t in times}
                if sum(t>stationary and coords[t] is not None for t in times)<3:continue
                pending_save={t:dict(images[t]) for t in times}
                state.update(stationary_ns=stationary,stop_ns=stopstamp,estimated_pose=p,remaining_m=dist,
                    skipped_tf=sum(c is None for c in coords.values()))
                return
        raise RuntimeError('DRIVE_OR_CAPTURE_TIMEOUT')
    except Exception as exc:
        state['reason']=str(exc);state['at_hold']={k:state.get(k) for k in ('speed','turn','amcl_ns','amcl','variance','odom_xyyaw','scan_ns')};raise
    finally:
        try:
            send()
            stop_check(n,send,state)
        except Exception as exc:
            state['stop_error']=str(exc)
        state['monitoring']=False
        if not state.get('stop_confirmed'):
            state['status']='HOLD'
            if 'reason' not in state:raise RuntimeError('STOP_NOT_CONFIRMED')

        if pending_save is not None and state.get('stop_confirmed'):
            try:
                check('first_uncertain' not in state,'POSE_UNCERTAIN')
                check(state['final_odometry']['t']>=max(pending_save),'STOP_BEFORE_FRAME')
                rows=burst.save(pending_save,times,stopstamp,coords.get,
                    lambda m,k:cv.imgmsg_to_cv2(m,'rgb8' if k=='rgb' else 'passthrough').copy(),out)
                lag=state['final_odometry']['t']-rows[-1]['stamp_ns']
                state.update(status='SIM_POSE_REACHED_BURST',frames=rows,stop_minus_last_frame_ns=lag)
                print('SAVED_FRAMES',len(rows),'AUDIT_SCANS',len(audit),'STOP_LAG_MS',lag/1e6,flush=True)
            except Exception as exc:
                state.update(status='HOLD',reason=str(exc))
                raise
