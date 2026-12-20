"""Single-target experimental Gazebo approach; no hardware mode."""
import argparse, json, math, os, secrets, signal, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import drive734 as d
import controller as ctl
from geometry import read, inspect_path
from registration import rotate
from r70_replan import search
from scipy.ndimage import distance_transform_edt
B=Path(__file__).resolve().parent
STOP=B/'R70_STOP'
MEM=B/'r72_sessions/20261219_220118_545656/r72_review.json'
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def load_inputs():
    import hashlib
    for filename,expected in {'controller.py': '4036a484b30a71e13d3639f5d069e2fe62cb04a14b8c5e388da7b147d10be404', 'drive734.py': '107606455014041a960302c9bc723591810d5dc432fdb61d4954605110f38cf8', 'observe.py': '4f01e224bb819d267d6617a059cc839e93f4f076f4c528abc442def54b5474ba'}.items():
        require(hashlib.sha256((B/filename).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected,'VERSION_MISMATCH '+filename)
    import vla_runtime as v
    v.verify_files()
    require(not STOP.exists(),'OPERATOR_STOP')
    require(shutil.disk_usage('/mnt/c').free>=10*1024**3,'HOST_DISK_LOW')
    m=d.load(MEM); r=d.load(B/'r727_routes.json')
    require(m['motion_authorized'] is False and r['motion_authorized'] is False,'SIM_ONLY')
    fit=r['fit']; require(fit['preview_ok'] is True and abs(fit['yaw'])<=2 and np.linalg.norm(fit['offset'])<=.3,'FIT_REVIEW')
    targets={t['target_id']: (rotate(np.array([t['world_xyz'][:2]]),fit['yaw'])[0]+fit['offset']).tolist() for t in m['targets']}
    eligible={x['target_id'] for x in r['targets'] if x['status']=='PATH_OK'} & set(m['priority_candidates'])
    require(bool(eligible),'NO_ELIGIBLE')
    return fit,targets,eligible

def plan_for(tid,seed,targets,extra=0):
    maps=[read(str(B/(n+'.pgm'))) for n in ('enkaz','reference','test')]
    a,b,c=[np.frombuffer(m,np.uint8).reshape(640,640)[::-1]!=254 for m in maps]
    if extra:
        from scipy.ndimage import binary_dilation
        # Increase obstacle margins only. Keep original masks near the start.
        iy,ix=np.ogrid[:640,:640]
        away=(ix*.05-15.975-seed[0])**2+(iy*.05-15.975-seed[1])**2>1.2**2
        a,b,c=[m|(away & binary_dilation(m,iterations=extra)) for m in (a,b,c)]
    centers=list(targets.values()); plan,grid=search(a,b|c,seed[:2],targets[tid],centers)
    require(plan is not None,'NO_SAFE_PATH')
    points=plan['points']; goal=points[-1]+[plan['yaw_rad']]
    require(all(inspect_path(points,seed,goal,m)['passed'] for m in maps+[grid]),'MAP_RECHECK')
    corners=[points[0]]; i=0
    while i<len(points)-1:
        j=next(j for j in list(range(min(len(points)-1,i+100),i,-5))+[i+1] if inspect_path([points[i],points[j]],points[i],points[j],grid)['passed'])
        corners.append(points[j]); i=j
    require(inspect_path(corners,seed,goal,grid)['passed'],'CORNER_CHECK')
    segs=[np.linspace(u,v,1+math.ceil(math.dist(u,v)/.025)).tolist() for u,v in zip(corners,corners[1:])]
    free=(distance_transform_edt(~a)>6)&(distance_transform_edt(~(b|c))>3)
    yy,xx=np.indices(a.shape)*.05-15.975
    for x,y in centers: free&=(xx-x)**2+(yy-y)**2>1.30**2
    guard=np.where(free[::-1],254,0).astype('uint8').tobytes(); ctl.allowed=lambda:guard
    data=dict(extra_cells=extra,selected=[tid],target=targets[tid],seed=seed,goal=goal,corners=corners,physical_motion_authorized=False,simulation_only=True,registration_validated=False)
    d.dry(data,segs,guard)
    return data,segs,guard


import re
from controller import check, uncertainty, stopped, stop_check

def allowed():
    return ctl.allowed()

def steer(*args):
    return ctl.steer(*args)

def clear_scan(state,previous):
    valid=[v for v in state['ranges'] if v is not None and math.isfinite(v)]
    return (state['scan_ns']>previous and len(state['ranges'])==1440 and
            len(valid)>720 and min(valid)>.55 and ctl.stopped(state)
            and 'first_uncertain' not in state)

def recover_pose(n,buf,pub,client,state,yaw):
    previous=state['scan_ns']
    count=0
    for _ in range(6):
        require(not STOP.exists(),'OPERATOR_STOP')
        pose=d.refresh(n,buf,pub,client,state,yaw)
        require(not STOP.exists(),'OPERATOR_STOP')
        count=count+1 if clear_scan(state,previous) else 0
        previous=max(previous,state['scan_ns'])
        print('R737_CLEAR_SCANS',count,flush=True)
        if count==3:return pose
    raise RuntimeError('R737_PERSISTENT_LIDAR_HOLD')

def planned(tid,seed,targets,extra):
    if extra:
        try:
            return plan_for(tid,seed,targets,extra)
        except RuntimeError as e:
            if str(e) not in ('NO_SAFE_PATH','MAP_RECHECK','CORNER_CHECK','DRY_MAP',
                               'DRY_ENDPOINT','DRY_TIMEOUT','PATH_DEVIATION','PREDICTED_MAP_HOLD'):
                raise
            print('R737_WIDE_UNAVAILABLE',tid,str(e),flush=True)
    return plan_for(tid,seed,targets)

def leg737(n,buf,state,out,yaw,k,segments,goal,pub,refresh,subscriptions):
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
            if len(valid)<=720 or min(valid)<=.55:
                send()
                state['fault737']=dict(scan_ns=state['scan_ns'],valid_count=len(valid),
                    min_m=min(valid,default=None),count_failed=len(valid)<=720,
                    distance_failed=min(valid)<=.55 if valid else None,
                    ranges=state['ranges'],angle_min=state['angle_min'],
                    angle_increment=state['angle_increment'],last_pose=trace[-1][:3] if trace else None)
                raise RuntimeError('LIDAR_HOLD')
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

def child(out):
    import observe,burst,r70_live as live,vla_runtime as v,rclpy
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    from std_msgs.msg import String
    from rclpy.qos import qos_profile_sensor_data
    fit,targets,_=load_inputs(); burst.select=d.post_only
    previous=d.load(B/'r73_drives/aa4943a38ab0/result.json')
    require(previous['physical_motion_authorized'] is False,'SIM_ONLY')
    prior=previous['visits']
    done={x['target_id'] for x in prior
          if x['stop_confirmed'] and x['frames']>=3}
    require(done=={'R71-T001','R71-T002','R71-T003','R71-T005'}
            and len(prior)==4,'CHECKPOINT_INVALID')
    remaining=set(d.load(MEM)['priority_candidates'])-done
    require(remaining=={'R71-T004','R71-T006','R71-T007'},
            'MISSION_CHANGED')
    print('R739_RESTORED',len(done),'REMAINING',sorted(remaining),flush=True)
    detector=d.perception(('ground','aerial')); model=v.Runtime()
    def drive(n,buf,state,folder,yaw):
        pub=n.create_publisher(Twist,'/'+os.environ['R54_SIM_KEY'],1)
        client=n.create_client(Empty,'/request_nomotion_update')
        topics={'model':'/rescue/r46/model','victims':'/rescue/vla/victims','mission':'/rescue/vla/mission_status','events':'/rescue/vla/events'}
        pubs={k:n.create_publisher(String,t,qos_profile_sensor_data) for k,t in topics.items()}
        statuses={k:('PENDING' if k in remaining else 'SECONDARY_REVIEW') for k in targets}
        for k in done:
            statuses[k]=previous['candidate_status'][k]
        visits=list(prior); pred=None; phase='SURVEY'; selected=None
        def emit(k,payload):
            msg=String();msg.data=json.dumps(dict(payload,session_id=out.name),allow_nan=False);pubs[k].publish(msg)
        def telemetry():
            emit('victims',{'targets':[dict(target_id=k,map_xy=p,eligible_for_visit=statuses[k]=='READY',mission={'visit_verified':False},r73_status=statuses[k]) for k,p in sorted(targets.items())]})
            emit('mission',dict(state=phase,selected_target=selected,reported=[],candidate_status=statuses,physical_motion_authorized=False))
        timer=n.create_timer(.5,telemetry)
        original=ctl.steer;subs=[]
        try:
            for index in range(len(remaining)):
                require(not STOP.exists(),'OPERATOR_STOP')
                phase='SURVEY';selected=None;telemetry()
                seed=d.refresh(n,buf,pub,client,state,yaw)
                print('R732_CAMERA_SYNC_START',flush=True)
                print('R735_SURVEY',index+1,'REMAINING',sorted(remaining),flush=True)
                try:
                    gn,an,g,a=d.capture(n)
                except RuntimeError as error:
                    if str(error)!='LIVE_SYNC_TIMEOUT' or index==0 or not state.get('stop_confirmed'):
                        raise
                    require(not STOP.exists(),'OPERATOR_STOP')
                    print('R735_RETRY_AFTER_STOP',index+1,flush=True)
                    seed=d.refresh(n,buf,pub,client,state,yaw)
                    require(not STOP.exists(),'OPERATOR_STOP')
                    gn,an,g,a=d.capture(n)
                print('R735_SYNC_OK',index+1,gn,an,flush=True)
                (out/'r732_camera_ready.flag').touch()
                print('R732_CAMERA_SYNC_OK',gn,an,flush=True)
                rows=live.candidates(detector.infer('aerial',an,**a,sensor_stamps_ns=dict.fromkeys(a,an)),'aerial',an)
                live.measure(rows,g,a);live.project68(rows,a,'aerial')
                matched={};ambiguous=set()
                for row in rows:
                    if 'warm_xyz' not in row:continue
                    xy=rotate(np.array([row['warm_xyz'][:2]]),fit['yaw'])[0]+fit['offset']
                    ids=[k for k,p in targets.items() if math.dist(xy,p)<=.4]
                    if len(ids)!=1 or ids[0] not in remaining:continue
                    k=ids[0]
                    if k in matched:ambiguous.add(k)
                    matched[k]=dict(row,track=k,memory_target_id=k)
                for k in ambiguous:matched.pop(k,None)
                plans={}
                for k in sorted(remaining):
                    statuses[k]='AMBIGUOUS' if k in ambiguous else 'NOT_VISIBLE'
                    if k not in matched:continue
                    try:plans[k]=planned(k,seed,targets,4 if k=='R71-T007' else 0);statuses[k]='READY'
                    except RuntimeError as exc:
                        if str(exc)!='NO_SAFE_PATH':raise
                        statuses[k]='NO_SAFE_PATH'
                telemetry()
                if not plans:break
                cmd='Enkazı keşfet ve kazazede adaylarını incele.'
                inp,slots=live.pack(v,g,a,gn,an,cmd,[matched[k] for k in sorted(plans)])
                y,ms=model.infer(inp);pred=v.decision(y,slots,cmd,'R73_LIVE',ms)
                visit=out/('decision_%02d.json'%index);d.save(visit,pred);emit('model',pred)
                if pred['raw_action']!='VERIFY' or not pred['selected_target']:break
                tid=pred['selected_target']['target_id'];require(tid in plans,'UNKNOWN_SELECTION')
                if len(slots)>1:
                    probe=live.probe(v,model,inp,slots,cmd);d.save(out/('order_%02d.json'%index),probe)
                    require(probe['stable'] and all(t['track']==tid for t in probe['trials']),'UNSTABLE_TARGET')
                selected=tid; data,segs,guard=plans[tid];ctl.allowed=lambda:guard
                pose=d.refresh(n,buf,pub,client,state,yaw)
                require(math.dist(pose[:2],seed[:2])<.12,'LOCALIZATION_DRIFT')
                legdir=out/tid;legdir.mkdir();d.save(legdir/'drive.json',data)
                phase='NAVIGATING';statuses[tid]='NAVIGATING';telemetry()
                print('R73_LIVE_ONNX',tid,'VERIFY',flush=True)
                def guided(p,segments,goal,cursor):
                    require(not STOP.exists(),'OPERATOR_STOP')
                    return original(p,segments,goal,cursor)
                ctl.steer=guided
                state.update(target=tid,status='HOLD',stop_confirmed=False)
                for attempt in range(2):
                    require(not STOP.exists(),'OPERATOR_STOP')
                    state.pop('fault737',None)
                    state['stop_confirmed']=False
                    print('R737_ROUTE',tid,'extra_cells',data['extra_cells'],'attempt',attempt+1,flush=True)
                    try:
                        leg737(n,buf,state,legdir,yaw,tid,segs,data['goal'],pub,client,subs)
                        break
                    except RuntimeError as exc:
                        if str(exc)!='LIDAR_HOLD' or 'fault737' not in state:raise
                        fault=state['fault737']
                        fault.update(stop_confirmed=bool(state.get('stop_confirmed')),target=tid)
                        d.save(legdir/('lidar_%d.json'%attempt),fault)
                        print('R737_HOLD',tid,'valid',fault['valid_count'],'min_m',fault['min_m'],
                              'count_failed',fault['count_failed'],'distance_failed',fault['distance_failed'],flush=True)
                        phase='HOLD';statuses[tid]='LIDAR_HOLD';telemetry()
                        d.save(out/'result.json',dict(status='LIDAR_HOLD',visits=visits,candidate_status=statuses,physical_motion_authorized=False))
                        if attempt or not fault['stop_confirmed'] or 'stop_error' in state:raise
                        for sub in subs:n.destroy_subscription(sub)
                        subs.clear()
                        seed=recover_pose(n,buf,pub,client,state,yaw)
                        ctl.steer=original
                        try:
                            data,segs,guard=planned(tid,seed,targets,5)
                        finally:
                            ctl.steer=guided
                        ctl.allowed=lambda:guard
                        pose=d.refresh(n,buf,pub,client,state,yaw)
                        require(math.dist(pose[:2],seed[:2])<.12,'LOCALIZATION_DRIFT')
                        require(clear_scan(state,fault['scan_ns']),'R737_RECHECK_FAILED')
                        d.save(legdir/'replan.json',data)
                        state.pop('reason',None)
                        phase='NAVIGATING';statuses[tid]='NAVIGATING';telemetry()
                        print('R737_REPLAN',tid,flush=True)
                require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','STOP_OR_CAPTURE_FAILED')
                require(sum(r['after_stop'] and r['stamp_ns']>state['stop_ns'] for r in state['frames'])>=3,'POST_STOP_FRAMES_MISSING')
                evidence=d.inspect_stop(legdir,state,detector)
                for sub in subs:n.destroy_subscription(sub)
                subs.clear();remaining.remove(tid);statuses[tid]='VISITED_'+evidence
                visits.append(dict(target_id=tid,ground_evidence=evidence,stop_confirmed=True,frames=len(state['frames'])))
                phase='STOPPED';emit('events',dict(event='ARRIVED',target_id=tid));telemetry()
                d.save(out/'result.json',dict(status='IN_PROGRESS',visits=visits,candidate_status=statuses,physical_motion_authorized=False))
            phase='STOPPED';telemetry()
            d.save(out/'result.json',dict(status='SURVEY_LIMIT' if remaining else 'PRIORITY_VISITS_COMPLETE',visits=visits,candidate_status=statuses,physical_motion_authorized=False))
            print('R73_RESULT',statuses,flush=True)
            # Keep stopped simulation and panel available until operator STOP or timeout.
            until=time.monotonic()+120
            while time.monotonic()<until and not STOP.exists():
                pub.publish(Twist());rclpy.spin_once(n,timeout_sec=.1)
        finally:
            pub.publish(Twist());ctl.steer=original;n.destroy_timer(timer)
            for sub in subs:n.destroy_subscription(sub)
    def localized_drive(*args, **kwargs):
        (out/'r73_localized.flag').touch()
        return drive(*args, **kwargs)
    ctl.drive=localized_drive;observe.main(out)

def launch(check_only):
    import run,observe,burst,rclpy,cv_bridge,tf2_ros,yaml
    from ament_index_python.packages import get_package_prefix
    for pkg in ('ros_gz_bridge','nav2_map_server','nav2_amcl','nav2_lifecycle_manager'):get_package_prefix(pkg)
    fit,targets,eligible=load_inputs()
    seed=list(map(float,(B/'origin.txt').read_text().split()))
    data,segs,guard=plan_for(sorted(eligible)[0],seed,targets)
    require(not STOP.exists(),'R70_STOP exists')
    out=B/'r73_drives'/secrets.token_hex(6)
    out.mkdir(parents=True)
    print('DRIVE_OUTPUT',out,flush=True)
    os.environ.update(GZ_PARTITION='r54_'+secrets.token_hex(12),ROS_DOMAIN_ID=str(40+os.getpid()%55),ROS_LOCALHOST_ONLY='1')
    os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    world=run.prepare(B/'v2.sdf',out)
    key='/'+os.environ['R54_SIM_KEY']
    bridges=yaml.safe_load((out/'bridge.yaml').read_text())
    writes=[b for b in bridges if b.get('direction')!='GZ_TO_ROS']
    require(len(writes)==1 and writes[0]['direction']=='ROS_TO_GZ' and writes[0]['ros_topic_name']==writes[0]['gz_topic_name']==key and writes[0]['ros_type_name']=='geometry_msgs/msg/Twist','BRIDGE_ISOLATION')
    subprocess.run(['gz','sdf','-k',str(world)],timeout=30,check=True)
    (out/'preview.json').write_text(json.dumps(data))
    if check_only:
        print('R73_DRIVE_CHECK_OK')
        return
    jobs={}
    def start(name,*args,visible=False):
        print('START',name,flush=True)
        with (out/(name+'.log')).open('w') as f:
            jobs[name]=subprocess.Popen(list(map(str,args)),stdout=None if visible else f,stderr=None if visible else subprocess.STDOUT,start_new_session=True)
    def wait(name,limit):
        end=time.monotonic()+limit
        while jobs[name].poll() is None:
            require(not STOP.exists(),'OPERATOR_STOP')
            require(time.monotonic()<end,name+'_TIMEOUT')
            for item in ('server','bridge','air_rgb','air_thermal','air_depth','map','amcl','lifecycle'):
                if item in jobs:require(jobs[item].poll() is None,item+' exited')
            time.sleep(.1)
        require(jobs[name].returncode==0,name+' failed '+(out/(name+'.log')).read_text(errors='replace')[-600:])
    def kill(name,sig):
        try:os.killpg(jobs[name].pid,sig)
        except ProcessLookupError:pass
    try:
        start('server','gz','sim','-s','-r',world)
        start('bridge','ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(out/'bridge.yaml'))
        for channel in ('rgb','thermal','depth'):
            start('air_'+channel,'ros2','run','ros_gz_bridge','parameter_bridge',
                  '/aerial/'+channel+'@sensor_msgs/msg/Image[gz.msgs.Image',
                  '--ros-args','-r','__node:=r735_air_'+channel)
        start('sensors',sys.executable,'ready.py','sensors')
        wait('sensors',70)
        start('gui','gz','sim','-g')
        start('map','ros2','run','nav2_map_server','map_server','--ros-args','-p','use_sim_time:=true','-p','yaml_filename:='+str(B/'enkaz.yaml'))
        start('amcl','ros2','run','nav2_amcl','amcl','--ros-args','--params-file',B/'amcl.yaml','-r','scan:=/rescue_ugv/scan')
        start('lifecycle','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=r70_manager','-p','autostart:=true','-p','use_sim_time:=true','-p',"node_names:=['map_server','amcl']")
        start('map_ready',sys.executable,'ready.py','map')
        wait('map_ready',70)
        os.environ.update(RESCUE_PANEL_RESULTS=str(out),RESCUE_VLA_RESULT=str(out/'result.json'),RESCUE_VICTIM_RESULT=str(out/'result.json'))
        start('drive',sys.executable,'-u','-c',
              "from r739_local import child,Path,sys; child(Path(sys.argv[1]))",out,visible=True)
        loc_deadline=time.monotonic()+200
        while not (out/'r732_camera_ready.flag').exists():
            require(not STOP.exists(),'OPERATOR_STOP')
            require(jobs['drive'].poll() is None,'DRIVE_EXIT_BEFORE_CAMERA_SYNC')
            require(time.monotonic()<loc_deadline,'STARTUP_CAMERA_TIMEOUT')
            time.sleep(.1)
        start('panel','bash',B/'SEVDE_CANLI_WEB_PANEL_V2/baslat.sh','--port','8773')
        print('SEVDE_PANEL http://127.0.0.1:8773/',flush=True)
        wait('drive',6000)
        result=d.load(out/'result.json')
        require('visits' in result,'INCOMPLETE_CAPTURE')
        print('R73_SIM_DONE',result,flush=True)
    finally:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
            for k in jobs:kill(k,sig)
            until=time.monotonic()+3
            while time.monotonic()<until and any(p.poll() is None for p in jobs.values()):time.sleep(.05)
            if all(p.poll() is not None for p in jobs.values()):break
        print('LOGS',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gazebo',action='store_true');args=p.parse_args()
    os.chdir(B);launch(not args.gazebo)
