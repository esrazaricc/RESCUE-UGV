"""Gazebo only. At most one supervised observation stage."""
import json,math,sys,time,hashlib,zipfile,io
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from search63 import ROOT,NAV,observations,stable,Cost
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M

def require(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(p.read_text())
def memory(folder,base):
    events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines() if l.strip()]
    start=[e for e in events if e['status']=='start'][-1]
    task=start['task']
    require(read(base/'stop_interlock.json')['task_id']==task,'STOP_ID_CHANGED')
    d=read(base/(task+'.json'))
    require(d['task_id']==task and d['status']=='STOPPED_ALTERNATIVE_PLANNED' and d['final_idle_verified'] and d['terminal_stop']['verified'] and not d['motion_authorized'] and d['interruption']=='SUPERVISOR_CANCEL' and d['action_status']==5,'STOP_NOT_VERIFIED')
    snap=base/(task+'.snapshot.zip')
    require(hashlib.sha256(snap.read_bytes()).hexdigest()==d['stopped_snapshot_sha256'],'STOP_HASH_CHANGED')
    detections=[e for e in events if e['status']=='VERIFY' and start['stamp_ns']<=e['stamp_ns']<=d['arrival_clock_ns']]
    ids={x['id'] for e in detections for x in e['observations']}
    require(len(ids)==1,'AMBIGUOUS_TRACK')
    track=ids.pop()
    times={e['stamp_ns'] for e in detections}
    rows=[json.loads(l) for l in (folder/'tracks.jsonl').read_text().splitlines() if l.strip()]
    evidence=[]
    for r in rows:
        if r['stamp_ns'] not in times or r['duplicate']:continue
        for x in r['targets']:
            im=x.get('image') or {}
            if x['target_id']!=track or not x['observed_this_frame'] or not x['verification']['confirmed']:continue
            if not (im.get('rgb_confidence') and im.get('thermal_support') and 'depth' in im['sensors'] and im['stamp_ns']==r['stamp_ns']):continue
            pos=x['position']['estimated_center']['odom']
            if pos['measured_this_frame'] and pos['frame_id']=='rescue_ugv/odom':
                evidence.append((r['stamp_ns'],pos['xyz_m'],x['position_map_m']['horizontal_95_radius_m']))
    require(len(set(x[0] for x in evidence))>=2,'NEED_TWO_DISTINCT_FRAMES')
    pt=np.median([x[1] for x in evidence],axis=0)
    require(max(math.dist(pt,x[1]) for x in evidence)<.35,'INCONSISTENT_TRACK')
    return dict(task=task,track=track,frames=len(evidence),odom=pt.tolist(),radius=max(x[2] for x in evidence),last_ns=evidence[-1][0],
                old_tf=rows[-1]['map_odom'],old_odom=read(folder/'v6_odom.json')[-1],report=d)
def project(tf,p):
    return (Rotation.from_quat(tf[1]).apply(p)+tf[0])[:2].tolist()
def angle(p,xy):
    return math.remainder(math.atan2(xy[1]-p[1],xy[0]-p[0])-p[2],2*math.pi)
def load_snap(path):
    with zipfile.ZipFile(path) as z:
        return dict(np.load(io.BytesIO(z.read('SLAM_MAP.npz')))),json.loads(z.read('MAP_REPORT.json'))
def candidates(a,m,hint,radius,cm):
    require(m['frame_id']=='map','MAP_FRAME')
    pose=[*m['map_chassis_xyz'][:2],float(Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2])]
    xy=pose[:2];initial=math.dist(xy,hint)
    require(initial>4+radius,'NEAR_TARGET_REQUIRES_NEW_REVIEW')
    yaw=Rotation.from_quat(a['origin_quaternion']).as_euler('xyz')[2]
    guard=MapGuard(a['grid'],float(a['resolution']),a['origin_xyz'][:2],yaw)
    pool=[]
    for length in (1.4,1.2,1.,.85,.7,.6):
        for delta in range(-30,31,2):
            th=math.atan2(hint[1]-xy[1],hint[0]-xy[0])+math.radians(delta)
            goal=[xy[0]+length*math.cos(th),xy[1]+length*math.sin(th),th]
            p=goal[:2];dist=math.dist(hint,p);err=abs(angle(goal,hint))
            if initial-dist<.4 or dist<2.3+radius or err+math.asin(min(1,radius/dist))>math.radians(34):continue
            if not point_report(guard,p,[hint],STOP_MARGIN_M)['verified'] or not guard.check([xy,p]):continue
            if cm.clearance(p)<1.3 or any(cm.clearance(q)<1. for q in np.linspace(xy,p,40)):continue
            pool.append((err+.16*abs(math.remainder(th-pose[2],math.tau))-.35*(initial-dist),goal))
    out=[]
    for _,g in sorted(pool):
        if all(math.dist(g[:2],p[:2])>.15 for p in out):out.append(g)
        if len(out)==6:break
    return pose,out
def session(mem,tf,odom,m):
    d=mem['report'];p=d['final_pose']
    require(m['receipt_clock_ns']>=d['arrival_clock_ns'],'SESSION_CLOCK_RESET')
    require(math.dist(m['map_chassis_xyz'][:2],p[:2])<=.10,'STOP_POSITION_CHANGED')
    yaw=Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2]
    require(abs(math.remainder(yaw-p[2],math.tau))<=math.radians(5),'STOP_HEADING_CHANGED')
    old=mem['old_odom']
    require(odom[1:3]==old[1:3] and math.dist(odom[3][:2],old[3][:2])<=.1,'ODOMETRY_CHANGED')
    rot=(Rotation.from_quat(old[4]).inv()*Rotation.from_quat(odom[4])).magnitude()
    require(rot<=math.radians(5),'ODOMETRY_ROTATED')
    hint=project(tf,mem['odom'])
    require(math.dist(hint,project(mem['old_tf'],mem['odom']))<=.35,'PROJECTION_CHANGED')
    return hint

from search63 import xyz,quat,pixels,ns,TrackedGroundRuntime,snapshot,corrected
import subprocess,uuid
def linked(mem,hint,m,src):
    from queue67 import provisional,associate,order
    reg=read(src/'registration.json')
    air=read(src/'inventory.json')
    old=read(src/'MAP_REPORT.json')
    require(old['frame_id']==m['frame_id']=='map' and
            mem['last_ns']<reg['aerial_stamp_ns']<=old['receipt_clock_ns']<=m['receipt_clock_ns'],'SESSION_CLOCK_OR_FRAME')
    require(math.dist(m['map_chassis_xyz'],old['map_chassis_xyz'])<=.1,'AIR_SESSION_MOVED')
    require((Rotation.from_quat(m['map_chassis_quat']).inv()*Rotation.from_quat(old['map_chassis_quat'])).magnitude()<=math.radians(5),'AIR_SESSION_ROTATED')
    rows=provisional(air['queue'],reg,old)
    require(rows and len({r['id'] for r in rows})==len(rows),'NO_UNIQUE_AIR_QUEUE')
    require(all(len(r['hint_map'])==2 and all(map(math.isfinite,r['hint_map'])) and 0<r['radius']<float('inf') for r in rows),'INVALID_GEOMETRY')
    links=associate(rows,[dict(id=mem['task']+'_'+mem['track'],xy=hint,radius=mem['radius'])])
    require(len(links)==1 and not links[0]['ambiguous'],'NO_UNIQUE_LINK')
    match=links[0]
    first=next(r for r in rows if r['id']==match['air'])
    radius=max(mem['radius'],first['radius']+match['gap_m'])
    return dict(review_first=first['id'],link=match,rows=rows,other_candidates=order([r for r in rows if r!=first],m['map_chassis_xyz']),
                radius=radius,motion_authorized=False,search_complete=False,confirmed_people=0)

def review(mem,hint,m,run):
    src=Path.home()/'rescue_multi65'
    folders=sorted(src.glob('MULTI65_????????_??????'))
    require(folders,'MISSING_MULTI65')
    q=linked(mem,hint,m,folders[-1])
    q['source']=folders[-1].name
    (run/'review.json').write_text(json.dumps(q,indent=2,allow_nan=False))
    print('AIR_GROUND_REVIEW',q['review_first'],'OTHER',q['other_candidates'],'GAP_M',round(q['link']['gap_m'],3),flush=True)
    return q

def live(run,folder,mem,execute=False):
    base=Path.home()/'.rescue_nav_tasks'
    stop_clock=mem['report']['arrival_clock_ns']
    import rclpy
    from rclpy.time import Time
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data as qos,QoSProfile,DurabilityPolicy
    from nav_msgs.msg import OccupancyGrid,Odometry
    from sensor_msgs.msg import Image
    from tf2_ros import Buffer,TransformListener,TransformException
    from collections import deque,Counter
    tr=TrackedGroundRuntime(ROOT/'tracking_config.json')
    rclpy.init()
    node=rclpy.create_node('rescue_viewcheck_v64',parameter_overrides=[Parameter('use_sim_time',value=True)])
    buf=Buffer()
    listener=TransformListener(buf,node)
    maps=deque(maxlen=1)
    frames={}
    counts=Counter()
    odom=[]
    hits=[]
    last=0
    last_wall=0
    recent=deque(maxlen=8)
    window=deque(maxlen=8)
    def image(m,k):
        counts[k]+=1
        t=ns(m.header.stamp)
        if t>last:frames.setdefault(t,{})[k]=m
        while len(frames)>30:del frames[min(frames)]
    def od(m):
        p=m.pose.pose
        row=[ns(m.header.stamp),m.header.frame_id,m.child_frame_id,xyz(p.position),quat(p.orientation)]
        if odom and row[0]<odom[-1][0]:raise RuntimeError('CLOCK_RESET')
        if not odom or row[0]>odom[-1][0]:
            accepted,why=tr.add_odometry(*row)
            if not accepted:raise RuntimeError((why,row[1:3]))
            odom.append(row)
    node.create_subscription(OccupancyGrid,'/map',lambda msg: maps.append(msg),QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(Odometry,'/model/rescue_ugv/odometry',od,qos)
    for k,s in [('rgb','camera'),('thermal','thermal'),('depth','depth')]:
        node.create_subscription(Image,'/rescue_ugv/'+s,lambda m,key=k:image(m,key),qos)
    def emit(status,**kw):
        d=dict(status=status,frames=counts['processed'],stamp_ns=last,**kw)
        print(json.dumps(d,ensure_ascii=False),flush=True)
        with (run/'events.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
    def tick():
        nonlocal last,last_wall
        rclpy.spin_once(node,timeout_sec=.02)
        if not odom:return
        for t in sorted(frames,reverse=True):
            if len(frames[t])!=3 or t>odom[-1][0] or t<odom[0][0]:continue
            if abs(node.get_clock().now().nanoseconds-t)>1500000000:continue
            try:tf=buf.lookup_transform('map','rescue_ugv/odom',Time(nanoseconds=t)).transform
            except TransformException:continue
            if tr.tracker.poses.lookup(t)[0] is None:continue
            tr.add_transform(t,'map','rescue_ugv/odom',xyz(tf.translation),quat(tf.rotation))
            try:
                ch=buf.lookup_transform('map','rescue_ugv/chassis',Time(nanoseconds=t)).transform
                yaw=float(Rotation.from_quat(quat(ch.rotation)).as_euler('xyz')[2])
                window.append((t,dict(translation=xyz(tf.translation),quat=quat(tf.rotation)),[*xyz(ch.translation)[:2],yaw]))
            except TransformException:window.clear()
            a={k:pixels(m,k) for k,m in frames[t].items()}
            out=tr.step(t,**a,sensor_stamps_ns=dict.fromkeys(a,t))
            last=t
            last_wall=time.monotonic()
            for old in list(frames):
                if old<=t:del frames[old]
            counts['processed']+=1
            found=observations(out)
            hits.extend(found)
            recent.append(bool(out['candidate_count'] or found))
            np.savez_compressed(run/f'v6_{t:020}.npz',stamp_ns=t,**a)
            with (run/'tracks.jsonl').open('a') as f:
                f.write(json.dumps(dict(stamp_ns=t,duplicate=out['tracking']['duplicate_frame'],candidates=out['candidate_count'],targets=out['targets'],map_odom=[xyz(tf.translation),quat(tf.rotation)]))+'\n')
            if found:emit('VERIFY',observations=found)
            break
    def capture():
        m=maps[-1]
        tf=buf.lookup_transform('map','rescue_ugv/chassis',Time())
        now=node.get_clock().now().nanoseconds
        if m.header.frame_id!='map' or abs(now-ns(tf.header.stamp))>2500000000:raise RuntimeError('MAP_TF_INVALID')
        p=m.info.origin
        return dict(grid=np.array(m.data,dtype=np.int8).reshape(m.info.height,m.info.width),resolution=m.info.resolution,
            origin_xyz=xyz(p.position),origin_quaternion=quat(p.orientation)),dict(frame_id='map',receipt_clock_ns=now,
            map_chassis_xyz=xyz(tf.transform.translation),map_chassis_quat=quat(tf.transform.rotation))
    def costmap(step):
        from nav2_msgs.srv import GetCostmap
        client=node.create_client(GetCostmap,'/global_costmap/get_costmap')
        try:
            if not client.wait_for_service(timeout_sec=4.):raise RuntimeError('COSTMAP_UNAVAILABLE')
            future=client.call_async(GetCostmap.Request())
            deadline=time.monotonic()+6
            while not future.done():
                tick()
                if time.monotonic()>deadline:raise RuntimeError('COSTMAP_TIMEOUT')
            cm=future.result().map
            meta=cm.metadata
            if cm.header.frame_id!='map' or abs(Rotation.from_quat(quat(meta.origin.orientation)).as_euler('xyz')[2])>.001:raise RuntimeError('COSTMAP_FRAME')
            g=np.array(cm.data,dtype=np.uint8).reshape(meta.size_y,meta.size_x)
            origin=xyz(meta.origin.position)[:2]
            np.savez_compressed(run/f'cost{step}.npz',grid=g,resolution=meta.resolution,origin=origin)
            return Cost(g,meta.resolution,origin)
        finally:node.destroy_client(client)
    cli=['/usr/bin/python3',str(NAV/'supervisor_nav/supervisor_nav.py')]
    def job(goal,snap,moving=False):
        action='start' if moving else 'plan'
        ident='blind-'+uuid.uuid4().hex[:12]
        req=run/(ident+'.json')
        req.write_text(json.dumps(dict(frame='map',task_id=ident,goal=goal)))
        cmd=cli+[action,'--stack',str(NAV),'--request',str(req),'--snapshot',str(snap)]
        if moving:cmd+=['--execute-sim','--resume-from',mem['task']]
        emit(action,goal=goal,task=ident)
        with (run/(ident+'.out')).open('w') as f,(run/(ident+'.log')).open('w') as err:
            proc=subprocess.Popen(cmd,stdout=f,stderr=err)
            deadline=time.monotonic()+120
            cancelled=False
            try:
                while proc.poll() is None:
                    tick()
                    if not cancelled and (hits or time.monotonic()>deadline or time.monotonic()-last_wall>8):
                        c=subprocess.run(cli+["cancel",ident],stdout=err,stderr=err)
                        cancelled=c.returncode==0
            finally:
                if proc.poll() is None:
                    subprocess.run(cli+['cancel',ident])
                    proc.wait()
        result=json.loads((run/(ident+'.out')).read_text().strip().splitlines()[-1])
        emit('SUPERVISOR',result=result.get('status'),interruption=result.get('interruption'),idle=result.get('final_idle_verified'),error=result.get("error") or result.get("reason"))
        if result.get('checks'):
            check=result['checks'][-1]
            v=check.get('validation') or {}
            emit('PLAN_DETAIL',reason=v.get('reason') or check.get('reason'),clearance=v.get('clearance_m'),required=v.get('required_m'))
        if cancelled:result['local_cancel']=True
        return result
    try:
        def sense():
            deadline=time.monotonic()+60
            window.clear()
            while time.monotonic()<deadline:
                tick()
                if hits:return False
                if maps and window and window[-1][0]==last and stable(window):
                    if last<stop_clock:raise RuntimeError('SESSION_CLOCK_RESET')
                    if time.monotonic()-last_wall<2:return not any(recent)
            raise RuntimeError(f'STABLE_SENSOR_TIMEOUT {counts} map={len(maps)} tf={len(window)}')
        def observed():
            for r in hits[-3:]:
                delta=math.dist(mem['odom'][:2],r['odom']['xyz_m'][:2])
                emit('NEW_TRACK_REVIEW',offset_m=delta,identity_confirmed=False)
            return emit('VERIFY_REQUIRED',confirmed_observations=len(hits))
        if not sense():return observed()
        a,m=capture()
        tf=window[-1][1]
        hint=session(mem,[tf['translation'],tf['quat']],odom[-1],m)
        queue=review(mem,hint,m,run)
        mem['radius']=queue['radius']
        snap=run/'map0.zip'
        snapshot(a,m,snap)
        snap=base/(mem['task']+'.snapshot.zip')
        old,_=load_snap(snap)
        require(all(np.allclose(a[k],old[k],rtol=0,atol=1e-6) for k in a),'STOP_MAP_CHANGED')
        cm=costmap(0)
        if hits or any(recent):return observed()
        pose,opts=candidates(a,m,hint,mem['radius'],cm)
        emit('HISTORICAL_HINT',track=mem['track'],age_s=(last-mem['last_ns'])/1e9,
             measured_frames=mem['frames'],distance_m=math.dist(pose[:2],hint),
             bearing_deg=math.degrees(angle(pose,hint)),reliable=False,options=len(opts))
        for goal in opts:
            if not sense():return observed()
            result=job(goal,snap)
            if hits or any(recent):return observed()
            if result.get('local_cancel'):return emit('LOCAL_CANCEL')
            fix=corrected(result,goal,None)
            if fix and in_view(fix,hint,mem['radius']):
                emit('YAW_REPLAN',adjusted=fix)
                result=job(fix,snap)
                goal=fix
                if hits or any(recent):return observed()
                if result.get('local_cancel'):return emit('LOCAL_CANCEL')
            if result['status']=='PLAN_ONLY_PASSED':
                issued=time.monotonic()
                if not sense():return observed()
                _,m2=capture()
                t=window[-1][1]
                current=memory(folder,base)
                require(current['task']==mem['task'],'TASK_CHANGED')
                new=session(current,[t['translation'],t['quat']],odom[-1],m2)
                latest=review(current,new,m2,run)
                require(latest['source']==queue['source'] and latest['review_first']==queue['review_first'],'LINK_CHANGED')
                if not in_view(goal,new,latest['radius']):return emit('VIEW_CHANGED')
                emit('VIEW_PLAN_ONLY_PASSED',goal=goal,expected_bearing_deg=math.degrees(angle(goal,new)),
                     estimated_distance_m=math.dist(goal[:2],new),motion_authorized=False,stop_lock_preserved=True)
                if not execute:return
                from recovery67 import admit
                require(time.monotonic()-last_wall<2 and not hits and not any(recent),'STALE_OR_NEW_CANDIDATE')
                admit(base,current,result,goal,snap,latest,run,issued)
                emit('RECOVERY_VERIFIED',previous=mem['task'],plan=result['task_id'])
                r=job(goal,snap,True)
                emit('STAGE_RESULT',task=r.get('task_id'),status_nav=r['status'],guards=r.get('failed_guards'),
                     travel=r.get('odometry_travel_m'),idle=r.get('final_idle_verified'),stop_lock=(base/'stop_interlock.json').exists())
                if r['status']!='REACHED_AND_STOPPED' or not r.get('final_idle_verified') or not r.get('terminal_stop',{}).get('verified'):
                    return emit('CHECK_STOP',observations=hits[-2:])
                stop_clock=r['arrival_clock_ns']
                prior=len(hits)
                window.clear()
                deadline=time.monotonic()+60
                while time.monotonic()<deadline:
                    tick()
                    if len(window)==8 and window[0][0]>stop_clock and stable(window) and window[-1][0]==last:
                        t,f,p=window[-1]
                        target=project([f['translation'],f['quat']],mem['odom'])
                        return emit('VIEW_STOPPED',new_ground_observations=len(hits)-prior,
                                    observations=hits[-2:],estimated_distance_m=math.dist(p[:2],target),
                                    bearing_deg=math.degrees(angle(p,target)),arrival_verified=False,
                                    identity_confirmed=False,search_complete=False)
                return emit('POST_STOP_SENSOR_TIMEOUT')
            if result.get('reason') not in ('RuntimeError: NAV2_PREFLIGHT_REJECTED','RuntimeError: ARRIVAL_HEADING_MISMATCH','RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE'):return emit('PLAN_ERROR')
        emit('NO_VIEW_PLAN')
    finally:
        (run/'v6_odom.json').write_text(json.dumps(odom))
        node.destroy_node()
        rclpy.try_shutdown()

def in_view(goal,hint,radius):
    d=math.dist(goal[:2],hint)
    return d>=2.30+radius and abs(angle(goal,hint))+math.asin(radius/d)<=math.radians(34)

if __name__=='__main__':
    if sys.argv[1:] not in ([],['--execute-sim']):raise SystemExit('Usage: bash view67.sh [--execute-sim]')
    execute=bool(sys.argv[1:])
    sys.argv=sys.argv[:1]
    folder=ROOT/'runs'/'v631_20261214_232013'
    run=ROOT/'runs'/time.strftime('view67_%Y%m%d_%H%M%S')
    run.mkdir(parents=True)
    print(run,flush=True)
    try:
        mem=memory(folder,Path.home()/'.rescue_nav_tasks')
        live(run,folder,mem,execute)
    finally:
        out=Path('/mnt/c/Users/Esra/Downloads')/('V67_'+run.name+'.zip')
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for f in run.iterdir():
                if f.is_file() and not f.name.startswith('v6_0'):z.write(f,f.name)
            for f in sorted(run.glob('v6_0*.npz'))[-8:]:z.write(f,f.name)
        print('TESHIS',out,flush=True)
