"""R77 Gazebo simulation only. Multi-view evidence and local alarms."""
import alerts771 as alarm
import sahra_komut as commands
import argparse, json, math, os, secrets, signal, subprocess, sys, time, shutil
from pathlib import Path
import numpy as np
import drive734 as d
import controller as ctl
from geometry import read, inspect_path
from registration import rotate

from scipy.ndimage import distance_transform_edt
B=Path(__file__).resolve().parent
STOP=B/'R70_STOP'
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def load_inputs():
    import hashlib
    require(hashlib.sha256((B/"r771.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="4e4dd9c4b8d8723e3ff0c56c6c149978f65cef6bcb46719f3669d2631d861cd5","R771_SOURCE_VERSION_MISMATCH")
    for filename,expected in {'controller.py': '4036a484b30a71e13d3639f5d069e2fe62cb04a14b8c5e388da7b147d10be404', 'drive734.py': '107606455014041a960302c9bc723591810d5dc432fdb61d4954605110f38cf8', 'observe.py': '4f01e224bb819d267d6617a059cc839e93f4f076f4c528abc442def54b5474ba'}.items():
        require(hashlib.sha256((B/filename).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected,'VERSION_MISMATCH '+filename)
    import vla_runtime as v
    v.verify_files()
    require(not STOP.exists(),'OPERATOR_STOP')
    require(shutil.disk_usage('/mnt/c').free>=10*1024**3,'HOST_DISK_LOW')
    for name in ('enkaz','reference','test'):read(name+'.pgm')
    print('R75_EMPTY_START',flush=True)

# Camera calibration for the Gazebo rig only. No victim coordinates.
VIEWS={'aerial':0.,'r50b':2.,'survey6':6.,'survey8':8.}
def camera_world(src,out):
    import copy,xml.etree.ElementTree as ET
    tree=ET.parse(src)
    world=tree.find('world')
    rig=next((model for model in world.findall('model') if any(el.text=='/aerial/rgb' for el in model.findall('link/sensor/topic'))),None)
    require(rig is not None and rig.findtext('static') in ('1','true'),'NO_AERIAL_RIG')
    for name,x in VIEWS.items():
        if name=='aerial':cam=rig
        else:
            cam=next((model for model in world.findall('model') if any(el.text=='/'+name+'/rgb' for el in model.findall('link/sensor/topic'))),None)
            if cam is None:
                cam=copy.deepcopy(rig);cam.set('name','r75_'+name)
                cam.find('pose').text=f'{x} 0 30 0 1.5707963267948966 0'
                for el in cam.findall('link/sensor/topic'):
                    el.text=el.text.replace('/aerial/','/'+name+'/')
                world.append(cam)
        require(cam.findtext('static') in ('1','true'),'STATIC_CAMERA_REQUIRED')
        require(np.allclose(list(map(float,cam.findtext('pose').split())),[x,0,30,0,math.pi/2,0]),'CAMERA_POSE')
        sensors=cam.findall('link/sensor')
        require({el.findtext('topic') for el in sensors}=={'/'+name+'/'+k for k in ('rgb','thermal','depth')},'RIG_TOPICS')
        for el in sensors:
            # These are only the static overview cameras. Keep ground streams unchanged.
            el.find('update_rate').text='0.5'
            require(el.findtext('camera/image/width')=='640' and el.findtext('camera/image/height')=='640'
                    and abs(float(el.findtext('camera/horizontal_fov'))-math.pi/3)<.0001,'CAMERA_CALIBRATION')
    dst=out/'r75_scene.sdf'
    tree.write(dst,encoding='utf-8',xml_declaration=True)
    return dst

def blobs(view,stamp,a,boxes):
    from scipy.ndimage import label,find_objects
    z=a['depth'];t=a['thermal']
    require(t.shape==z.shape==(640,640) and a['rgb'].shape==(640,640,3),'FRAME_SHAPE')
    mask=(t>30000)&np.isfinite(z)&(z>=24)&(z<=30.5)
    require(mask.mean()<.10,'THERMAL_SATURATION')
    labels,n=label(mask,np.ones((3,3)))
    groups=[]
    for i,(ys,xs) in enumerate(find_objects(labels),1):
        v,u=np.where(labels[ys,xs]==i)
        if len(u)<4:continue
        v+=ys.start;u+=xs.start
        depth=z[v,u]
        pts=np.c_[VIEWS[view]+(319.5-v)*depth/554.2562584,(319.5-u)*depth/554.2562584,30-depth]
        groups.append((pts,u,v))
    # Merge close fragments without counting isolated hot pixels as new targets.
    rows=[]
    for pts,u,v in sorted(groups,key=lambda q:-len(q[0])):
        xy=np.median(pts,axis=0)
        prev=next((r for r in rows if math.dist(r['warm_xyz'][:2],xy[:2])<.50),None)
        if prev is not None:
            prev['_pts']=np.vstack((prev['_pts'],pts))
            prev['warm_xyz']=np.median(prev['_pts'],axis=0).tolist()
            b=prev['box']
            prev['box']=[min(b[0],int(u.min())),min(b[1],int(v.min())),max(b[2],int(u.max()+1)),max(b[3],int(v.max()+1))]
        else:
            rows.append(dict(view=view,stamp=stamp,warm_xyz=xy.tolist(),_pts=pts,
                box=[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)]))
    for row in rows:
        row['pixels']=len(row.pop('_pts'))
        x,y,u,v=row['box']
        hits=[c for c in boxes if min(u,c['box'][2])>max(x,c['box'][0]) and min(v,c['box'][3])>max(y,c['box'][1])]
        row['detector_support']=bool(hits)
        row['thermal_box']=list(row['box'])
        if hits:
            best=max(hits,key=lambda c:c.get('confidence') or 0.)
            row['box']=best['box']
        row['confidence']=max((c['confidence'] for c in hits if c.get('confidence') is not None),default=None)
        row['source']='thermal_depth'
    return rows

def project(rows,fit):
    for row in rows:
        row['xy']=(rotate(np.array([row['warm_xyz'][:2]]),fit['yaw'])[0]+fit['offset']).tolist()
    return rows

def fuse(rows):
    groups=[]
    for r in sorted(rows,key=lambda r:-r['pixels']):
        if r['pixels']<8:continue
        near=[g for g in groups if math.dist(g[0]['xy'],r['xy'])<=.48]
        if not near:groups.append([r])
        elif len(near)==1 and all(t['view']!=r['view'] for t in near[0]):near[0].append(r)
    good=[];review=[]
    for g in groups:
        xy=np.median([t['xy'] for t in g],axis=0).tolist()
        rec=dict(xy=xy,views=[r['view'] for r in g],peak=max(r['pixels'] for r in g),
                 sensor_hits=sum(r['detector_support'] for r in g))
        if len(g)>=2 and rec['peak']>=24 and all(abs(v)<16 for v in xy):good.append(rec)
        else:review.append(rec)
    good.sort(key=lambda r:r['xy'])
    return {'S75-%03d'%i:r for i,r in enumerate(good,1)},review

def sense(n,view,detector,selection=False):
    import r70_live as live
    try:
        gn,an,g,a=capture75(n,view,25 if selection else 65)
    except RuntimeError as exc:
        if str(exc)!='LIVE_SYNC_TIMEOUT' or STOP.exists():raise
        if selection:return None
        print('R75_RETRY_STATIONARY',view,flush=True)
        gn,an,g,a=capture75(n,view)
    boxes=live.candidates(detector.infer('aerial',an,**a,sensor_stamps_ns=dict.fromkeys(a,an)),view,an)
    rows=blobs(view,an,a,boxes)
    live.measure(rows,g,a)
    return gn,an,g,a,rows

def select771(n,detector,plans,tracks,targets,fit):
    order=sorted(VIEWS,key=lambda v:(-sum(v in tracks[k]['views'] for k in plans),v=='aerial'))
    usable=False
    for turn in (1,2):
        for view in order:
            require(not STOP.exists(),'OPERATOR_STOP')
            print('R771_TRY',view,turn,flush=True)
            sample=sense(n,view,detector,selection=True)
            if sample is None:
                print('R771_SYNC_SKIP',view,flush=True)
                continue
            gn,an,g,a,rows=sample
            if not (0<=an-gn<=500000000 and 0<=n.get_clock().now().nanoseconds-an<=2000000000):
                print('R771_STALE_SKIP',view,flush=True)
                continue
            usable=True
            matched=match75(project(rows,fit),targets)
            ready=sorted(set(matched)&set(plans))
            if ready:return (view,gn,an,g,a,matched,ready),True
    return None,usable

def scan75(n,detector,out):
    import r70_live as live
    rows=[]
    for view in VIEWS:
        require(not STOP.exists(),'OPERATOR_STOP')
        gn,an,g,a,obs=sense(n,view,detector)
        (out/'r732_camera_ready.flag').touch()
        np.savez_compressed(out/(view+'.npz'),**a)
        rows.extend(obs)
        print('R75_SCAN',view,an,'blobs',len(obs),flush=True)
    occupied=np.frombuffer(read('reference.pgm'),np.uint8).reshape(640,640)[::-1]!=254
    fit=live.align68(out,occupied)
    fit=json.loads(json.dumps(fit,default=lambda x:np.asarray(x).tolist()))
    d.save(out/'fit.json',fit)
    require(fit['preview_ok'] and abs(fit['yaw'])<=2 and np.linalg.norm(fit['offset'])<=.3,'FIT_REVIEW')
    tracks,review=fuse(project(rows,fit))
    d.save(out/'discovery.json',dict(tracks=tracks,review=review,observations=rows,fit=fit,physical_motion_authorized=False))
    print('R75_DISCOVERED',len(tracks),'REVIEW',len(review),flush=True)
    return tracks,fit

def match75(rows,targets):
    matches={};amb=set()
    for row in rows:
        if row['pixels']<8:continue
        ids=[k for k,p in targets.items() if math.dist(row['xy'],p)<=.4]
        if len(ids)!=1:continue
        k=ids[0]
        if k in matches:amb.add(k)
        matches[k]=dict(row,track=k)
    return {k:r for k,r in matches.items() if k not in amb}

def capture75(n,view,timeout=65):
    import rclpy,r70_live as live
    from sensor_msgs.msg import Image as Msg
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    cv=CvBridge();buffers={'ground':{},'aerial':{}};subs=[]
    floor=n.get_clock().now().nanoseconds
    def receive(msg,x,k):
        t=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if t<=floor:return
        b=buffers[x]
        b.setdefault(t,{})[k]=msg
        while len(b)>32:del b[min(b)]
    try:
        for x in buffers:
            for k in live.K:
                name='/'+view+'/'+k if x=='aerial' else '/rescue_ugv/'+('camera' if k=='rgb' else k)
                subs.append(n.create_subscription(Msg,name,lambda msg,x=x,k=k:receive(msg,x,k),qos_profile_sensor_data))
        until=time.monotonic()+timeout
        while time.monotonic()<until:
            require(not STOP.exists(),'STOP')
            rclpy.spin_once(n,timeout_sec=.05)
            pair=live.select(buffers,'aerial',floor)
            if pair and 0<=n.get_clock().now().nanoseconds-pair[1]<=2e9:
                g,a=pair
                def decode(messages):
                    return {
                        k:cv.imgmsg_to_cv2(
                            msg,'rgb8' if k=='rgb' else 'passthrough'
                        ).copy()
                        for k,msg in messages.items()
                    }
                return g,a,decode(buffers['ground'][g]),decode(buffers['aerial'][a])
        print('CAMERA_SYNC_DIAGNOSTICS',view,flush=True)
        print('CLOCK',n.get_clock().now().nanoseconds,'FLOOR',floor,flush=True)
        for view,buffer in buffers.items():
            print(view,'timestamps',len(buffer),flush=True)
            for stamp,channels in sorted(buffer.items()):
                print(stamp,sorted(channels),flush=True)
        raise RuntimeError('LIVE_SYNC_TIMEOUT')
    finally:
        for sub in subs:n.destroy_subscription(sub)

def search75(occupied,extra,start,goal,avoid):
    import math
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from geometry import inspect_path
    free=~occupied.copy()
    free[[0,-1],:]=False;free[:,[0,-1]]=False
    free=distance_transform_edt(free)>.50/.05
    free &= distance_transform_edt(~extra)>.35/.05
    yy,xx=np.indices(free.shape)*.05-15.975
    for x,y in avoid:free&=(xx-x)**2+(yy-y)**2>1.30**2
    x,y=[math.floor((i+16)*20) for i in start]
    if not(0<=x<640 and 0<=y<640 and free[y,x]):return None,None
    root=y*640+x
    us=[];vs=[];ws=[]
    for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
        m=free&np.roll(free,(-dy,-dx),(0,1))&np.roll(free,-dy,0)&np.roll(free,-dx,1)
        u=np.flatnonzero(m)
        us.append(u);vs.append(u+dy*640+dx);ws.append(np.full(u.size,math.hypot(dx,dy)))
    graph=coo_matrix((np.concatenate(ws),(np.concatenate(us),np.concatenate(vs))),shape=(free.size,)*2).tocsr()
    dist,prev=dijkstra(graph,directed=False,indices=root,return_predecessors=True)
    radius=np.hypot(xx-goal[0],yy-goal[1])
    ids=np.flatnonzero((radius>=1.6)&(radius<=4.5)&np.isfinite(dist.reshape(free.shape)))
    def pos(i):return [float(xx.flat[i]),float(yy.flat[i])]
    def mask(ok):return np.where(ok[::-1],254,0).astype('uint8').tobytes()
    raw=mask(~occupied)
    for i in ids[np.argsort(np.where(radius.flat[ids]<=2.3,dist[ids],1e6+radius.flat[ids]))]:
        end=pos(i)
        near=[a+.8*(b-a) for a,b in zip(end,goal)]
        if inspect_path([end,near],end,near,raw)['passed']:break
    else:return None,None
    length=float(dist[i])*.05
    route=[end]
    while i!=root:
        i=prev[i]
        if i<0:return None,None
        route.append(pos(i))
    route=[start]+route[::-1]
    if not inspect_path(route,start,end,mask(free))['passed']:return None,None
    return dict(status='PREVIEW_ONLY',points=route,length_m=math.dist(start,pos(root))+length,
                yaw_rad=math.atan2(goal[1]-end[1],goal[0]-end[0])),mask(free)


def plan_for(tid,seed,targets,extra=0):
    maps=[read(str(B/(n+'.pgm'))) for n in ('enkaz','reference','test')]
    a,b,c=[np.frombuffer(m,np.uint8).reshape(640,640)[::-1]!=254 for m in maps]
    if extra:
        from scipy.ndimage import binary_dilation
        # Increase obstacle margins only. Keep original masks near the start.
        iy,ix=np.ogrid[:640,:640]
        away=(ix*.05-15.975-seed[0])**2+(iy*.05-15.975-seed[1])**2>1.2**2
        a,b,c=[m|(away & binary_dilation(m,iterations=extra)) for m in (a,b,c)]
    centers=list(targets.values()); plan,grid=search75(a,b|c,seed[:2],targets[tid],centers)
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
    v,w,dist=ctl.steer(seed,segs,goal,[0])
    if v==0 and w==0:
        require(dist<.07 and abs(math.remainder(goal[2]-seed[2],math.tau))<=.07,'DRY_ENDPOINT')
        point=seed[:2]
        require(all(inspect_path([point,point],seed,goal,m)['passed']
                    for m in maps+[grid,guard]),'DRY_MAP')
        print('R753_STATIONARY_PASS',tid,dist,flush=True)
    else:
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
    for cells in range(extra,0,-1):
        require(not STOP.exists(),'OPERATOR_STOP')
        try:
            return plan_for(tid,seed,targets,cells)
        except RuntimeError as e:
            if str(e) not in ('NO_SAFE_PATH','MAP_RECHECK','CORNER_CHECK','DRY_MAP',
                               'DRY_ENDPOINT','DRY_TIMEOUT','PATH_DEVIATION','PREDICTED_MAP_HOLD'):
                raise
            print('R75_MARGIN_RETRY',tid,cells,str(e),flush=True)
    return plan_for(tid,seed,targets)

def pause755(n,send,state,pub,refresh,clock,deadline,callback):
    import rclpy
    from std_srvs.srv import Empty
    send()
    callback(True)
    state['stop_confirmed']=False
    def zero():
        send()
        check(not STOP.exists(),'OPERATOR_STOP')
        check(n.get_clock().now().nanoseconds>=clock,'CLOCK_REVERSED')
    stop_check(n,zero,state)
    check(state.get('stop_confirmed') and 'stop_error' not in state,'STOP_NOT_CONFIRMED')
    finish=min(time.monotonic()+20,deadline)
    previous=max(clock,state['scan_ns'])
    last=clock
    count=0
    request=0.
    while rclpy.ok() and time.monotonic()<finish:
        zero()
        if time.monotonic()>=request and refresh.service_is_ready():
            refresh.call_async(Empty.Request())
            request=time.monotonic()+.6
        rclpy.spin_once(n,timeout_sec=.03)
        now=n.get_clock().now().nanoseconds
        check(not STOP.exists(),'OPERATOR_STOP')
        check(now>=last,'CLOCK_REVERSED')
        check('first_uncertain' not in state,'POSE_UNCERTAIN')
        last=now
        if state['scan_ns']>previous:
            count=count+1 if clear_scan(state,previous) else 0
            previous=state['scan_ns']
        if (count>=3 and now>clock and stopped(state)
            and state['odom_ns']>clock and state['amcl_ns']>clock
            and -.3e9<=now-state['scan_ns']<=.75e9
            and -.3e9<=now-state['odom_ns']<=.4e9
            and -.4e9<=now-state['amcl_ns']<=.8e9):
            zero()
            state['stop_confirmed']=False
            print('R755_INPUTS_READY',now,'scans',count,flush=True)
            return now
    raise RuntimeError('R755_RECOVERY_TIMEOUT')

def leg737(n,buf,state,out,yaw,k,segments,goal,pub,refresh,subscriptions,callback):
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
    approach=[];last_sample=0;state['approach77']=[]
    subscribed=False;images={};cv=CvBridge();stopstamp=0
    def receive(m,k):
        t=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        if t>0:images.setdefault(t,{})[k]=m
        if len(images)>112:del images[min(images)]
    def subscribe():
        for k,topic in [('rgb','camera'),('thermal','thermal'),('depth','depth')]:
            subscriptions.append(n.create_subscription(Image,'/rescue_ugv/'+topic,lambda m,k=k:receive(m,k),qos_profile_sensor_data))
    recovering=False;stall_at=None;stall_count=0
    active=False;seen_clock=-1;last=-1;wall=time.monotonic();deadline=wall+600;stationary=None;trace=state['trace']=[]
    state['status']='HOLD';state['goal']=goal;state['monitoring']=True;state['refresh_count']=0
    try:
        while time.monotonic()<deadline:
            rclpy.spin_once(n,timeout_sec=.04)
            check('first_uncertain' not in state,'POSE_UNCERTAIN '+str(state.get('first_uncertain')))
            now=n.get_clock().now().nanoseconds
            check(not STOP.exists(),'OPERATOR_STOP')
            elapsed=time.monotonic()-wall
            if now<seen_clock or elapsed>=2:
                send()
                cause='CLOCK_REVERSED' if now<seen_clock else 'CLOCK_STALLED'
                state['clock751']=dict(now=now,previous=seen_clock,last_control=last,
                    seconds=elapsed,scan_ns=state['scan_ns'],odom_ns=state['odom_ns'])
                print('R751',cause,state['clock751'],flush=True)
                if cause=='CLOCK_REVERSED':raise RuntimeError(cause)
                if stall_at is None:stall_at=now
                check(now-stall_at>=0,'CLOCK_REVERSED')
                stall_count+=1
                if now-stall_at>=10**9:
                    stall_at=now;stall_count=1
                check(stall_count<=3,'R755_NO_CLOCK_PROGRESS')
                seen_clock=pause755(n,send,state,pub,refresh,now,deadline,callback)
                wall=time.monotonic()
                last=seen_clock
                stationary=None;stopstamp=0;images.clear()
                recovering=True
                continue
            fresh=now>seen_clock
            seen_clock=now
            if now-last<50000000 and not (fresh and now>last and elapsed>=.5):continue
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
            if recovering:
                check(stopped(state),'RECOVERY_DRIFT')
                check(now-lag>state['clock751']['now'],'RECOVERY_TF')
                check(not STOP.exists(),'OPERATOR_STOP')
                callback(False);recovering=False
                check(not STOP.exists(),"OPERATOR_STOP")
                check(time.monotonic()-wall<2,"RECOVERY_DELAY")
                print('R755_SAME_ROUTE',k,round(dist,2),'m',flush=True)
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
            if dist<3.0 and not subscribed:
                subscribe();subscribed=True
            if subscribed and not stopstamp and .15<dist<2.8 and len(approach)<12:
                stamps=[t for t in images if last_sample<t<=now and now-t<800000000 and len(images[t])==3]
                if stamps:
                    ts=max(stamps)
                    try:
                        hh=buf.lookup_transform('map','rescue_ugv/chassis',Time(nanoseconds=ts)).transform
                        pp=[hh.translation.x,hh.translation.y,yaw(hh.rotation)]
                        if all(math.dist(pp[:2],x[1][:2])>=.18 for x in approach):
                            approach.append((ts,pp,dict(images[ts])))
                        last_sample=ts
                    except TransformException:pass
            if stopstamp:
                times=burst.select(images,stopstamp,now)
                check(now-stopstamp<6000000000,'CAPTURE_TIMEOUT')
                if not burst.ready(times,stationary):continue
                if len([t for t in times if t>stopstamp])<6 and now-stopstamp<3000000000:continue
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
                state['approach77']=[(ts,pp,{channel:cv.imgmsg_to_cv2(msg,'rgb8' if channel=='rgb' else 'passthrough').copy() for channel,msg in group.items()}) for ts,pp,group in approach if ts<stopstamp]
                lag=state['final_odometry']['t']-rows[-1]['stamp_ns']
                state.update(status='SIM_POSE_REACHED_BURST',frames=rows,stop_minus_last_frame_ns=lag)
                print('SAVED_FRAMES',len(rows),'AUDIT_SCANS',len(audit),'STOP_LAG_MS',lag/1e6,flush=True)
            except Exception as exc:
                state.update(status='HOLD',reason=str(exc))
                raise

def restored_visits(targets,session):
    if not session:return []
    require(re.fullmatch('[0-9a-f]{12}',session),'INVALID_SESSION')
    root=B/'r75_drives'/session
    result=d.load(root/'result.json')
    previous=d.load(root/'discovery.json')['tracks']
    require(result['physical_motion_authorized'] is False and len(previous)==len(targets),'SURVEY_CHANGED')
    mapping={}
    for old,r in previous.items():
        keys=[k for k,p in targets.items() if math.dist(p,r['xy'])<=.4]
        require(len(keys)==1 and keys[0] not in mapping.values(),'SURVEY_MISMATCH '+old)
        mapping[old]=keys[0]
    restored=[]
    for item in result['visits']:
        old=item['target_id'];key=mapping[old]
        src=item.get('source_session',session)
        sid=item.get('source_target',old)
        require(re.fullmatch('[0-9a-f]{12}',src) and re.fullmatch('S75-[0-9]+',sid),'INVALID_SOURCE')
        folder=B/'r75_drives'/src/sid
        report=d.load(folder/'ground_review_v2.json')
        require(item['stop_confirmed'] is True and item['frames']>=3 and report['after_stop']>=3
                and report['status']==item['ground_evidence'] and report['processed']>=3
                and len(list(folder.glob('frame_*.npz')))>=3 and math.dist(item['map_xy'],targets[key])<=.4
                and all(v['target_id']!=key for v in restored),'VISIT_MISMATCH '+old)
        restored.append(dict(item,target_id=key,source_session=src,source_target=sid))
    return restored

def child(out,session=''):
    import observe,burst,r70_live as live,vla_runtime as v,rclpy
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    from std_msgs.msg import String
    from rclpy.qos import qos_profile_sensor_data
    load_inputs();burst.select=d.post_only
    detector=d.perception(('ground','aerial')); model=v.Runtime()
    def drive(n,buf,state,folder,yaw):
        pub=n.create_publisher(Twist,'/'+os.environ['R54_SIM_KEY'],1)
        client=n.create_client(Empty,'/request_nomotion_update')
        topics={'alerts':'/rescue/vla/alerts','model':'/rescue/r46/model','victims':'/rescue/vla/victims','mission':'/rescue/vla/mission_status','events':'/rescue/vla/events'}
        pubs={k:n.create_publisher(String,t,qos_profile_sensor_data) for k,t in topics.items()}
        d.save(out/'result.json',dict(status='SCANNING',visits=[],candidate_status={},physical_motion_authorized=False))
        alerts=alarm.initial(out.name,'LIVE')
        def alarm_emit(channel,payload):
            msg=String();msg.data=json.dumps(dict(payload,session_id=out.name),allow_nan=False)
            pubs[channel].publish(msg)
        tracks,fit=scan75(n,detector,out)
        alerts['phase']='SURVEY'
        targets={k:r['xy'] for k,r in tracks.items()}
        remaining=set(targets)
        review_attempts=dict.fromkeys(targets,0)
        statuses=dict.fromkeys(targets,'PENDING')
        visits=restored_visits(targets,session)
        for item in visits:
            key=item['target_id']
            remaining.remove(key)
            statuses[key]='VISITED_'+item['ground_evidence']
            if item.get('victim_confirmed') and item.get('evidence77',{}).get('sim_verified'):
                statuses[key]='SIM_VERIFIED'
            picture=alarm.preview(B/'r75_drives'/item['source_session']/item['source_target']/'ground_review_last.png')
            alarm.add(alerts,key,targets[key],'CARRIED',item.get('evidence77'),picture)
        for key in sorted(remaining):
            alarm.notify(out,alerts,alarm_emit,key,targets[key],'CANDIDATE')
        carried=len(visits)
        def confirmed():
            return {v['target_id'] for v in visits if v.get('victim_confirmed') and v.get('evidence77',{}).get('sim_verified')}
        print('R752_RESTORED',carried,'REMAINING',sorted(remaining),flush=True)
        phase='SURVEY';selected=None
        def record(status):
            alerts['phase']=status
            alerts['confirmed_count']=len(confirmed())
            alarm.save(out/'alerts77.json',alerts)
            d.save(out/'result.json',dict(status=status,discovered=len(targets),visits=visits,resumed_from=session,carried=carried,new_visits=len(visits)-carried,
                candidate_status=statuses,physical_motion_authorized=False,confirmed_count=len(confirmed()),verification_mode="SIM_MULTISENSOR",last_pose=state.get("estimated_pose",state.get("amcl"))))
        record('SURVEY')
        def emit(k,payload):
            msg=String();msg.data=json.dumps(dict(payload,session_id=out.name),allow_nan=False);pubs[k].publish(msg)
        def telemetry():
            emit('victims',{'targets':[dict(target_id=k,map_xy=p,eligible_for_visit=statuses[k]=='READY',mission={'visit_verified':k in confirmed()},r73_status=statuses[k]) for k,p in sorted(targets.items())]})
            emit('mission',dict(state=phase,selected_target=selected,reported=sorted(confirmed()),candidate_status=statuses,physical_motion_authorized=False))
        timer=n.create_timer(.5,telemetry)
        original=ctl.steer;subs=[]
        console=commands.Console(STOP,out)
        zero=lambda:pub.publish(Twist())
        spin=lambda:rclpy.spin_once(n,timeout_sec=.08)
        soft_plan_errors=('NO_SAFE_PATH','MAP_RECHECK','CORNER_CHECK','DRY_MAP','DRY_ENDPOINT','DRY_TIMEOUT','PATH_DEVIATION','PREDICTED_MAP_HOLD')
        manual_index=0
        def manual_plan(seed,kind,amount):
            # Original R77.1 map checks; use the stricter search margins for all manual moves.
            maps=[read(str(B/(name+'.pgm'))) for name in ('enkaz','reference','test')]
            a,b,c=[np.frombuffer(m,np.uint8).reshape(640,640)[::-1]!=254 for m in maps]
            free=~a.copy();free[[0,-1],:]=False;free[:,[0,-1]]=False
            free=(distance_transform_edt(free)>.50/.05)&(distance_transform_edt(~(b|c))>.35/.05)
            yy,xx=np.indices(a.shape)*.05-15.975
            for x,y in targets.values():free&=(xx-x)**2+(yy-y)**2>1.30**2
            guard=np.where(free[::-1],254,0).astype('uint8').tobytes()
            goal=list(seed)
            if kind=='spin':goal[2]=math.remainder(seed[2]+amount,math.tau)
            elif kind=='forward':
                goal[0]+=amount*math.cos(seed[2]);goal[1]+=amount*math.sin(seed[2])
            elif kind!='observe':raise ValueError('INVALID_MANUAL_ACTION')
            points=np.linspace(seed[:2],goal[:2],max(2,1+math.ceil(math.dist(seed[:2],goal[:2])/.025))).tolist()
            if not all(inspect_path(points,seed,goal,m)['passed'] for m in maps+[guard]):return None
            ctl.allowed=lambda:guard
            try:d.dry(dict(seed=seed,goal=goal),[points],guard)
            except RuntimeError as exc:
                if str(exc) in soft_plan_errors:return None
                raise
            return [points],goal,guard

        def manual_step(kind,amount):
            nonlocal manual_index,phase
            require(not STOP.exists(),'OPERATOR_STOP')
            ctl.steer=original
            seed=d.refresh(n,buf,pub,client,state,yaw)
            if kind=='observe':
                goal=list(seed)  # no route and no nonzero velocity request
            else:
                plan=manual_plan(seed,kind,amount)
                if plan is None:
                    console.log('MANUAL_REJECT',reason='MAP_OR_CLEARANCE',action=kind)
                    return None
                segs,goal,guard=plan
                ctl.allowed=lambda:guard
                pose=d.refresh(n,buf,pub,client,state,yaw)
                require(math.dist(pose[:2],seed[:2])<.07 and abs(math.remainder(pose[2]-seed[2],math.tau))<.07,'LOCALIZATION_DRIFT')
            manual_index+=1; folder=out/f'manual_{manual_index:04d}';folder.mkdir()
            state.pop('stop_error',None);state.pop('approach77',None);state.pop('reason',None)
            phase='MANUAL';telemetry();record(phase)
            def on_clock(hold):
                nonlocal phase
                phase='HOLD' if hold else 'MANUAL';telemetry();record(phase)
            try:
                if kind=='observe':
                    import sahra_passive
                    sahra_passive.capture(n,buf,state,folder,seed,yaw,pub,client,STOP,os.environ['R54_SIM_KEY'])
                else:
                    leg737(n,buf,state,folder,yaw,folder.name,segs,goal,pub,client,subs,on_clock)
                require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','STOP_OR_CAPTURE_FAILED')
                poses={r['stamp_ns']:r['map_pose'] for r in state['frames'] if r['after_stop']}
                require(len(poses)>=3,'POST_STOP_FRAMES_MISSING')
                d.inspect_stop(folder,state,detector)
                samples=list(alarm.post_samples(folder,poses))
                proofs={k:alarm.assess(k,tracks,samples,True) for k in sorted(targets)}
                d.save(folder/'manual_evidence.json',proofs)
                console.log('MANUAL_RESULT',action=kind,requested=amount,goal=goal,pose=state['estimated_pose'],
                    stop_confirmed=True,current_verified=[k for k,v in proofs.items() if v['sim_verified']],report_added=False)
                return proofs
            finally:
                zero()
                for sub in subs:n.destroy_subscription(sub)
                subs.clear();state.pop('approach77',None)
                ctl.steer=original

        def manual_job(key,value):
            if key in ('safe_forward','escape'):
                # Select only a map-checked short maneuver; never bypass original LiDAR stop.
                seed=d.refresh(n,buf,pub,client,state,yaw)
                options=[0,math.pi/4,-math.pi/4,math.pi/2,-math.pi/2] if key=='safe_forward' else [math.pi/2,-math.pi/2,math.pi/4,-math.pi/4]
                for angle in options:
                    candidate=list(seed);candidate[2]=math.remainder(seed[2]+angle,math.tau)
                    if (not angle or manual_plan(seed,'spin',angle)) and manual_plan(candidate,'forward',.3):
                        steps=([('spin',angle)] if angle else [])+[('forward',.3)];break
                else:
                    console.log('MANUAL_REJECT',reason='NO_SAFE_SHORT_MANEUVER');return
            elif key in ('inspect','verify'):steps=[('observe',0.)]
            else:steps=commands.motion_steps(key,value)
            for kind,amount in steps:
                if not console.boundary(zero,spin):return
                if manual_step(kind,amount) is None:return

        job=None;index=-1;visible_id=None;fatal=None
        try:
            while not STOP.exists():
                if not console.boundary(zero,spin):break
                if job is None:
                    phase='IDLE';selected=None;telemetry();record(phase)
                    console.done()
                    request=console.next(zero,spin)
                    if request is None:break
                    mode,value,operator_text=request
                    visible_id=None
                    if mode=='plan_only':
                        seed=d.refresh(n,buf,pub,client,state,yaw)
                        previews={}
                        for k in sorted(remaining):
                            require(not STOP.exists(),'OPERATOR_STOP')
                            try:
                                data,_,_=planned(k,seed,targets,4)
                                previews[k]=dict(goal=data['goal'],corners=data['corners'],extra_cells=data['extra_cells'])
                                try:
                                    alt,_,_=planned(k,seed,targets,5)
                                    if alt['corners']!=data['corners']:
                                        previews[k]['alternative']=dict(goal=alt['goal'],corners=alt['corners'],extra_cells=alt['extra_cells'])
                                    else:previews[k]['alternative_status']='NO_DISTINCT_ROUTE'
                                except RuntimeError as exc:
                                    if str(exc) not in soft_plan_errors:raise
                                    previews[k]['alternative_status']=str(exc)
                            except RuntimeError as exc:
                                if str(exc) not in soft_plan_errors:raise
                                previews[k]={'blocked':str(exc)}
                        console.log('PLAN_PREVIEW',alternatives=previews);continue
                    if mode=='visible':
                        proof=manual_step('observe',0.)
                        ids=[k for k in sorted(remaining) if proof and proof[k]['sim_verified']]
                        if len(ids)!=1:
                            console.log('VISIBLE_REJECT',reason='NO_UNIQUE_CURRENT_VERIFIED_TARGET',candidates=ids);continue
                        visible_id=ids[0]
                    elif mode not in ('all','single','nearest'):
                        manual_job(mode,value);continue
                    job=mode
                if not remaining:
                    console.log('SEARCH_END',reason='NO_UNVISITED_CANDIDATE',confirmed=len(confirmed()))
                    job=None;continue
                index+=1
                require(not STOP.exists(),'OPERATOR_STOP')
                phase='SURVEY';selected=None;telemetry()
                seed=d.refresh(n,buf,pub,client,state,yaw)
                plans={}
                for k in sorted(remaining):
                    if visible_id is not None and k!=visible_id:continue
                    require(not STOP.exists(),'OPERATOR_STOP')
                    try:
                        plans[k]=planned(k,seed,targets,4)
                        statuses[k]='PLANNED'
                    except RuntimeError as exc:
                        if str(exc) not in ('NO_SAFE_PATH','MAP_RECHECK','CORNER_CHECK','DRY_MAP','DRY_ENDPOINT','DRY_TIMEOUT','PATH_DEVIATION','PREDICTED_MAP_HOLD'):raise
                        statuses[k]=str(exc)
                if not plans:
                    console.log("SEARCH_END",reason="NO_SAFE_PLAN");job=None;continue
                choice,usable=select771(n,detector,plans,tracks,targets,fit)
                if not choice:
                    for k in plans:statuses[k]='NOT_VISIBLE' if usable else 'CAMERA_SYNC_HOLD'
                    phase='HOLD';telemetry()
                    record('NOT_VISIBLE' if usable else 'CAMERA_SYNC_HOLD')
                    print('R771_NO_FRESH_TARGET',sorted(plans),flush=True)
                    console.log('SEARCH_END',reason='NO_FRESH_TARGET');job=None;continue
                view,gn,an,g,a,matched,ready=choice
                for k in plans:statuses[k]='READY' if k in ready else 'NOT_VISIBLE'
                telemetry()
                print('R75_READY',view,ready,flush=True)
                # Nearest is constrained to fresh, matched targets with original complete plans.
                if job=='nearest':ready=[min(ready,key=lambda k:math.dist(seed[:2],targets[k]))]
                cmd='Enkazı keşfet ve kazazede adaylarını incele.'
                console.log('AUTO_SELECTION_SCOPE',mode=job,operator_command=operator_text,model_command=cmd,eligible=ready)
                inp,slots=live.pack(v,g,a,gn,an,cmd,[matched[k] for k in ready])
                y,ms=model.infer(inp);pred=v.decision(y,slots,cmd,'R75_LIVE',ms)
                visit=out/('decision_%02d.json'%index);d.save(visit,pred);emit('model',pred)
                if pred['raw_action']!='VERIFY' or not pred['selected_target']:
                    console.log('SEARCH_END',reason='VLA_NO_VERIFY');job=None;continue
                tid=pred['selected_target']['target_id'];require(tid in ready,'UNKNOWN_SELECTION')
                if len(slots)>1:
                    probe=live.probe(v,model,inp,slots,cmd);d.save(out/('order_%02d.json'%index),probe)
                    require(probe['stable'] and all(t['track']==tid for t in probe['trials']),'UNSTABLE_TARGET')
                with console.lock: paused=console.paused
                if paused:continue  # resume from a new pose and fresh inference
                selected=tid; data,segs,guard=plans[tid];ctl.allowed=lambda:guard
                pose=d.refresh(n,buf,pub,client,state,yaw)
                require(math.dist(pose[:2],seed[:2])<.12,'LOCALIZATION_DRIFT')
                data.update(view=view,standoff_m=math.dist(data['goal'][:2],targets[tid]));legdir=out/tid
                if legdir.exists():
                    archive=out/(tid+'_review_'+str(index))
                    require(not archive.exists(),'ARCHIVE_EXISTS')
                    legdir.rename(archive)
                legdir.mkdir();d.save(legdir/'drive.json',data)
                phase='NAVIGATING';statuses[tid]='NAVIGATING';telemetry()
                print('R75_LIVE_ONNX',tid,'VERIFY',flush=True)
                def guided(p,segments,goal,cursor):
                    require(not STOP.exists(),'OPERATOR_STOP')
                    return original(p,segments,goal,cursor)
                ctl.steer=guided
                state.update(target=tid,status='HOLD',stop_confirmed=False)
                def clock_event(hold):
                    nonlocal phase
                    phase='HOLD' if hold else 'NAVIGATING'
                    statuses[tid]='CLOCK_STALLED' if hold else 'NAVIGATING'
                    telemetry()
                    record('CLOCK_STALLED' if hold else 'IN_PROGRESS')
                    if hold:
                        with (legdir/'clock_pauses.jsonl').open('a') as f:
                            print(json.dumps(state['clock751']),file=f)
                retries={'LIDAR_HOLD':1}
                for attempt in range(2):
                    require(not STOP.exists(),'OPERATOR_STOP')
                    state.pop('fault737',None)
                    state['stop_confirmed']=False
                    print('R737_ROUTE',tid,'extra_cells',data['extra_cells'],'attempt',attempt+1,flush=True)
                    try:
                        leg737(n,buf,state,legdir,yaw,tid,segs,data['goal'],pub,client,subs,clock_event)
                        break
                    except RuntimeError as exc:
                        cause=str(exc)
                        if cause!='LIDAR_HOLD':
                            phase='HOLD';statuses[tid]=cause;telemetry();record(cause)
                            raise
                        fault=state['fault737']
                        fault.update(stop_confirmed=bool(state.get('stop_confirmed')),target=tid,cause=cause)
                        d.save(legdir/('lidar_'+str(attempt)+'.json'),fault)
                        phase='HOLD';statuses[tid]=cause;telemetry();record(cause)
                        print('R751_HOLD',tid,cause,'stop',fault['stop_confirmed'],flush=True)
                        if cause=='CLOCK_REVERSED' or STOP.exists():raise
                        if not retries[cause] or not fault['stop_confirmed'] or 'stop_error' in state:raise
                        retries[cause]-=1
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
                        require(not STOP.exists(),'OPERATOR_STOP')
                        d.save(legdir/('replan_%d.json'%attempt),data)
                        d.save(legdir/'replan.json',data)
                        state.pop('reason',None)
                        phase='NAVIGATING';statuses[tid]='NAVIGATING';telemetry()
                        print('R751_REPLAN',tid,cause,flush=True)
                require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','STOP_OR_CAPTURE_FAILED')
                require(sum(r['after_stop'] and r['stamp_ns']>state['stop_ns'] for r in state['frames'])>=3,'POST_STOP_FRAMES_MISSING')
                extra=[]
                for ts,pp,raw in state.pop('approach77',[]):
                    require(not STOP.exists(),'OPERATOR_STOP')
                    pub.publish(Twist())
                    res=detector.infer('ground',ts,**raw,sensor_stamps_ns=dict.fromkeys(raw,ts))
                    boxes=live.candidates(res,'ground',ts)
                    extra.append((raw,boxes,pp,ts,'approach'))
                    np.savez_compressed(legdir/f'approach_{ts}.npz',**raw)
                evidence=d.inspect_stop(legdir,state,detector)
                poses={r['stamp_ns']:r['map_pose'] for r in state['frames'] if r['after_stop']}
                samples=list(alarm.post_samples(legdir,poses))+extra
                proof=alarm.assess(tid,tracks,samples,state['stop_confirmed'] and len(poses)>=3)
                proof.update(approach=[dict(stamp_ns=ts,map_pose=pp,boxes=boxes) for _,boxes,pp,ts,_ in extra],post_poses=poses)
                d.save(legdir/'evidence77.json',proof)
                verified=proof['sim_verified']
                alarm.notify(out,alerts,alarm_emit,tid,targets[tid],'SIM_VERIFIED' if verified else 'REVIEW',proof,alarm.preview(legdir/'ground_review_last.png'))
                for sub in subs:n.destroy_subscription(sub)
                subs.clear()
                review_attempts[tid]+=1
                if verified or review_attempts[tid]>=2:
                    remaining.discard(tid)
                statuses[tid]='SIM_VERIFIED' if verified else ('RETRY_PENDING' if tid in remaining else 'VISITED_'+evidence)
                visits[:]=[v for v in visits if v['target_id']!=tid]
                print('R771_REVIEW_ATTEMPT',tid,review_attempts[tid],'VERIFIED',verified,flush=True)
                visits.append(dict(target_id=tid,map_xy=targets[tid],standoff_m=math.dist(data['goal'][:2],targets[tid]),victim_confirmed=verified,evidence77=proof,ground_evidence=evidence,stop_confirmed=True,frames=len(state['frames'])))
                phase='STOPPED';emit('events',dict(event='ARRIVED',target_id=tid));telemetry()
                record('IN_PROGRESS')
                if job!='all':job=None
            held=phase=='HOLD'
            if not held:phase='STOPPED';telemetry()
            if not held:record('NO_CANDIDATES' if not targets else 'INCOMPLETE' if remaining else 'DISCOVERED_VISITS_COMPLETE')
            print('R75_RESULT','discovered',len(targets),'visited',len(visits),'confirmed',len(confirmed()),statuses,flush=True)
        except Exception as exc:
            if STOP.exists() and str(exc)=='OPERATOR_STOP':
                console.log('OPERATOR_STOPPED')
            else:
                fatal=str(exc);phase='HOLD';record(fatal);raise
        finally:
            zero();ctl.steer=original
            try:
                stop_check(n,zero,state)
                console.log('FINAL_STOP',stop_confirmed=bool(state.get('stop_confirmed')))
                if fatal is None:record('OPERATOR_STOPPED' if STOP.exists() else 'STOPPED')
                require(state.get('stop_confirmed'),'FINAL_STOP_NOT_CONFIRMED')
            finally:
                console.close();n.destroy_timer(timer)
                for sub in subs:n.destroy_subscription(sub)
    def localized_drive(*args, **kwargs):
        (out/'r73_localized.flag').touch()
        return drive(*args, **kwargs)
    ctl.drive=localized_drive;observe.main(out)

def launch(check_only,session='',no_gui=False):
    import run,observe,burst,rclpy,cv_bridge,tf2_ros,yaml
    from ament_index_python.packages import get_package_prefix
    for pkg in ('ros_gz_bridge','nav2_map_server','nav2_amcl','nav2_lifecycle_manager'):get_package_prefix(pkg)
    load_inputs()
    data=dict(status='EMPTY_START',targets=[],physical_motion_authorized=False)
    require(not STOP.exists(),'R70_STOP exists')
    out=B/'r75_drives'/secrets.token_hex(6)
    out.mkdir(parents=True)
    print('DRIVE_OUTPUT',out,flush=True)
    os.environ.update(GZ_PARTITION='r54_'+secrets.token_hex(12),ROS_DOMAIN_ID=str(40+os.getpid()%55),ROS_LOCALHOST_ONLY='1')
    os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    world=camera_world(run.prepare(B/'v2.sdf',out),out)
    key='/'+os.environ['R54_SIM_KEY']
    bridges=yaml.safe_load((out/'bridge.yaml').read_text())
    writes=[b for b in bridges if b.get('direction')!='GZ_TO_ROS']
    require(len(writes)==1 and writes[0]['direction']=='ROS_TO_GZ' and writes[0]['ros_topic_name']==writes[0]['gz_topic_name']==key and writes[0]['ros_type_name']=='geometry_msgs/msg/Twist','BRIDGE_ISOLATION')
    subprocess.run(['gz','sdf','-k',str(world)],timeout=30,check=True)
    (out/'preview.json').write_text(json.dumps(data))
    if check_only:
        print('R75_CHECK_OK')
        return
    import tempfile
    socket_dir=tempfile.TemporaryDirectory(prefix='sahra_cmd_')
    os.chmod(socket_dir.name,0o700)
    os.environ['SAHRA_COMMAND_SOCKET']=str(Path(socket_dir.name)/'control.sock')
    jobs={}
    def start(name,*args,visible=False):
        print('START',name,flush=True)
        with (out/(name+'.log')).open('w') as f:
            jobs[name]=subprocess.Popen(list(map(str,args)),stdout=None if visible else f,stderr=None if visible else subprocess.STDOUT,start_new_session=True)
    def wait(name,limit):
        end=time.monotonic()+limit
        stop_at=None
        while jobs[name].poll() is None:
            if STOP.exists():
                if name!='drive':raise RuntimeError('OPERATOR_STOP')
                if stop_at is None:stop_at=time.monotonic()
                require(time.monotonic()-stop_at<12,'OPERATOR_STOP_TIMEOUT')
            require(time.monotonic()<end,name+'_TIMEOUT')
            for item in ('server','bridge','map','amcl','lifecycle')+tuple(k for k in jobs if k.startswith('air_')):
                if item in jobs:require(jobs[item].poll() is None,item+' exited')
            time.sleep(.1)
        require(jobs[name].returncode==0,name+' failed '+(out/(name+'.log')).read_text(errors='replace')[-600:])
    def kill(name,sig):
        try:os.killpg(jobs[name].pid,sig)
        except ProcessLookupError:pass
    try:
        alarm_server=alarm.serve(out)
        start('server','gz','sim','-s','-r',world)
        start('bridge','ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(out/'bridge.yaml'))
        for view in VIEWS:
            for channel in ('rgb','thermal','depth'):
                start('air_'+view+'_'+channel,'ros2','run','ros_gz_bridge','parameter_bridge',
                      '/'+view+'/'+channel+'@sensor_msgs/msg/Image[gz.msgs.Image',
                      '--ros-args','-r','__node:=r75_'+view+'_'+channel)
        start('sensors',sys.executable,'ready.py','sensors')
        wait('sensors',70)
        if not no_gui:start('gui','gz','sim','-g')
        start('map','ros2','run','nav2_map_server','map_server','--ros-args','-p','use_sim_time:=true','-p','yaml_filename:='+str(B/'enkaz.yaml'))
        start('amcl','ros2','run','nav2_amcl','amcl','--ros-args','--params-file',B/'amcl.yaml','-r','scan:=/rescue_ugv/scan')
        start('lifecycle','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=r70_manager','-p','autostart:=true','-p','use_sim_time:=true','-p',"node_names:=['map_server','amcl']")
        start('map_ready',sys.executable,'ready.py','map')
        wait('map_ready',70)
        os.environ.update(RESCUE_PANEL_RESULTS=str(out),RESCUE_VLA_RESULT=str(out/'result.json'),RESCUE_VICTIM_RESULT=str(out/'result.json'))
        start('drive',sys.executable,'-u','-c',
              "from r771_sahra import child,Path,sys; child(Path(sys.argv[1]),sys.argv[2])",out,session,visible=True)
        loc_deadline=time.monotonic()+200
        while not (out/'r732_camera_ready.flag').exists():
            require(not STOP.exists(),'OPERATOR_STOP')
            require(jobs['drive'].poll() is None,'DRIVE_EXIT_BEFORE_CAMERA_SYNC')
            require(time.monotonic()<loc_deadline,'STARTUP_CAMERA_TIMEOUT')
            time.sleep(.1)
        start('panel',sys.executable,'-u',B/'sahra_web_panel.py',out,'--vla-result',out/'result.json','--victim-result',out/'result.json','--port','8773')
        print('SEVDE_PANEL http://127.0.0.1:8773/',flush=True)
        wait('drive',6000)
        result=d.load(out/'result.json')
        require('visits' in result,'INCOMPLETE_CAPTURE')
        print('R75_SIM_DONE',result,flush=True)
    finally:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
            for k in jobs:kill(k,sig)
            until=time.monotonic()+3
            while time.monotonic()<until and any(p.poll() is None for p in jobs.values()):time.sleep(.05)
            if all(p.poll() is not None for p in jobs.values()):break
        if 'alarm_server' in locals():alarm_server.shutdown();alarm_server.server_close()
        if (out/'alerts77.json').exists():
            summary=alarm.load(out/'alerts77.json')
            summary['mode']='ARCHIVE'
            (out/'alarm_report.html').write_text(alarm.page(summary),encoding='utf-8')
        socket_dir.cleanup()
        print('LOGS',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gazebo',action='store_true') 
    p.add_argument('--resume',default='')
    p.add_argument('--no-gui',action='store_true')
    args=p.parse_args()
    if args.resume:
        require(re.fullmatch('[0-9a-f]{12}',args.resume) and (B/'r75_drives'/args.resume/'result.json').is_file(),'INVALID_RESUME')
    os.chdir(B);launch(not args.gazebo,args.resume,args.no_gui)
