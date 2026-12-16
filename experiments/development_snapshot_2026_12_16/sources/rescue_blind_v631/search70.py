import os,sys,io,time,math,json,zipfile,subprocess,uuid
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
NAV=ROOT/'nav'
sys.path.insert(0,str(NAV))
from frontier_selector import mission_report
from staging_heading_policy import arrival_heading
from victim_tracker import TrackedGroundRuntime

def observations(out):
    if out['tracking']['duplicate_frame']:return []
    result=[]
    for x in out['targets']:
        im=x.get('image') or {}
        if not (x['state']=='MULTI_OBSERVATION_CONFIRMED' and x['observed_this_frame']
                and x['verification']['confirmed'] and im.get('stamp_ns')==out['stamp_ns']
                and im.get('thermal_support') and im.get('rgb_confidence') is not None
                and 'depth' in im['sensors'] and x['observations']['rgb_thermal_observation_count']>=2):continue
        pos=x['position']['estimated_center']['odom']
        if not pos or not pos['measured_this_frame']:continue
        result.append(dict(id=x['target_id'],odom=pos,map=x['position_map_m'],arrival=x['approach']['arrival_verified'],
                           human_liveness=x['human_liveness'],semantic_confirmed=x['semantic_confirmed']))
    return result

def pixels(m,key):
    enc=m.encoding.lower()
    supported={'rgb':('rgb8','bgr8','rgba8','bgra8'),'depth':('32fc1','r_float32'),'thermal':('16uc1','mono16','l_uint16')}
    if (m.height,m.width)!=(240,320) or enc not in supported[key]:raise ValueError((key,enc,m.height,m.width))
    dt=np.dtype(dict(rgb='u1',depth='f4',thermal='u2')[key])
    n=(4 if 'a' in enc else 3) if key=='rgb' else 1
    ar=np.ndarray((240,320,n),dtype=dt.newbyteorder('>' if m.is_bigendian else '<'),buffer=m.data,
                  strides=(m.step,n*dt.itemsize,dt.itemsize)).astype(dt)
    if key!='rgb':return ar[:,:,0]
    return ar[:,:,2::-1].copy() if enc.startswith('bgr') else ar[:,:,:3].copy()

def ns(s):return s.sec*10**9+s.nanosec
def xyz(v):return [v.x,v.y,v.z]
def quat(q):return [q.x,q.y,q.z,q.w]

def verified(previous,base):
    import hashlib
    def read(path):return json.loads(path.read_text())
    if read(base/'stop_interlock.json')['task_id']!=previous:raise ValueError('LOCK_MISMATCH')
    d=read(base/(previous+'.json'))
    if not (d['task_id']==previous and d['status']=='STOPPED_ALTERNATIVE_PLANNED'
            and d['final_idle_verified'] is True and d['terminal_stop']['verified'] is True
            and d['motion_authorized'] is False and d.get('victim') is None and d['action_status'] in (4,5,6)):
        raise ValueError('STOP_NOT_VERIFIED')
    snap=Path(d['stopped_snapshot'])
    if snap.resolve()!=(base/(previous+'.snapshot.zip')).resolve() or hashlib.sha256(snap.read_bytes()).hexdigest()!=d['stopped_snapshot_sha256']:
        raise ValueError('SNAPSHOT_MISMATCH')
    goal=next((r['goal'] for r in d['recovery'] if r['status']=='PLAN_ONLY_PASSED'),None)
    if not goal or len(goal)!=3 or not all(map(math.isfinite,goal)):raise ValueError('NO_VERIFIED_ALTERNATIVE')
    return goal,snap,d['arrival_clock_ns']

from candidates63 import Cost,proposals,corrected,transit

def options(a,m,visited):
    return proposals(a,m,visited,None,{})

def snapshot(a,m,path):
    b=io.BytesIO()
    np.savez_compressed(b,**a)
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('SLAM_MAP.npz',b.getvalue())
        z.writestr('MAP_REPORT.json',json.dumps(m))


def retry_ok(r,used,limit):
    return (used<limit and r.get('status')=='STOPPED_ALTERNATIVE_PLANNED'
        and r.get('interruption')=='STAGE_TRAVEL_DEVIATION_TF_OR_MAP_GUARD'
        and r.get('failed_guards')==['tf'] and r.get('action_status')==5
        and r.get('action_error_code')==0 and r.get('final_idle_verified') is True
        and r.get('terminal_stop',{}).get('verified') is True
        and r.get('motion_authorized') is False and r.get('restart_required') is True)

def stable(window):
    if len(window)<8 or window[-1][0]-window[0][0]<1200000000:return False
    from rescue_local_policy import local_shift
    t,first,pose=window[0]
    x,y=pose[:2]
    probes=[[x+1.8*i,y+1.8*j] for i,j in [(0,0),(1,0),(-1,0),(0,1),(0,-1)]]
    return all(local_shift(probes,first,f)<=.05 and math.dist(p[:2],pose[:2])<=.05
        and abs(math.remainder(p[2]-pose[2],math.tau))<=math.radians(3) for _,f,p in window)

def live(run,execute,previous,steps,retries):
    base=Path.home()/'.rescue_nav_tasks'
    stop_clock=0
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
    node=rclpy.create_node('rescue_blind_v61',parameter_overrides=[Parameter('use_sim_time',value=True)])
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
    def job(action,goal,snap):
        ident='blind-'+uuid.uuid4().hex[:12]
        req=run/(ident+'.json')
        req.write_text(json.dumps(dict(frame='map',task_id=ident,goal=goal)))
        cmd=cli+[action,'--stack',str(NAV),'--request',str(req),'--snapshot',str(snap)]
        if action=='start':
            cmd=[cli[0],str(NAV/'supervisor_nav/supervisor70.py'),'--stack',str(NAV),'--request',str(req),'--snapshot',str(snap),'--execute-sim','--old-task',args.old_task,'--old-sha',args.old_sha,'--boot-id',args.boot_id]
        emit(action,goal=goal,task=ident)
        with (run/(ident+'.out')).open('w') as f,(run/(ident+'.log')).open('w') as err:
            proc=subprocess.Popen(cmd,stdout=f,stderr=err)
            deadline=time.monotonic()+120
            cancelled=False
            try:
                while proc.poll() is None:
                    tick()
                    if not cancelled and (hits or any(recent) or time.monotonic()>deadline or time.monotonic()-last_wall>8):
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
        visited=[]
        if args.history:
            old=Path(args.history).expanduser()
            records=[json.loads(l) for l in (old/'events.jsonl').read_text().splitlines() if l.strip()]
            done=[e for e in records if e['status']=='STAGE_RESULT' and e.get('status_nav')=='REACHED_AND_STOPPED']
            if not done:raise ValueError('NO_VERIFIED_HISTORY')
            for e in done:
                d=json.loads((old/(e['task']+'.out')).read_text().strip().splitlines()[-1])
                if d['status']!='REACHED_AND_STOPPED' or not d['final_idle_verified']:raise ValueError('HISTORY_INVALID')
                visited.append(d['final_pose'][:2])
            stop_clock=done[-1]['stamp_ns']
        failed=[]
        used=0
        for step in range(steps):
            if not sense():return emit('VERIFY_REQUIRED',observations=hits[:1])
            a,m=capture()
            xy=m['map_chassis_xyz'][:2]
            if step==0 and args.history:
                if math.dist(xy,visited[-1])>.25:raise ValueError('HISTORY_POSE_MISMATCH')
                emit('HISTORY',count=len(visited))
            if previous:
                goal,snap,stop_clock=verified(previous,base)
                if last<stop_clock:raise RuntimeError('SESSION_CLOCK_RESET')
                if math.dist(goal[:2],xy)>1.8:return emit('LONG_RECOVERY_REJECTED')
                if any(math.dist(goal[:2],p)<.45 for p in visited+failed):return emit('REPEATED_RECOVERY')
                goals=[goal]
                emit('RESUME_CHECK',previous=previous,goal=goal)
            else:
                if not (base/'stop_interlock.json').exists():return emit('EXPECTED_OLD_STOP_MISSING')
                snap=run/f'map{step}.zip'
                snapshot(a,m,snap)
                cm=costmap(step)
                if hits or any(recent):return emit('VERIFY_REQUIRED',observations=hits[:1])
                stats={}
                pose,goals=proposals(a,m,visited+failed,cm,stats)
                if not goals:
                    goals=transit(a,m,visited,failed,cm,stats)
                    emit("TRANSIT",**stats)
                    for _ in range(12):tick()
                    if hits or any(recent):return emit("VERIFY_REQUIRED",observations=hits[:1])
                emit('COVERAGE',**stats)
                emit('EXPLORE',alternatives=goals)
            visited.append(xy)
            for goal in goals[:6]:
                if time.monotonic()-last_wall>3:return emit('SENSOR_STALE')
                result=job('plan',goal,snap)
                if hits or any(recent):return emit('VERIFY_REQUIRED',observations=hits[:1])
                if result.get('local_cancel'):return emit('LOCAL_CANCEL')
                adjusted=corrected(result,goal,previous)
                if adjusted:
                    emit('YAW_REPLAN',original=goal,adjusted=adjusted)
                    goal=adjusted
                    result=job('plan',goal,snap)
                    if hits or any(recent) or result.get('local_cancel'):return emit('VERIFY_REQUIRED',observations=hits[:1])
                if result['status']=='PLAN_ONLY_PASSED':break
                if result.get('status')!='BLOCKED':return emit('PLAN_ERROR')
                if result.get('reason') not in ('RuntimeError: NAV2_PREFLIGHT_REJECTED','RuntimeError: ARRIVAL_HEADING_MISMATCH','RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE'):return emit('PLAN_ERROR')
                failed.append(goal[:2])
            else:return emit('NO_ACCEPTED_SHORT_PLAN')
            if not execute:return emit('PLAN_ONLY_PASSED')
            if not sense():return emit('VERIFY_REQUIRED',observations=hits[:1])
            if previous and verified(previous,base)!=(goal,snap,stop_clock):raise ValueError('STOP_CHANGED')
            r=job('start',goal,snap)
            emit('STAGE_RESULT',task=r.get('task_id'),guards=r.get('failed_guards'),travel=r.get('odometry_travel_m'),status_nav=r['status'])
            if hits or any(recent) or r.get('local_cancel') or (base/(r.get('task_id','unknown')+'.cancel')).exists():
                return emit('CHECK_STOP_AND_EVIDENCE',observations=hits[:1])
            if r['status']=='REACHED_AND_STOPPED':
                previous=None
                stop_clock=r['arrival_clock_ns']
                if not sense():return emit('VERIFY_REQUIRED',observations=hits[:1])
                emit('STAGE_VERIFIED',completed=step+1)
            elif step+1<steps and retry_ok(r,used,retries):
                failed.append(goal[:2])
                used+=1
                previous=r['task_id']
                emit('TF_REPLAN',previous=previous,retries_used=used)
            else:return emit('STOP_CHECK_SUPERVISOR',previous=r.get('task_id'))
        emit('STAGE_LIMIT')
    finally:
        (run/'v6_odom.json').write_text(json.dumps(odom))
        node.destroy_node()
        rclpy.try_shutdown()

if __name__=='__main__':
    import argparse,re
    parser=argparse.ArgumentParser()
    parser.add_argument('--old-task',required=True)
    parser.add_argument('--old-sha',required=True)
    parser.add_argument('--boot-id',required=True)
    parser.add_argument('--history',default=None,help=argparse.SUPPRESS)
    parser.add_argument('--resume-from')
    parser.add_argument('--steps',type=int,choices=[1],default=1)
    parser.add_argument('--tf-retries',type=int,choices=[0],default=0)
    parser.add_argument('--execute-sim',action='store_true')
    args=parser.parse_args()
    if args.resume_from or args.history or not args.execute_sim:parser.error('Explicit new simulation only; no history or resume')
    if not re.fullmatch(r'blind-[0-9a-f]{12}',args.old_task) or not re.fullmatch(r'[0-9a-f]{64}',args.old_sha):parser.error('Invalid old lock identity')
    run=ROOT/'runs'/time.strftime('explore70_%Y%m%d_%H%M%S')
    run.mkdir(parents=True)
    print(run,flush=True)
    try: live(run,True,None,1,0)
    finally:
        out=Path('/mnt/c/Users/Esra/Downloads')/('V70_'+run.name+'.zip')
        with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for f in run.iterdir():
                if f.is_file():z.write(f,f.name)
        print('TESHIS',out,flush=True)
