"""Training-only, bounded open-field simulation oracle. Never bridge to ROS or physical robot."""
import argparse,collections,json,math,os,pathlib,threading,time,xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
P=pathlib.Path
KEYS=('rgb','depth','thermal','lidar','odom','truth')
TRUTH_TOPIC='/model/rescue_ugv/pose'
SUFFIX={'rgb':'camera','depth':'depth','thermal':'thermal','lidar':'scan','odom':'odom'}
INSTRUCTION='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
YAW0=-.55

def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def yaw(q):return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def dist(p,q):return math.hypot(p[0]-q[0],p[1]-q[1])
def relative(p,o):
    dx,dy=p[0]-o[0],p[1]-o[1];c,s=math.cos(o[2]),math.sin(o[2]);return [c*dx+s*dy,-s*dx+c*dy,wrap(p[2]-o[2]),p[3],p[4]]
def write(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def clone(src,dest,prefix,check_assets=True):
    src=P(src);tree=ET.parse(src);w=tree.getroot().find('world');assert w is not None
    models={m.get('name'):m for m in w.findall('model')}
    if set(models)!={'rescue_ugv','victim_01','positive_test_ground'} or w.findall('include'):raise ValueError('not the expected empty positive scene')
    robot=models['rescue_ugv'];victim=models['victim_01'];vp=list(map(float,victim.findtext('pose').split()));rp=list(map(float,robot.findtext('pose').split()))
    if dist(vp,(3,0))>.001 or dist(rp,(0,0))>.001 or victim.findtext('static')!='true':raise ValueError('unexpected scene positions')
    robot.find('pose').text=f'0 0 {rp[2]} 0 0 {YAW0}'
    link=robot.find("link[@name='chassis']");dd=robot.find("plugin[@name='gz::sim::systems::DiffDrive']")
    if dd is None:raise ValueError('missing drive')
    for k,sname in [('rgb','front_camera'),('depth','victim_depth_camera'),('thermal','thermal_camera'),('lidar','lidar')]:
        s=link.find(f"sensor[@name='{sname}']");s.find('topic').text=prefix+'/'+SUFFIX[k]
    for k,v in [('topic',prefix+'/cmd_vel'),('odom_topic',prefix+'/odom'),('tf_topic',prefix+'/tf'),('odom_publish_frequency','50'),('min_linear_velocity','0'),('max_linear_velocity','0.12'),('min_angular_velocity','-0.25'),('max_angular_velocity','0.25'),('max_linear_acceleration','0.3'),('min_linear_acceleration','-0.5'),('max_angular_acceleration','0.6'),('min_angular_acceleration','-0.8')]:
        x=dd.find(k)
        if x is None:x=ET.SubElement(dd,k)
        x.text=v
    pp=ET.SubElement(robot,'plugin',{'name':'gz::sim::systems::PosePublisher','filename':'gz-sim-pose-publisher-system'})
    for k,v in [('publish_link_pose','false'),('publish_sensor_pose','false'),('publish_collision_pose','false'),('publish_visual_pose','false'),('publish_nested_model_pose','false'),('publish_model_pose','true'),('use_pose_vector_msg','true'),('static_publisher','false'),('update_frequency','50')]:
        ET.SubElement(pp,k).text=v
    for u in tree.iter('uri'):
        val=(u.text or '').strip()
        if val.startswith('../') or val.startswith('./'):
            resolved=(src.parent/val).resolve()
            if check_assets and not resolved.is_file():raise FileNotFoundError(resolved)
            u.text=str(resolved)
    w.set('name','rescue_expert_pilot');tree.write(dest,encoding='utf-8',xml_declaration=True)
    return {'target_world_xy':vp[:2],'start_world_yaw':YAW0,'prefix':prefix,'calibration_status':'UNVERIFIED','world':'open positive scene'}
def decode_img(k,m):
    fmt=m.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[m.pixel_format_type].name
    dt,n,allowed={'rgb':('u1',3,('RGB_INT8','BGR_INT8')),'depth':('<f4',1,('R_FLOAT32',)),'thermal':('<u2',1,('L_INT16','L16'))}[k]
    dt=np.dtype(dt);width=320*n*dt.itemsize
    if fmt not in allowed or (m.width,m.height)!=(320,240) or m.step<width or len(m.data)!=240*m.step:raise ValueError('image format '+k+' '+fmt)
    a=np.frombuffer(m.data,np.uint8).reshape(240,m.step)[:,:width].copy().view(dt).reshape(240,320,n)
    return (a[:,:,::-1].copy() if fmt=='BGR_INT8' else a) if n==3 else a[:,:,0]
def scan_data(m):
    r=np.array(m.ranges,dtype=np.float32);meta=[m.angle_min,m.angle_step,m.range_min,m.range_max]
    if len(r)!=360 or not np.isfinite(meta).all() or not .015<m.angle_step<.02 or m.range_min<=0 or m.range_max<5:raise ValueError('scan metadata')
    raw=None
    if m.HasField('world_pose'):
        p=m.world_pose.position;q=m.world_pose.orientation
        w=[p.x,p.y,yaw(q),p.z]
        if np.isfinite(w).all():raw=w
    return {'ranges':r,'angle_min':meta[0],'angle_increment':meta[1],'range_min':meta[2],'range_max':meta[3],'lidar_reported_pose':raw}
def truth_data(m):
    candidates=[p for p in m.pose if p.name in ('rescue_ugv','world/rescue_expert_pilot/model/rescue_ugv')]
    if len(candidates)!=1:raise ValueError('expected unique robot model pose; names='+str([p.name for p in m.pose]))
    p=candidates[0].position;q=candidates[0].orientation
    w=[p.x,p.y,yaw(q),p.z]
    if not np.isfinite(w).all() or not .05<w[3]<.5 or abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)>.02:raise ValueError('invalid model pose '+str(w))
    return w
def with_truth(scan,truth):
    return dict(scan,world_pose=truth)
def odom_data(m):
    p=m.pose.position;q=m.pose.orientation;t=m.twist
    r=[p.x,p.y,yaw(q),t.linear.x,t.angular.z]
    if not np.isfinite(r).all():raise ValueError('odom invalid')
    return r
def scan_clear(scan,turn=False):
    r=scan['ranges'];angles=scan['angle_min']+np.arange(len(r))*scan['angle_increment'];sel=np.ones(len(r),bool) if turn else np.abs(np.arctan2(np.sin(angles),np.cos(angles)))<math.radians(40);a=r[sel];lo=scan['range_min'];hi=scan['range_max']
    if len(a)<30 or not (np.isposinf(a)|((a>=lo)&(a<=hi)&np.isfinite(a))).all():return False
    return bool(np.all(a> (0.9 if turn else 0.85)))
def guard(scan,target,turn=False):
    p=scan['world_pose'];return dist(p,(0,0))<=1.65 and dist(p,target)>=1.5 and scan_clear(scan,turn)
def pick(buf,after,wall):
    eligible={k:[v for v in buf[k] if v[0]>after and 0<=wall-v[1]<2.5] for k in KEYS}
    for r in reversed(eligible['rgb']):
        g={'rgb':r}
        for k in KEYS[1:]:
            if not eligible[k]:break
            g[k]=min(eligible[k],key=lambda v:abs(v[0]-r[0]))
        if len(g)!=len(KEYS):continue
        ts=[v[0] for v in g.values()]
        if g['depth'][0]==r[0]==g['thermal'][0] and max(ts)-min(ts)<=120_000_000 and abs(g['odom'][2][3])<=.02 and abs(g['odom'][2][4])<=.03:return g
    return None

def main(a):
    out=P(a.out);meta=json.loads((out/'teacher_config.json').read_text());prefix=meta['prefix'];target=meta['target_world_xy']
    if not os.environ.get('GZ_PARTITION','').startswith('rescue_expert_isolated_') or not prefix.startswith('/rescue_expert_isolated_') or not os.environ.get('RESCUE_TEACHER_SIM')=='1':raise RuntimeError('isolated launcher required')
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image as GImage
    from gz.msgs10.laserscan_pb2 import LaserScan
    from gz.msgs10.odometry_pb2 import Odometry
    from gz.msgs10.twist_pb2 import Twist
    from gz.msgs10.pose_v_pb2 import Pose_V
    node=Node();lock=threading.Lock();buf={k:collections.deque(maxlen=64) for k in KEYS};counts=collections.Counter();errors={};callbacks=[];pub=None;origin=None;last_end=0
    e={'schema':'RESCUE_EPISODE_V1','episode_id':out.name,'layout_id':'positive_open_teacher_pilot','split':'train','instruction':INSTRUCTION,'outcome':'aborted','steps':[],'source':'privileged native simulation teacher; not deployment policy','review_required':True,'depth_alignment_status':'unverified','training_eligible':False,'no_teleport_after_start':True,'teacher_only':meta}
    def save():
        write(out/'episode_draft.json',e)
        with lock:write(out/'RECORDER_STATUS.json',{'counts':dict(counts),'errors':dict(errors),'steps':len(e['steps']),'training_eligible':False})
    def cb(k,m):
        try:
            t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nsec)
            if t<=0 and k=='truth':
                p=next((p for p in m.pose if p.name=='rescue_ugv'),None)
                if p is not None:t=int(p.header.stamp.sec)*10**9+int(p.header.stamp.nsec)
            if t<=0:return
            d=decode_img(k,m) if k in ('rgb','depth','thermal') else (scan_data(m) if k=='lidar' else (odom_data(m) if k=='odom' else truth_data(m)))
            with lock:
                if not buf[k] or t>buf[k][-1][0]:buf[k].append((t,time.monotonic(),d));counts[k]+=1
        except Exception as ex:
            with lock:errors[k]=repr(ex)
    def health():
        with lock:
            if errors:raise RuntimeError(str(errors))
            d={k:buf[k][-1] for k in ('lidar','odom','truth') if buf[k]}
        if len(d)!=3 or any(time.monotonic()-v[1]>1.5 for v in d.values()):raise RuntimeError('stale control sensors')
        if max(v[0] for v in d.values())-min(v[0] for v in d.values())>300_000_000:raise RuntimeError('control stamp mismatch')
        t,wall,scan=d['lidar'];d['lidar']=(t,wall,with_truth(scan,d['truth'][2]))
        return d
    def send(v=0,w=0):
        if pub is None:return
        if not (0<=v<=.12 and abs(w)<=.25):raise ValueError('speed cap')
        m=Twist();m.linear.x=float(v);m.angular.z=float(w)
        if not pub.publish(m):raise RuntimeError('publish failed')
    def settle(after):
        start=None;anchor=None;deadline=time.monotonic()+35;seen=-1
        while time.monotonic()<deadline:
            send();d=health();t,_,p=d['odom'];s=d['lidar'][2]
            if t>max(after,seen):
                seen=t
                if abs(p[3])>.02 or abs(p[4])>.03:start=None
                elif start is None or dist(p,anchor)>.015 or abs(wrap(p[2]-anchor[2]))>.025:start=t;anchor=p
                elif t-start>=500_000_000 and d['lidar'][0]>=start and abs(d['lidar'][0]-t)<=120_000_000:return max(t,d['lidar'][0]),p,s['world_pose']
            time.sleep(.08)
        raise TimeoutError('stationary interval')
    def capture(after):
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            send()
            with lock:
                if errors:raise RuntimeError(str(errors))
                g=pick(buf,after,time.monotonic())
            if g:
                t,wall,scan=g['lidar'];g['lidar']=(t,wall,with_truth(scan,g['truth'][2]))
                return g
            time.sleep(.05)
        raise TimeoutError('synchronized five sensors')
    def evidence(g):
        k=g['thermal'][2].astype(np.float32)*.01;d=g['depth'][2];hot=(k>=303)&(k<=320);valid=hot&np.isfinite(d)&(d>.2)&(d<8)
        return {'hot_pixels':int(hot.sum()),'hot_valid_depth_pixels_unregistered':int(valid.sum()),'depth_m_unregistered':float(np.median(d[valid])) if valid.any() else None}
    def act(action,g,fn):
        nonlocal last_end,origin
        i=len(e['steps']);name=f'{i:06d}';p=g['odom'][2];s=g['lidar'][2];origin=p if origin is None else origin
        for k in ('rgb','depth','thermal','lidar'):(out/k).mkdir(exist_ok=True)
        Image.fromarray(g['rgb'][2]).save(out/'rgb'/f'{name}.png')
        for k in ('depth','thermal'):np.save(out/k/f'{name}.npy',g[k][2],allow_pickle=False)
        np.savez_compressed(out/'lidar'/f'{name}.npz',**{k:v for k,v in s.items() if k not in ('world_pose','lidar_reported_pose')})
        ts={k:v[0] for k,v in g.items() if k!='truth'};deadline=time.monotonic()+3
        while True:
            d=health();start=d['odom'][0]
            if start>=max(ts.values()):break
            if time.monotonic()>deadline:raise RuntimeError('pre action clock lag')
            send();time.sleep(.03)
        if start-min(ts.values())>600_000_000:raise RuntimeError('pre action stamp stale')
        row={'step':i,'rgb':f'rgb/{name}.png','depth':f'depth/{name}.npy','thermal':f'thermal/{name}.npy','lidar':f'lidar/{name}.npz','depth_unit':'m','depth_aligned_to_rgb':False,'thermal_unit':'centikelvin','aerial':None,'odom':relative(p,origin),'odom_frame':'episode_relative','stamps_ns':ts,'expert_action':action,'expert_approved':False,'action_start_ns':start,'action_end_ns':None,'action_result':'cancelled','teacher_only_pre_world_pose':s['world_pose'],'teacher_only_pose_stamp_ns':g['truth'][0],'candidate_evidence':evidence(g)}
        e['steps'].append(row);save();print('EXPERT_START',i,action,flush=True)
        try:
            row['action_result_evidence']=fn(s['world_pose']);end,post,world=settle(start);row.update(action_end_ns=end,post_action_odom=relative(post,origin),teacher_only_post_world_pose=world);last_end=end
            if action=='APPROACH_VICTIM' and (dist(world,s['world_pose'])<.28 or dist(world,target)>=dist(s['world_pose'],target)-.24):raise RuntimeError('post-stop physical progress insufficient')
            if action.startswith('TURN_') and abs(wrap(world[2]-s['world_pose'][2]))<.3:raise RuntimeError('post-stop turn insufficient')
            if dist(world,(0,0))>1.65 or dist(world,target)<1.5:raise RuntimeError('post-stop safety envelope')
            row['action_result']='success'
        except BaseException as ex:
            row['action_result']='failure';row['error']=repr(ex);raise
        finally:save();print('EXPERT_RESULT',i,action,row['action_result'],flush=True)
    def motion(turn,desired):
        def f(initial):
            deadline=time.monotonic()+65;start=health()['odom'][0];seen=start
            while time.monotonic()<deadline:
                d=health();t=d['odom'][0];s=d['lidar'][2];p=s['world_pose']
                if not guard(s,target,turn):raise RuntimeError('training safety envelope')
                if t-start>15_000_000_000:raise TimeoutError('action sim time limit')
                if turn:
                    err=wrap(desired-p[2]);done=abs(err)<.055;v,w=0,float(np.clip(err*1.1,-.25,.25))
                else:
                    progress=dist(initial,p);done=progress>=desired;err=wrap(math.atan2(target[1]-p[1],target[0]-p[0])-p[2]);v,w=.12,float(np.clip(err*.8,-.12,.12))
                    if abs(err)>.3:raise RuntimeError('heading deviation')
                if done:send();return {'teacher_measured_delta_m':dist(initial,p),'teacher_measured_delta_yaw':wrap(p[2]-initial[2])}
                if t<seen:raise RuntimeError('clock reset')
                seen=t;send(v,w);time.sleep(.07)
            raise TimeoutError('action wall limit')
        return f
    def idle(label):
        return lambda p:{'event':label,'teacher_world_pose':p}
    try:
        for k in KEYS:
            typ=GImage if k in ('rgb','depth','thermal') else (LaserScan if k=='lidar' else (Odometry if k=='odom' else Pose_V));f=lambda m,k=k:cb(k,m);callbacks.append(f)
            if not node.subscribe(typ,TRUTH_TOPIC if k=='truth' else prefix+'/'+SUFFIX[k],f):raise RuntimeError('subscribe '+k)
        pub=node.advertise(prefix+'/cmd_vel',Twist)
        if not pub:raise RuntimeError('advertise')
        save();g=capture(0);p=g['lidar'][2]['world_pose']
        diag={'expected_model_xy':[0,0],'expected_yaw_rad':YAW0,'model_world_pose':p,'lidar_reported_pose':g['lidar'][2]['lidar_reported_pose'],'odom':g['odom'][2],'stamps_ns':{k:v[0] for k,v in g.items()}}
        write(out/'INITIAL_POSE_DIAGNOSTIC.json',diag);print('INITIAL_POSE_DIAGNOSTIC',json.dumps(diag),flush=True)
        if dist(p,(0,0))>.15 or abs(wrap(p[2]-YAW0))>.15:raise RuntimeError('initial privileged pose mismatch')
        print('FIVE_STREAMS_READY',p,flush=True)
        desired=math.atan2(target[1]-p[1],target[0]-p[0]);act('TURN_LEFT' if wrap(desired-p[2])>0 else 'TURN_RIGHT',g,motion(True,desired))
        g=capture(last_end);ev=evidence(g)
        if ev['hot_pixels']<100 or ev['hot_valid_depth_pixels_unregistered']<50:raise RuntimeError('no candidate thermal/depth evidence')
        act('VERIFY_VICTIM',g,idle('teacher verifies sole known heat source; not calibrated localization'))
        for _ in range(3):
            g=capture(last_end);act('APPROACH_VICTIM',g,motion(False,.32))
        g=capture(last_end);p=g['lidar'][2]['world_pose'];ev=evidence(g)
        if not 1.5<=dist(p,target)<=2.2 or ev['hot_pixels']<100:raise RuntimeError('teacher approach endpoint not reached')
        def report(p):
            q={'type':'TRAINING_ORACLE_REPORT','victim_world_xy':target,'robot_world_pose':p,'distance_to_model_origin_m':dist(p,target),'not_learned_localization':True};write(out/'TEACHER_ORACLE_REPORT.json',q);return q
        act('REPORT_VICTIM',g,report);g=capture(last_end);act('STOP',g,idle('zero command and stationary verification'))
        e['outcome']='success';e['success_scope']='teacher-only open scene; oracle reporting; not learned autonomy';print('TEACHER_PILOT_COMPLETE',flush=True)
    except BaseException as ex:e['error']=repr(ex);print('TEACHER_ABORT',repr(ex),flush=True);raise
    finally:
        try:
            for _ in range(10):send();time.sleep(.05)
        finally:save()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--source');ap.add_argument('--prefix');a=ap.parse_args()
    if a.source:
        o=P(a.out);write(o/'teacher_config.json',clone(a.source,o/'world.sdf',a.prefix))
    else:main(a)
