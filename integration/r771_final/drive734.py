"""R70, isolated Gazebo-only single observation. No hardware mode."""
import argparse, json, math, os, secrets, signal, subprocess, sys, time, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw
import controller as ctl
from geometry import inspect_path, read
from registration import rotate
from r70_replan import search
B=Path(__file__).resolve().parent
STOP=B/'R70_STOP'

def require(x,reason):
    if not x:raise RuntimeError(reason)
def load(f):return json.loads(f.read_text())
def save(f,obj):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    tmp.replace(f)
def prepare(d,selected=None,current=None):
    r=load(d/'r70.json')
    saved=load(d/'replan.json')
    require(saved['status']=='OFFLINE_GRID_PASS' and r['status']=='PREVIEW_ONLY' and r['fit']['preview_ok'] is True,'INVALID_PREVIEW')
    require(saved['motion_authorized'] is False and r['motion_authorized'] is False,'SIM_ONLY')
    seed=list(map(float,(B/'origin.txt').read_text().split()))
    require(seed[:2]==r['seed_xy'],'SEED_CHANGED')
    events=[json.loads(l) for l in (d/'decisions.jsonl').read_text().splitlines()]
    require(events[-1]['end_reason']=='SURVEY_END','INCOMPLETE')
    first={};obs={}
    for e in events:
        ack=e['manager_ack']
        if ack['accepted'] and ack['decision']=='VERIFY' and e['source']=='R70_ONNX':
            first.setdefault(e['view'],e['selected_track'])
        for t in e['detections']:
            if t['view']=='ground':continue
            require(t['track']!='?','AMBIGUOUS')
            if 'surface' in t:obs.setdefault(t['track'],[]).append(t['surface'])
    ids=[first.get(v) for v in ('aerial','r50b')]
    require(r['selected']==saved['selected']==ids,'VLA_SELECTION_MISMATCH')
    pick=next(c for c in r['candidates'] if c['ids']==ids)
    require(pick['status']=='PAIRED' and pick['difference_m']<=.4 and pick['map_xy']==saved['target'],'TARGET_CHECK')
    centers=[c['map_xy'] for c in r['candidates'] if 'map_xy' in c]
    for k in {k for c in r['candidates'] for k in c['ids']}:require(len(obs.get(k,[]))>=2,'DEPTH_MISSING')
    for pts in obs.values():
        centers.append((rotate(np.array([np.median(pts,axis=0)[:2]]),r['fit']['yaw'])+r['fit']['offset'])[0].tolist())
    require(np.isfinite(centers).all(),'NONFINITE')
    maps=[read(n+'.pgm') for n in ('enkaz','reference','test')]
    a,b,c=[np.frombuffer(m,np.uint8).reshape(640,640)[::-1]!=254 for m in maps]
    if selected is not None:
        pick=selected;ids=pick['ids'];seed=current
    plan,grid=search(a,b|c,seed[:2],pick['map_xy'],centers)
    require(plan and (selected is not None or plan['points']==saved['plan']['points']),'NO_PATH_OR_REPLAN_CHANGED')
    points=plan['points'];goal=points[-1]+[plan['yaw_rad']]
    for m in maps+[grid]:
        require(inspect_path(points,seed,goal,m)['passed'],'MAP_RECHECK')
    # Shorten only across cells already cleared by the buffered planner.
    corners=[points[0]];i=0
    while i<len(points)-1:
        j=next(j for j in list(range(min(len(points)-1,i+100),i,-5))+[i+1] if inspect_path([points[i],points[j]],points[i],points[j],grid)['passed'])
        corners.append(points[j]);i=j
    require(inspect_path(corners,seed,goal,grid)['passed'],'CORNER_CHECK')
    segments=[]
    for u,v in zip(corners,corners[1:]):
        segments.append(np.linspace(u,v,1+math.ceil(math.dist(u,v)/.025)).tolist())
    # Tracking envelope is separate from the stricter planning grid.
    from scipy.ndimage import distance_transform_edt
    free=(distance_transform_edt(~a)>6)&(distance_transform_edt(~(b|c))>3)
    yy,xx=np.indices(a.shape)*.05-15.975
    for x,y in centers:free&=(xx-x)**2+(yy-y)**2>1.30**2
    guard=np.where(free[::-1],254,0).astype('uint8').tobytes()
    ctl.allowed=lambda:guard
    data=dict(selected=ids,target=pick['map_xy'],seed=seed,goal=goal,corners=corners,
              physical_motion_authorized=False,source=str(d),simulation_only=True)
    print('PLAN_OK',ids,'CORNERS',len(corners),'GOAL',goal,flush=True)
    return data,segments,guard

def dry(data,segs,guard):
    p=data['seed'][:];cursor=[0];trace=[p[:2]]
    for i in range(12000):
        v,w,dist=ctl.steer(p,segs,data['goal'],cursor)
        if not v and not w:
            require(dist<.08 and abs(math.remainder(data['goal'][2]-p[2],math.tau))<.08,'DRY_ENDPOINT')
            require(inspect_path(trace,data['seed'],data['goal'],guard)['passed'],'DRY_MAP')
            print('KINEMATIC_PASS',round(i*.05,1),'s',round(dist,3),'m',flush=True)
            return
        p=[p[0]+.05*v*math.cos(p[2]),p[1]+.05*v*math.sin(p[2]),p[2]+.05*w]
        trace.append(p[:2])
    raise RuntimeError('DRY_TIMEOUT')

def panel(data):
    def px(p):return (int((p[0]+16)*20),639-int((p[1]+16)*20))
    pic=Image.open(B/'enkaz.pgm').convert('RGB')
    class Handler(BaseHTTPRequestHandler):
        state={'phase':'AMCL','pose':None}
        def log_message(self,*a):pass
        def do_GET(self):
            state=Handler.state
            if self.path.startswith('/map'):
                img=pic.copy()
                draw=ImageDraw.Draw(img)
                draw.line([px(p) for p in data['corners']],fill='#0071d6',width=4)
                for pt,col in [(data['target'],'orange'),(data['goal'],'#0061bc')]:
                    x,y=px(pt);draw.ellipse((x-6,y-6,x+6,y+6),fill=col)
                if state['pose']:
                    x,y=px(state['pose'])
                    ImageDraw.Draw(img).ellipse((x-8,y-8,x+8,y+8),fill='#00965e',outline='white')
                f=BytesIO();img.save(f,'PNG');body=f.getvalue();mime='image/png'
            elif self.path.startswith('/state'):
                body=json.dumps(state).encode();mime='application/json'
            else:
                body="""<!doctype html><meta charset=utf-8><style>body{background:#102235;color:white;text-align:center;font:18px system-ui}img{width:min(72vh,95vw)}</style><h2>R70 · Gazebo</h2><p>Yeşil araç · Mavi rota ve gözlem noktası · Turuncu aday</p><p id=s></p><img id=m><script>setInterval(async()=>{try{let q=await(await fetch('/state')).json();s.textContent=q.phase+' '+(q.remaining_m??'')+' m';m.src='/map?'+Date.now()}catch{s.textContent='Oturum kapandı'}},700)</script>""".encode();mime='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',8769),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print('http://127.0.0.1:8769/',flush=True)
    return Handler

def perception(sources):
    root=B/'arzu_v10'
    sys.path.insert(0,str(root))
    from perception_runtime import PerceptionRuntime
    return PerceptionRuntime(str(root/'config.json'),sources=sources)

def post_only(images,stop,now):
    return sorted(t for t,r in images.items() if stop<t<=now and set(r)=={'rgb','thermal','depth'})

def inspect_stop(folder,state,detector,archived=False):
    import hashlib
    import r70_live as live
    require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','NO_STOP')
    end=state['final_odometry']
    require(end['consecutive']>=5 and end['speed']<.02 and end['turn']<.03,'NOT_STATIONARY')
    frames=[];seen=set();hits=set()
    stop=state['stop_ns']
    stationary=state.get('stationary_ns')
    rows=sorted(state['frames'],key=lambda r:r['stamp_ns'])
    post=[r for r in rows if r['after_stop'] and stop<r['stamp_ns']<=end['t']]
    early=[r for r in rows if stationary is not None and stationary<r['stamp_ns']<=stop and not r['after_stop']]
    mode='POST_STOP'
    selected=post
    if archived and not post:
        mode='STATIONARY_BEFORE_MARK'
        selected=early
    print('SAVED',len(rows),'STATIONARY_BEFORE_MARK',len(early),'POST_STOP',len(post),'MODE',mode)
    previous=-1
    for row in selected:
        t=row['stamp_ns']
        require(t>previous,'STAMP_ORDER')
        previous=t
        require(row['file']==f'frame_{t}.npz','FRAME_NAME')
        with np.load(folder/row['file'],allow_pickle=False) as f:
            raw={k:f[k] for k in live.K}
        for k,x in raw.items():
            require(hashlib.sha256(x.tobytes()).hexdigest()==row['sha256'][k],'FRAME_HASH')
        key=tuple(row['sha256'][k] for k in live.K)
        seen.add(key)
        result=detector.infer('ground',t,**raw,sensor_stamps_ns=dict.fromkeys(raw,t))
        boxes=live.candidates(result,'ground',t)
        live.measure(boxes,raw,None)
        pic=Image.fromarray(raw['rgb']);draw=ImageDraw.Draw(pic)
        for c in boxes:
            x,y,u,v=np.clip(np.array(c['box']).astype(int),[0,0,0,0],[320,240,320,240])
            z=raw['depth'][y:v,x:u]
            hot=(raw['thermal'][y:v,x:u]>30000)&np.isfinite(z)&(z>0)
            c['hot_depth_pixels']=int(hot.sum())
            c['depth_m']=float(np.median(z[hot])) if hot.any() else None
            if hot.sum()>=8:hits.add(key)
            draw.rectangle(c['box'],outline='#39f598' if hot.sum()>=8 else 'orange',width=2)
        frames.append(dict(stamp=t,boxes=boxes))
        pic.save(folder/'ground_review_last.png')
    status='GROUND_EVIDENCE' if len(hits)>=2 else 'REVIEW'
    if mode!='POST_STOP':status='STATIONARY_EVIDENCE' if len(hits)>=2 else 'STATIONARY_REVIEW'
    if not selected:status='NO_ELIGIBLE_FRAMES'
    report=dict(status=status,mode=mode,after_stop=len(post),stationary_before_mark=len(early),
                total_saved=len(rows),processed=len(frames),stationary_ns=stationary,stop_ns=stop,
                distinct_frames=len(seen),joint_hits=len(hits),victim_confirmed=False,frames=frames)
    save(folder/'ground_review_v2.json',report)
    print('GROUND',report['status'],'PROCESSED',len(frames),'DISTINCT',len(seen),'JOINT',len(hits),folder,flush=True)
    return report['status']

def capture(n):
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
                name='/aerial/'+k if x=='aerial' else '/rescue_ugv/'+('camera' if k=='rgb' else k)
                subs.append(n.create_subscription(Msg,name,lambda msg,x=x,k=k:receive(msg,x,k),qos_profile_sensor_data))
        until=time.monotonic()+65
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
        print('CAMERA_SYNC_DIAGNOSTICS',flush=True)
        print('CLOCK',n.get_clock().now().nanoseconds,'FLOOR',floor,flush=True)
        for view,buffer in buffers.items():
            print(view,'timestamps',len(buffer),flush=True)
            for stamp,channels in sorted(buffer.items()):
                print(stamp,sorted(channels),flush=True)
        raise RuntimeError('LIVE_SYNC_TIMEOUT')
    finally:
        for sub in subs:n.destroy_subscription(sub)

def choose(n,remaining,detector,model,dest,fit):
    import r70_live as live,vla_runtime as v
    gn,an,g,a=capture(n)
    result=detector.infer('aerial',an,**a,sensor_stamps_ns=dict.fromkeys(a,an))
    rows=live.candidates(result,'aerial',an)
    live.measure(rows,g,a)
    live.project68(rows,a,'aerial')
    matched={}
    for row in rows:
        if 'warm_xyz' not in row:continue
        xy=(rotate(np.array([row['warm_xyz'][:2]]),fit['yaw'])+fit['offset'])[0]
        ids=[k for k,c in remaining.items() if math.dist(xy,c['map_xy'])<=.4]
        if not ids:continue
        require(len(ids)==1 and ids[0] not in matched,'AMBIGUOUS_LIVE_MATCH')
        matched[ids[0]]=dict(row,track=ids[0])
    require(set(matched)==set(remaining),'LIVE_CANDIDATES_CHANGED_RUN_NEW_SURVEY')
    command='Enkazı keşfet ve kazazede adaylarını incele.'
    inp,slots=live.pack(v,g,a,gn,an,command,list(matched.values()))
    y,ms=model.infer(inp)
    pred=v.decision(y,slots,command,'R70_LIVE',ms)
    save(dest/'decision.json',dict(ground_ns=gn,aerial_ns=an,model=pred))
    print('LIVE_ONNX',pred['raw_action'],pred['raw_target_slot'],flush=True)
    if pred['raw_action']=='STOP':raise RuntimeError('MODEL_STOP')
    require(pred['raw_action']=='VERIFY' and pred['selected_target'],'NO_VERIFY_SELECTION')
    if len(slots)>1:
        test=live.probe(v,model,inp,slots,command)
        save(dest/'order.json',test)
        require(test['stable'] and test['trials'][0]['track']==pred['selected_target']['track'],'UNSTABLE_TARGET')
    return pred['selected_target']['track']

def refresh(n,buf,pub,client,state,yaw):
    import rclpy
    import math
    from rclpy.time import Time
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    from tf2_ros import TransformException

    floor=n.get_clock().now().nanoseconds
    until=time.monotonic()+35
    last=0
    good=0
    previous_stamp=0

    while time.monotonic()<until:
        require(not STOP.exists(),'OPERATOR_STOP')
        pub.publish(Twist())

        for _ in range(8):
            rclpy.spin_once(n,timeout_sec=.005)

        if time.monotonic()-last>.6 and client.service_is_ready():
            client.call_async(Empty.Request())
            last=time.monotonic()

        now=n.get_clock().now().nanoseconds

        if min(state['amcl_ns'],state['odom_ns'],state['scan_ns'])<=floor:
            good=0
            continue

        if not ctl.stopped(state) or ctl.uncertainty(state['amcl'],state['variance']):
            good=0
            continue

        try:
            tr=buf.lookup_transform('map','rescue_ugv/chassis',Time())
        except TransformException:
            good=0
            continue

        stamp=tr.header.stamp.sec*10**9+tr.header.stamp.nanosec
        lag=now-stamp

        fresh=(
            stamp>floor
            and -.4e9<=lag<=.65e9
            and -.3e9<=now-state['scan_ns']<=.75e9
            and -.3e9<=now-state['odom_ns']<=.4e9
            and -.4e9<=now-state['amcl_ns']<=.8e9
        )

        if not fresh:
            good=0
            continue

        if stamp<=previous_stamp:
            continue

        previous_stamp=stamp
        good+=1

        h=tr.transform
        pose=[h.translation.x,h.translation.y,yaw(h.rotation)]

        print('R733_FRESH_TF',good,'LAG_MS',round(lag/1e6,2),flush=True)

        if good>=3:
            return pose

    raise RuntimeError('FRESH_LOCALIZATION_TIMEOUT')


def localize(data,segs,guard,out):
    import observe,vla_runtime,burst
    # In this isolated child only, count pose-valid frames strictly after stop_ns.
    burst.select=post_only
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Empty
    display=panel(data)
    d=Path(data['source']);survey=load(d/'r70.json')
    remaining={c['ids'][0]:c for c in survey['candidates'] if c['status']=='PAIRED' and 'map_xy' in c}
    require(len(remaining)>0,'NO_PAIRS')
    detector=perception(('ground','aerial'));model=vla_runtime.Runtime()
    original=ctl.steer
    visits=[]
    def drive(n,buf,state,folder,yaw):
        require(math.dist(state['checks'][-1]['map_base'][:2],data['seed'][:2])<.15,'SEED_DRIFT')
        pub=n.create_publisher(Twist,'/'+os.environ['R54_SIM_KEY'],1)
        client=n.create_client(Empty,'/request_nomotion_update')
        while remaining:
            subdir=out/f'visit_{len(visits)+1:02d}';subdir.mkdir()
            display.state=dict(phase='VLA',pose=state['checks'][-1]['map_base'])
            key=choose(n,remaining,detector,model,subdir,survey['fit'])
            pick=remaining[key]
            seed=refresh(n,buf,pub,client,state,yaw)
            ctl.steer=original
            leg,segments,allowed=prepare(d,pick,seed)
            dry(leg,segments,allowed)
            save(subdir/'drive.json',leg)
            pose=refresh(n,buf,pub,client,state,yaw)
            require(math.dist(pose[:2],seed[:2])<.12,'LOCALIZATION_DRIFT')
            data.update(leg)
            def guided(p,segments,goal,cursor):
                require(not STOP.exists(),'OPERATOR_STOP')
                v,w,dist=original(p,segments,goal,cursor)
                display.state=dict(phase='GAZEBO '+key,pose=p,remaining_m=round(dist,2))
                return v,w,dist
            ctl.steer=guided
            for field in ('frames','stationary_ns','stop_ns','remaining_m','estimated_pose','final_odometry','reason','stop_error'):
                state.pop(field,None)
            state.update(target=key,status='HOLD',stop_confirmed=False)
            print('VISIT',key,'REMAINING',len(remaining),flush=True)
            subs=[]
            try:
                ctl.leg(n,buf,state,subdir,yaw,key,segments,leg['goal'],pub,client,subs)
                require(state['stop_confirmed'] and state['status']=='SIM_POSE_REACHED_BURST','STOP_OR_CAPTURE_FAILED')
            finally:
                pub.publish(Twist())
                for sub in subs:n.destroy_subscription(sub)
                (subdir/'localization.json').write_text(json.dumps(state))
            require(sum(r['after_stop'] and r['stamp_ns']>state['stop_ns'] for r in state['frames'])>=3,'POST_STOP_FRAMES_MISSING')
            evidence=inspect_stop(subdir,state,detector)
            visits.append(dict(ids=pick['ids'],evidence=evidence,victim_confirmed=False,frames=len(state['frames']),
                               remaining_m=state['remaining_m'],stop_confirmed=True))
            del remaining[key]
            save(out/'result.json',dict(status='SURVEY_VISITED' if not remaining else 'PARTIAL',visits=visits,
                    stop_confirmed=True,frames=sum(v['frames'] for v in visits),pending=list(remaining),
                    review=[c['ids'] for c in survey['candidates'] if c['status']!='PAIRED'],
                    physical_motion_authorized=False))
    ctl.drive=drive
    observe.main(out)

def launch(d,check_only):
    import run,observe,burst,rclpy,cv_bridge,tf2_ros,yaml
    from ament_index_python.packages import get_package_prefix
    for pkg in ('ros_gz_bridge','nav2_map_server','nav2_amcl','nav2_lifecycle_manager'):get_package_prefix(pkg)
    data,segs,guard=prepare(d)
    dry(data,segs,guard)
    require(not STOP.exists(),'R70_STOP exists')
    out=B/'r70_drives'/secrets.token_hex(6)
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
    save(out/'drive.json',data)
    if check_only:
        print('R70_DRIVE_CHECK_OK')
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
            for item in ('server','bridge','air','map','amcl','lifecycle'):
                if item in jobs:require(jobs[item].poll() is None,item+' exited')
            time.sleep(.1)
        require(jobs[name].returncode==0,name+' failed '+(out/(name+'.log')).read_text(errors='replace')[-600:])
    def kill(name,sig):
        try:os.killpg(jobs[name].pid,sig)
        except ProcessLookupError:pass
    try:
        start('server','gz','sim','-s','-r',world)
        start('bridge','ros2','run','ros_gz_bridge','parameter_bridge','--ros-args','-p','config_file:='+str(out/'bridge.yaml'))
        start('air','ros2','run','ros_gz_bridge','parameter_bridge',*['/aerial/'+k+'@sensor_msgs/msg/Image[gz.msgs.Image' for k in ('rgb','thermal','depth')],'--ros-args','-r','__node:=r70_air')
        start('sensors',sys.executable,'ready.py','sensors')
        wait('sensors',70)
        start('gui','gz','sim','-g')
        start('map','ros2','run','nav2_map_server','map_server','--ros-args','-p','use_sim_time:=true','-p','yaml_filename:='+str(B/'enkaz.yaml'))
        start('amcl','ros2','run','nav2_amcl','amcl','--ros-args','--params-file',B/'amcl.yaml','-r','scan:=/rescue_ugv/scan')
        start('lifecycle','ros2','run','nav2_lifecycle_manager','lifecycle_manager','--ros-args','-r','__node:=r70_manager','-p','autostart:=true','-p','use_sim_time:=true','-p',"node_names:=['map_server','amcl']")
        start('map_ready',sys.executable,'ready.py','map')
        wait('map_ready',70)
        start('drive',sys.executable,'-u','-c',
              "from drive70 import *; localize(*prepare(Path(sys.argv[1])),Path(sys.argv[2]))",d,out,visible=True)
        wait('drive',max(750,750*len(load(d/'r70.json')['candidates'])))
        result=load(out/'result.json')
        require(result['stop_confirmed'] and result['frames']>0,'INCOMPLETE_CAPTURE')
        print('R70_SIM_DONE',result,flush=True)
    finally:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
            for k in jobs:kill(k,sig)
            until=time.monotonic()+3
            while time.monotonic()<until and any(p.poll() is None for p in jobs.values()):time.sleep(.05)
            if all(p.poll() is not None for p in jobs.values()):break
        print('LOGS',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('survey',type=Path)
    parser.add_argument('--review',action='store_true')
    parser.add_argument('--gazebo',action='store_true')
    args=parser.parse_args()
    folder=args.survey.resolve()
    os.chdir(B)
    if args.review:
        if not (folder/'localization.json').is_file():
            options=[]
            for p in folder.glob('*/localization.json'):
                meta=load(p)
                if meta.get('status')=='SIM_POSE_REACHED_BURST' and meta.get('stop_confirmed') and meta.get('frames'):
                    options.append(p)
            require(options,'NO_CAPTURE_IN '+str(folder))
            folder=max(options,key=lambda p:p.stat().st_mtime_ns).parent
        print('REVIEW_FOLDER',folder)
        inspect_stop(folder,load(folder/'localization.json'),perception(('ground',)),archived=True)
        print('REPORT',folder/'ground_review_v2.json')
        sys.exit(0)
    try:launch(folder,not args.gazebo)
    except KeyboardInterrupt:sys.exit(130)
