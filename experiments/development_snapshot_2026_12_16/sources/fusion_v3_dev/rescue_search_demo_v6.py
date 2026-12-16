#!/usr/bin/env python3
"""Gazebo only: bounded frontier exploration, live ground V5 observation, checked stop.
No direct motor publishing; not a validated VLA mission or certified arrival.
"""
import argparse, hashlib, inspect, json, math, os, shutil, subprocess, sys, time, uuid
from collections import OrderedDict
from pathlib import Path
from zipfile import ZipFile
import io

HOME=Path.home(); ROOT=HOME/'fusion_v3_dev'
WORK=HOME/'rescue_supervisor_integration_202439'
RUNTIME=HOME/'arzu_runtime_v5_review/ARZU_PERCEPTION_RUNTIME_V5'
PY=HOME/'rescue_ugv/.venv_flir/bin/python'
STATE=HOME/'.rescue_nav_tasks'
MODS=('rgb','depth','thermal')

def require(ok, reason):
    if not ok: raise RuntimeError(reason)
def dump(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False))
def stamp(s): return int(s.sec)*10**9+int(s.nanosec)
def xyz(v): return [v.x,v.y,v.z]
def quat(v): return [v.x,v.y,v.z,v.w]

def project_candidates(report, rgb, depth, thermal, K, M, B):
    import numpy as np
    out=[]
    h,w=depth.shape
    for c in report['candidates']:
        if c['status']!='RGB_THERMAL_CANDIDATE' or not all(c.get(k) is True for k in ('rgb_support','thermal_support','depth_valid','localization_ready')): continue
        x0,y0,x1,y1=c['bbox_xyxy']; x0,y0=max(0,math.floor(x0)),max(0,math.floor(y0)); x1,y1=min(w,math.ceil(x1)),min(h,math.ceil(y1))
        if x0<2 or y0<2 or x1>w-2 or y1>h-2 or x1<=x0 or y1<=y0: continue
        t=thermal[y0:y1,x0:x1]; d=depth[y0:y1,x0:x1]
        warm=(t>=30000)&(t<=31800)
        mask=warm & np.isfinite(d)&(d>.1)&(d<30)
        if mask.sum()<12 or mask.sum()<.5*warm.sum(): continue
        med=float(np.median(d[mask])); mask &= np.abs(d-med)<=.30
        if mask.sum()<12: continue
        y,x=np.nonzero(mask); z=d[y,x].astype(float)
        points=np.stack(((x+x0-K[0,2])*z/K[0,0],(y+y0-K[1,2])*z/K[1,1],z),axis=1)
        mp=points@M[:3,:3].T+M[:3,3]; bp=points@B[:3,:3].T+B[:3,3]
        p=np.median(mp,axis=0); near=float(np.percentile(np.linalg.norm(bp[:,:2],axis=1),10)); r=float(np.linalg.norm(np.median(bp,axis=0)[:2]))
        if not np.isfinite(p).all(): continue
        out.append(dict(xy=p[:2].tolist(),range_m=r,near_surface_m=near,confidence=float(c['confidence']),bbox=c['bbox_xyxy'],warm_depth_pixels=int(mask.sum())))
    return out

def infer(path,out):
    import numpy as np
    from PIL import Image,ImageDraw
    sys.path.insert(0,str(RUNTIME))
    from perception_runtime import PerceptionRuntime
    rt=PerceptionRuntime(RUNTIME/'config.json',sources=('ground',))
    rows=[]
    for p in sorted(path.glob('frame_*.npz')):
        with np.load(p,allow_pickle=False) as z: a={k:z[k] for k in z.files}
        ns=int(a['stamp_ns']); raw={k:a[k] for k in MODS}
        report=rt.infer('ground',ns,**raw,sensor_stamps_ns={k:ns for k in MODS})
        require(all(report['sensor_status'].get(k)=='ok' for k in MODS),'GROUND_SENSOR_INVALID')
        cand=project_candidates(report,a['rgb'],a['depth'],a['thermal'],a['K'],a['M'],a['B'])
        digest=hashlib.sha256(b''.join(raw[k].tobytes() for k in MODS)).hexdigest()
        rows.append(dict(stamp_ns=ns,content_sha256=digest,pose=a['pose'].tolist(),candidates=cand,raw_candidates=report['candidates']))
        im=Image.fromarray(a['rgb']); draw=ImageDraw.Draw(im)
        for c in cand:
            draw.rectangle(c['bbox'],outline='lime',width=2)
            draw.text((max(0,c['bbox'][0]),max(0,c['bbox'][1]-13)),f"ADAY {c['range_m']:.2f} m",fill='lime')
        im.save(out/(p.stem+'.png'))
    dump(out/'PERCEPTION.json',rows)

def observe(out):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image,CameraInfo
    from tf2_ros import Buffer,TransformListener
    from rescue_live_v4_snapshot_v1 import decode, TOPICS
    node=None; rclpy.init()
    try:
        node=Node('rescue_search_observe_'+uuid.uuid4().hex[:8]); buf=Buffer(); listener=TransformListener(buf,node)
        qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)
        frames={k:OrderedDict() for k in MODS}; infos={}; latest=[0,0.]; errors=[]; subs=[]
        def clock(m): latest[:]=[stamp(m.clock),time.monotonic()]
        def image(k,m):
            ns=stamp(m.header.stamp)
            if ns<=0:return
            frames[k][ns]=(m,time.monotonic())
            while len(frames[k])>12: frames[k].popitem(last=False)
        for k in MODS:
            topic=TOPICS['ground_'+k]
            subs.append(node.create_subscription(Image,topic,lambda m,k=k:image(k,m),qos))
            subs.append(node.create_subscription(CameraInfo,topic+'/camera_info',lambda m,k=k:infos.__setitem__(k,m),qos))
        subs.append(node.create_subscription(Clock,'/clock',clock,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)))
        def mat(a,b,t):
            tf=buf.lookup_transform(a,b,t); T=np.eye(4); T[:3,:3]=Rotation.from_quat(quat(tf.transform.rotation)).as_matrix(); T[:3,3]=xyz(tf.transform.translation);return T
        start=time.monotonic(); saved=[]; last=0
        while time.monotonic()-start<18 and len(saved)<3:
            rclpy.spin_once(node,timeout_sec=.05)
            if len(infos)!=3 or latest[0]<=0 or time.monotonic()-latest[1]>1: continue
            common=set.intersection(*(set(f) for f in frames.values()))
            for ns in sorted(common,reverse=True):
                if ns<=last or ns-last<200_000_000 or not 0<=latest[0]-ns<=750_000_000: continue
                if any(time.monotonic()-frames[k][ns][1]>.75 for k in MODS): continue
                try:
                    ts=Time(nanoseconds=ns); matrices={}; Ks={}; raw={}
                    for k in MODS:
                        m=frames[k][ns][0]; ci=infos[k]
                        require(ci.width==m.width and ci.height==m.height,'CAMERA_INFO_SIZE')
                        require(ci.header.frame_id==m.header.frame_id+'_optical' or ci.header.frame_id==m.header.frame_id,'CAMERA_INFO_FRAME')
                        Ks[k]=np.array(ci.k,dtype=float).reshape(3,3)
                        require(Ks[k][0,0]>0 and Ks[k][1,1]>0,'INVALID_INTRINSICS')
                        matrices[k]=mat('rescue_ugv/chassis',ci.header.frame_id,ts)
                        raw[k]=decode('ground_'+k,m)
                    require(all(np.allclose(Ks[k],Ks['rgb'],atol=.05,rtol=0) and np.allclose(matrices[k],matrices['rgb'],atol=.005,rtol=0) for k in MODS),'SENSORS_NOT_REGISTERED')
                    MB=mat('map','rescue_ugv/chassis',ts); B=matrices['depth']; M=MB@B
                    pose=[*MB[:2,3],float(Rotation.from_matrix(MB[:3,:3]).as_euler('xyz')[2])]
                    np.savez_compressed(out/f'frame_{len(saved):03}.npz',**raw,K=Ks['depth'],M=M,B=B,pose=pose,stamp_ns=ns)
                    saved.append(ns); last=ns; print('LIVE_GROUND_FRAME',ns,flush=True);break
                except Exception as e:
                    if len(errors)<8:errors.append(str(e))
        dump(out/'SENSOR_CAPTURE.json',dict(stamps=saved,errors=errors,registration_validated=False,exact_tf_used=True))
        require(len(saved)>=2,'NO_FRESH_SYNCHRONIZED_GROUND_FRAMES: '+str(errors))
    finally:
        if node:node.destroy_node()
        rclpy.shutdown()
    subprocess.run([str(PY),str(Path(__file__).resolve()),'--infer',str(out)],check=True)
    rows=json.loads((out/'PERCEPTION.json').read_text()); return rows

def match(rows):
    if len(rows)<2:return None
    # Repeated image content is explicitly NOT independent semantic confirmation.
    # Use the latest frame and a second live stamp only as a provisional navigation observation.
    options=[]
    for b in rows[-1]['candidates']:
        for a in rows[-2]['candidates']:
            if math.dist(a['xy'],b['xy'])<=.30 and abs(a['range_m']-b['range_m'])<=.25:
                options.append(dict(b,xy=[(x+y)/2 for x,y in zip(a['xy'],b['xy'])],distinct_content=rows[-1]['content_sha256']!=rows[-2]['content_sha256']))
    return min(options,key=lambda x:x['range_m']) if options else None

def get_map(snapshot):
    import numpy as np
    from scipy.spatial.transform import Rotation
    with ZipFile(snapshot) as z:
        meta=json.loads(z.read('MAP_REPORT.json'))
        with np.load(io.BytesIO(z.read('SLAM_MAP.npz')),allow_pickle=False) as a: v={k:a[k].copy() for k in a.files}
    pose=[*meta['map_chassis_xyz'][:2],float(Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2])]
    return v['grid'],float(v['resolution']),v['origin_xyz'][:2],Rotation.from_quat(v['origin_quaternion']).as_matrix()[:2,:2],pose

def goal_options(snapshot,target,visited):
    import numpy as np
    sys.path.insert(0,str(WORK/'rescue_global_final'))
    from frontier_selector import mission_report
    from rescue_local_policy import MapGuard
    from stop_region_policy import STOP_MARGIN_M,point_report
    from staging_heading_policy import arrival_heading
    grid,res,org,rot,pose=get_map(snapshot)
    guard=MapGuard(grid,res,org,math.atan2(rot[1,0],rot[0,0]))
    if target:
        # Nominal observation band per Supervisor; no claim of certified 1.8--2.0m arrival.
        xy=np.asarray(target['xy']); angle=math.atan2(pose[1]-xy[1],pose[0]-xy[0]); opts=[]
        for shift in (0,.2,-.2,.4,-.4,.65,-.65,1.,-1.,1.4,-1.4):
            p=(xy+2.25*np.array([math.cos(angle+shift),math.sin(angle+shift)])).tolist()
            if not .25<=math.dist(p,pose[:2])<=5.5:continue
            if not point_report(guard,p,[xy.tolist()],STOP_MARGIN_M)['verified']:continue
            if any(math.dist(p,q)<.35 for q in visited):continue
            yaw=math.atan2(xy[1]-p[1],xy[0]-p[0]); opts.append([*p,yaw])
        return opts[:5]
    report=mission_report(grid,res,org,rot,pose,[])
    print('FRONTIER_DIAGNOSTIC',json.dumps(dict(diagnostics=report.get('diagnostics',{}),alternative_count=len(report.get('alternatives',[])))),flush=True)
    opts=[]
    for alt in report.get('alternatives',[]):
        route=[pose[:2]]; distance=0.; candidates=[]
        for q in alt['route_hint']:
            distance+=math.dist(route[-1],q[:2]);route.append(q[:2])
            if distance>2.5:break
            if distance<.55 or any(math.dist(q[:2],v)<.35 for v in visited):continue
            if not point_report(guard,q[:2],[],STOP_MARGIN_M)['verified'] or not guard.check(route):continue
            try:yaw=arrival_heading(route)
            except (ValueError,RuntimeError):continue
            candidates.append((distance,[float(q[0]),float(q[1]),float(yaw)]))
        if candidates:
            candidate=max(candidates,key=lambda x:x[0])[1]
            if all(math.dist(candidate[:2],g[:2])>=.35 for g in opts):opts.append(candidate)
    return opts

def known_area_viewpoints(snapshot, visited, primary=(), limit=6):
    """Propose different camera viewpoints even when LiDAR gains no new unknown cells.
    Every candidate is a known-free, conservative straight-line hint only.
    Supervisor still has to validate its own Nav2 path and terminal disk.
    """
    import numpy as np
    from rescue_local_policy import MapGuard
    from stop_region_policy import STOP_MARGIN_M, point_report
    grid,res,org,rot,pose=get_map(snapshot)
    guard=MapGuard(grid,res,org,math.atan2(rot[1,0],rot[0,0]))
    start=np.asarray(pose[:2],float)
    f=(start-org)@rot/res
    x,y=np.floor(f).astype(int)
    radius=math.ceil(2.5/res)+1
    # Cell centres in a bounded neighbourhood, with spatial thinning.
    stride=max(1,round(.24/res))
    eligible=[]; counts=dict(sampled=0,visited=0,terminal_rejected=0,path_rejected=0,verified=0)
    for iy in range(max(0,y-radius),min(grid.shape[0],y+radius+1),stride):
        for ix in range(max(0,x-radius),min(grid.shape[1],x+radius+1),stride):
            if grid[iy,ix]!=0:continue
            p=((np.array([ix,iy],float)+.5)*res)@rot.T+org
            d=float(np.linalg.norm(p-start))
            if not .55<=d<=2.5:continue
            counts['sampled']+=1
            if any(math.dist(p,q[:2])<.35 for q in visited):
                counts['visited']+=1;continue
            st=point_report(guard,p,[],STOP_MARGIN_M)
            if not st['verified']:
                counts['terminal_rejected']+=1;continue
            if not guard.check([start,p]):
                counts['path_rejected']+=1;continue
            yaw=math.atan2(p[1]-start[1],p[0]-start[0])
            turn=abs(math.remainder(yaw-pose[2],math.tau))
            # Seek a different viewing direction and useful displacement; retain clearance preference.
            score=1.0*min(d,1.8)+.45*turn+.25*min(st['obstacle_region_lower_m'],3.)-.25*max(0,d-1.8)
            eligible.append((score,[float(p[0]),float(p[1]),yaw]))
            counts['verified']+=1
    chosen=[]
    for _,g in sorted(eligible,key=lambda item:-item[0]):
        if any(math.dist(g[:2],q[:2])<.55 for q in list(primary)+chosen):continue
        if any(abs(math.remainder(g[2]-q[2],math.tau))<.35 for q in chosen):continue
        chosen.append(g)
        if len(chosen)>=limit:break
    print('KNOWN_VIEW_DIAGNOSTIC',json.dumps(dict(counts,selected=chosen,start_pose=pose,start_stop=point_report(guard,start,[],STOP_MARGIN_M))),flush=True)
    return chosen


def discovery_failure(report):
    return (report.get('status') == 'BLOCKED'
            and report.get('motion_authorized') is False
            and report.get('reason') in (
                'RuntimeError: COMPUTE_PATH_SERVER_MISSING',
                'RuntimeError: FOLLOW_PATH_SERVER_MISSING'))


def unique_goals(primary, fallback, visited):
    result = []
    for goal in list(primary) + list(fallback):
        if len(goal) != 3 or not all(math.isfinite(v) for v in goal):
            continue
        if any(math.dist(goal[:2], q[:2]) < .35 for q in visited):
            continue
        if not any(math.dist(goal[:2], q[:2]) < .35 for q in result):
            result.append(goal)
    return result


def patch_live_plan(src):
    # Keep both original route checks, including final dispatch guard.
    old = """            first_heading, _ = attempt(reference['yaw'])
            require(angle(first_heading - reference['yaw']) <= .25, 'REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE')
            actual_heading, terminal_yaw = attempt(reference['yaw'])"""
    new = """            first_heading, _ = attempt(reference['yaw'])
            if angle(first_heading - reference['yaw']) > .25 and not reference['targets'] and not recovery_plan:
                report['requested_goal'] = list(report['goal'])
                reference['yaw'] = float(first_heading)
                report['goal'] = [*reference['goal'], reference['yaw']]
                report['exploration_heading_adjusted'] = True
                print('EXPLORATION_HEADING_ADJUSTED', report['goal'], flush=True)
            require(angle(first_heading - reference['yaw']) <= .25, 'REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE')
            actual_heading, terminal_yaw = attempt(reference['yaw'])"""
    require(src.count(old)==1,'HEADING_SOURCE_CHANGED')
    src=src.replace(old,new)
    old = "            raise RuntimeError('SENSORS_OR_NAVIGATION_STACK_NOT_IDLE')"
    new = """            data, received = node.snapshot()
            report['idle_gate_diagnostic'] = dict(
                ready=bool(node.ready()), graph_ok=bool(node.graph_ok()), idle=bool(idle()),
                active_actions=[name for name, ident in active_goals()],
                sensor_age_s={key: time.monotonic()-value for key,value in received.items()},
                publishers={topic:[p.node_name for p in node.get_publishers_info_by_topic(topic)]
                            for topic in ('/clock','/cmd_vel','/rescue_ugv/cmd_vel_request',
                                          '/rescue_ugv/scan','/model/rescue_ugv/odometry',
                                          '/model/rescue_ugv/cmd_vel')},
                request_subscribers=node.count_subscribers('/rescue_ugv/cmd_vel_request'),
                compute_path_ready=bool(node.plan.server_is_ready()))
            raise RuntimeError('SENSORS_OR_NAVIGATION_STACK_NOT_IDLE')"""
    require(src.count(old)==1,'IDLE_SOURCE_CHANGED')
    src=src.replace(old,new)
    compile(src,'live_plan_demo_copy.py','exec')
    return src


def verified_exploration_near_miss(report):
    """A safe stop is not an arrival success; allow fresh exploration only."""
    stop=report.get('terminal_stop')
    pose=report.get('final_pose')
    distance=report.get('endpoint_error_m')
    yaw=report.get('endpoint_yaw_error_rad')
    return (
        report.get('status') in ('STOPPED_ALTERNATIVE_PLANNED','STOPPED_NO_VERIFIED_ALTERNATIVE')
        and 'victim' in report and report['victim'] is None
        and report.get('motion_authorized') is True
        and report.get('action_status') == 4
        and report.get('action_error_code') == 0
        and 'interruption' in report and report['interruption'] is None
        and 'cancel_sent_mono_ns' in report and report['cancel_sent_mono_ns'] is None
        and report.get('final_idle_verified') is True
        and isinstance(stop,dict) and stop.get('verified') is True
        and isinstance(pose,list) and len(pose)==3
        and all(type(x) in (int,float) and math.isfinite(x) for x in pose)
        and type(distance) in (int,float) and math.isfinite(distance) and .15 < distance <= .25
        and type(yaw) in (int,float) and math.isfinite(yaw) and 0 <= yaw <= .25
        and type(report.get('arrival_clock_ns')) is int and report['arrival_clock_ns'] > 0
        and isinstance(report.get('stopped_snapshot'),str) and bool(report['stopped_snapshot'])
    )


def main(args):
    from rescue_gazebo_demo_v1 import capture
    # Existing validated capture gates remain unchanged; only allow no frontier so perception can decide.
    src=inspect.getsource(capture); old="require(options,'NO_VERIFIED_FRONTIER')"
    require(src.count(old)==1,'CAPTURE_SOURCE_CHANGED'); src=src.replace(old,'pass')
    # Direct subscription to request stream, rather than relying on discovery alone.
    changes = [
        ("msgs, rx, motor, clock_samples, odom_samples = {}, {}, [], [], []",
         "msgs, rx, motor, clock_samples, odom_samples, request_samples = {}, {}, [], [], [], []"),
        ("        if measured and key == 'odom':",
         "        if measured and key == 'request':\n            request_samples.append((now, stationary(msg, 1e-6, 1e-6)))\n        if measured and key == 'odom':"),
        ("('odom', Odometry, '/model/rescue_ugv/odometry')]:",
         "('odom', Odometry, '/model/rescue_ugv/odometry'), ('request', Twist, '/rescue_ugv/cmd_vel_request')]:"),
        ("        while time.monotonic() - t0 < 5:\n            rclpy.spin_once(node, timeout_sec=.05)",
         """        request_topic = '/rescue_ugv/cmd_vel_request'
        def graph():
            return {t: [p.node_name for p in node.get_publishers_info_by_topic(t)]
                    for t in (topic, request_topic, '/clock')}
        ready = False
        last_graph = None
        while time.monotonic() - t0 < 30:
            rclpy.spin_once(node, timeout_sec=.05)
            g = graph()
            if g != last_graph:
                print('DISCOVERY_GRAPH', json.dumps(g), flush=True)
                last_graph = g
            if (time.monotonic()-t0 >= 5 and
                g[topic] == ['rescue_safety_watchdog_v2'] and
                g[request_topic] == ['rescue_nav2_watchdog_bridge'] and
                len(g['/clock']) == 1 and 'request' in rx and
                time.monotonic()-rx['request'] <= .75):
                ready = True
                break
        require(ready, 'REQUEST_OR_MOTOR_DISCOVERY_NOT_READY: '+json.dumps(graph()))"""),
        ("        require([p.node_name for p in node.get_publishers_info_by_topic('/rescue_ugv/cmd_vel_request')] == ['rescue_nav2_watchdog_bridge'], 'REQUEST_GRAPH')",
         """        request_pub = [p.node_name for p in node.get_publishers_info_by_topic(request_topic)]
        print('REQUEST_GRAPH_ACTUAL', request_pub, 'REQUEST_SAMPLES', len(request_samples), flush=True)
        require(request_pub == ['rescue_nav2_watchdog_bridge'], 'REQUEST_GRAPH: '+repr(request_pub))
        require(len(request_samples)>=2 and all(v for _,v in request_samples), 'REQUEST_NOT_VERIFIED_ZERO')
        request_gaps = [b[0]-a[0] for a,b in zip(request_samples,request_samples[1:])]
        require(max(request_gaps+[request_samples[0][0]-t0,end-request_samples[-1][0]]) <= .75, 'REQUEST_OBSERVER_GAP')"""),
    ]
    for before, after in changes:
        require(src.count(before)==1, 'CAPTURE_PATCH_MISMATCH: '+before[:70])
        src=src.replace(before,after)
    ns=dict(capture.__globals__); exec(compile(src,'demo_capture_v4','exec'),ns); cap=ns['capture']
    require(args.execute_sim,'SIM_ONLY'); require((WORK/'rescue_global_final/supervisor_nav/live_plan.py').is_file(),'STACK_MISSING')
    require(PY.is_file() and RUNTIME.is_dir(),'PERCEPTION_MISSING')
    sys.path.insert(0,str(WORK/'rescue_global_final')); from staging_heading_policy import arrival_heading
    out=ROOT/'search_demo_v6_runs'/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    print('REPORT_DIR',out,flush=True)
    original=WORK/'rescue_global_final/supervisor_nav'; demo=original.parent/('search_supervisor_'+uuid.uuid4().hex[:10]); shutil.copytree(original,demo)
    for fn,pattern in [('live_plan.py','node.plan.wait_for_server(timeout_sec=5)'),('follow.py','client.wait_for_server(timeout_sec=5)')]:
        p=demo/fn; s=p.read_text(); require(s.count(pattern)==1,'SUPERVISOR_SOURCE_CHANGED')
        s=s.replace(pattern,pattern.replace('timeout_sec=5','timeout_sec=25'))
        if fn=='live_plan.py': s=patch_live_plan(s)
        compile(s,str(p),'exec'); p.write_text(s)
    # Same sibling-directory layout as the previously successful single-route demo.
    env=os.environ.copy()
    dump(out/'DEMO_CONFIGURATION.json',dict(supervisor_copy=str(demo),server_wait_s=25,max_discovery_retries=3,same_client_heading_adjustment=True,known_area_viewpoints=True,original_sources_modified=False))
    nav=demo/'supervisor_nav.py'; visited=[]; history=[]; begin=time.monotonic(); active=None
    status='TIME_OR_GOAL_LIMIT'; total=0.; remembered=None; discovery_retries=0; map_retries=0; completed_moves=0; step=0
    def run_goal(stage,goal,target,idx):
        task='search-'+uuid.uuid4().hex[:16]; req=stage/f'REQ_{idx}.json'; r=dict(task_id=task,frame='map',goal=goal)
        if target:r['victim']={'id':'provisional-ground-observation','xy':target['xy']}
        dump(req,r); dst=stage/f'RESULT_{idx}.json'; trace=stage/f'TRACE_{idx}.log'
        cmd=[sys.executable,str(nav),'--state-dir',str(STATE),'start','--request',str(req),'--snapshot',str(stage/'SNAPSHOT.zip'),'--stack',str(WORK),'--execute-sim']
        print('APPROACH' if target else 'EXPLORE',goal,flush=True)
        print('CANCEL:',sys.executable,original/'supervisor_nav.py','--state-dir',STATE,'cancel',task,flush=True)
        with dst.open('w') as f, trace.open('w') as log:
            p=subprocess.Popen(cmd,stdout=f,stderr=log,env=env,start_new_session=True)
            try:
                while p.poll() is None:time.sleep(.2)
            except KeyboardInterrupt:
                subprocess.run([sys.executable,str(original/'supervisor_nav.py'),'--state-dir',str(STATE),'cancel',task],env=env,check=False)
                print('CANCEL_SENT_WAITING_FOR_SUPERVISOR_STOP',flush=True)
                p.wait(); raise
        report=json.loads(dst.read_text()); print('NAV_RESULT',report.get('status'),report.get('reason'),flush=True)
        if 'idle_gate_diagnostic' in report: print('IDLE_GATE_DETAIL',json.dumps(report['idle_gate_diagnostic']),flush=True)
        if report.get('exploration_heading_adjusted'): print('EXPLORATION_HEADING_ADJUSTED',report['goal'],flush=True)
        return report
    try:
        while completed_moves <= args.max_goals:
            if time.monotonic()-begin>args.max_minutes*60:break
            mem = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
            print('MEM_AVAILABLE_MIB', round(mem['MemAvailable']/1024), flush=True)
            if mem['MemAvailable'] < 2*1024*1024:
                status='LOW_MEMORY_STOPPED';break
            stage=out/f'stage_{step:03}'; stage.mkdir(); print('OBSERVE',step,flush=True); step+=1
            # Motion is not active here; fresh observation then independently checked stationary map capture.
            rows=observe(stage); target=match(rows)
            if target: print('VICTIM_CANDIDATE',json.dumps(target),flush=True)
            else: print('SEARCHING_NO_MATCHED_GROUND_TARGET',flush=True)
            fallback=cap(stage,WORK)
            _,_,_,_,pose=get_map(stage/'SNAPSHOT.zip')
            require(all(math.dist(pose[:2],row['pose'][:2])<=.05 and abs(math.remainder(pose[2]-row['pose'][2],math.tau))<=.05 for row in rows),'POSE_CHANGED_SINCE_OBSERVATION')
            if target:
                if remembered and math.dist(target['xy'],remembered['xy'])>.65:
                    status='TARGET_ASSOCIATION_UNCERTAIN_STOPPED';break
                remembered=target
                if target['near_surface_m']<1.8:
                    status='CLOSE_RANGE_SAFETY_STOP_NOT_ARRIVAL_VERIFIED';break
                if 1.8<=target['range_m']<=2.30:
                    status='VICTIM_OBSERVATION_STOPPED';print(status, 'range_m',target['range_m'],flush=True);break
            elif remembered:
                status='TARGET_LOST_STOPPED';break
            elif any(r['candidates'] or any(c.get('rgb_support') and c.get('thermal_support') for c in r['raw_candidates']) for r in rows):
                status='AMBIGUOUS_VICTIM_OBSERVATION_STOPPED';break
            if completed_moves==args.max_goals:break
            goals=goal_options(stage/'SNAPSHOT.zip',target,visited)
            if not target:
                goals=unique_goals(goals,[g for g in fallback if math.dist(g[:2],pose[:2])<=2.5],visited)
                if not goals:
                    print('FRONTIER_EMPTY_SEARCH_KNOWN_VIEWPOINTS',flush=True)
                extra=known_area_viewpoints(stage/'SNAPSHOT.zip',visited,goals,limit=6 if not goals else 3)
                goals=unique_goals(goals,extra,visited)
            print('SAFE_CANDIDATE_GOALS',json.dumps(goals),flush=True)
            moved=False; retry_discovery=False
            for j,g in enumerate(goals):
                if time.monotonic()-begin>args.max_minutes*60:break
                r=run_goal(stage,g,target,f'{j}');history.append(r)
                if discovery_failure(r):
                    discovery_retries+=1
                    print('NAV_DISCOVERY_RETRY',discovery_retries,'OF',3,'FRESH_OBSERVATION_REQUIRED',flush=True)
                    if discovery_retries>3:
                        status='NAV2_DISCOVERY_UNAVAILABLE_STOPPED';return
                    retry_discovery=True;break
                if r.get('status')=='REACHED_AND_STOPPED' and r.get('final_idle_verified') is True:
                    total+=float(r.get('odometry_travel_m',0));visited.append(g[:2]);visited.append(r['final_pose'][:2]); moved=True;break
                if (r.get('status')=='BLOCKED' and r.get('motion_authorized') is False
                    and r.get('reason')=='RuntimeError: LIVE_MAP_DIFFERS_FROM_REFERENCE'):
                    map_retries+=1
                    print('MAP_CHANGED_FRESH_OBSERVATION_RETRY',map_retries,'OF',3,flush=True)
                    if map_retries>3:
                        status='LIVE_MAP_UNSTABLE_STOPPED';return
                    retry_discovery=True;break
                if r.get('motion_authorized') is True:
                    if not target and verified_exploration_near_miss(r):
                        require(Path(r['stopped_snapshot']).is_file(),'STOPPED_SNAPSHOT_MISSING')
                        total+=float(r['odometry_travel_m'])
                        visited.extend([g[:2],r['final_pose'][:2]])
                        moved=True
                        print('EXPLORATION_NEAR_MISS_VERIFIED_STOP',
                              'endpoint_error_m',r['endpoint_error_m'],
                              'FRESH_OBSERVATION_AND_MAP_REQUIRED',flush=True)
                        break
                    if (not target and r.get('status') in ('STOPPED_ALTERNATIVE_PLANNED','STOPPED_NO_VERIFIED_ALTERNATIVE')
                        and r.get('final_idle_verified') is True and r.get('terminal_stop',{}).get('verified') is True
                        and r.get('action_status') in (5,6) and r.get('interruption') in (None,'STAGE_TIME_BOUND')):
                        total+=float(r.get('odometry_travel_m',0));visited.append(g[:2]);moved=True
                        print('VERIFIED_STOP_REPLAN_NEXT_OBSERVATION',flush=True);break
                    status='NAVIGATION_INTERRUPTED_STOP_REVIEW_REQUIRED';return
                if r.get('status') not in ('BLOCKED','STOPPED_ALTERNATIVE_PLANNED','STOPPED_NO_VERIFIED_ALTERNATIVE','STOPPED_REPLAN_ERROR'):
                    status='NAVIGATION_STATE_UNCERTAIN_STOPPED';return
                if any(x in (r.get('reason') or '') for x in ('SIM_CLOCK','TF_STALE','NOT_IDLE','SENSORS_OR_NAVIGATION','LIVE_MAP_DIFFERS','WATCHDOG','FINAL_DISPATCH')):
                    status='LIVE_GATE_BLOCKED';return
                visited.append(g[:2])
            if retry_discovery:
                time.sleep(2);continue
            if not moved:status='NO_SAFE_ROUTE_STOPPED';break
            completed_moves+=1; discovery_retries=0; map_retries=0
    except KeyboardInterrupt:status='OPERATOR_CANCEL';raise
    except Exception as e:status='BLOCKED: '+str(e);print(status,flush=True);raise
    finally:
        dump(out/'REPORT.json',dict(status=status,total_travel_m=total,stages=history,last_provisional_target=remembered,world_ground_truth_used=False,vla_motion_authorized=False,arrival_verified=False,registration_validated=False,mode='ground_sensor_guided_simulation_demo',completed_moves=completed_moves,discovery_retries=discovery_retries,map_retries=map_retries))
        print('MISSION_RESULT',status,'TRAVEL_M',round(total,3),'REPORT_DIR',out,flush=True)
        # Preserve the exact patched source in the report folder, not the repository.
        shutil.copytree(demo,out/'supervisor_source',dirs_exist_ok=True)
        shutil.rmtree(demo)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--infer',type=Path);p.add_argument('--preview-snapshot',type=Path);p.add_argument('--execute-sim',action='store_true');p.add_argument('--max-goals',type=int,default=24);p.add_argument('--max-minutes',type=float,default=15);a=p.parse_args()
    if a.infer:infer(a.infer,a.infer)
    elif a.preview_snapshot:
        sys.path.insert(0,str(WORK/'rescue_global_final'))
        print('OFFLINE_KNOWN_VIEWPOINTS',json.dumps(known_area_viewpoints(a.preview_snapshot,[])))
    else:
        require(1<=a.max_goals<=40 and 1<=a.max_minutes<=30,'INVALID_LIMIT');main(a)
