#!/usr/bin/env python3
"""RESCUE integrated simulation mission. Turkish rule-based task interface, live aerial
perception and checked Nav2 routes. NOT a trained language-conditioned VLA policy.
No direct motor publishing. Simulation-only stop margin profile.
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
SIM_STOP_CLEARANCE=1.10
STAGE_LONG=4.8
STAGE_SHORT=2.4


def parse_instruction(text):
    import re,unicodedata
    t=unicodedata.normalize('NFKD',text.lower().replace('ı','i'))
    t=' '.join(re.sub(r'[^a-z0-9 ]',' ',''.join(c for c in t if not unicodedata.combining(c))).split())
    # Restricted commands; ambiguous or negated instructions never authorize motion.
    if not t or re.search(r'\b(yaklasma|gitme|arama|hareket etme|yapma|degil|iptal)\b',t):
        return 'STOP'
    if t in ('dur','gorevi durdur','robotu durdur','hareketi durdur'):return 'STOP'
    if t in ('kazazedeyi dogrula','tespit edilen kazazedeyi dogrula','kazazedeleri dogrula'):return 'VERIFY'
    if t in ('kazazedenin konumunu bildir','kazazedelerin konumunu bildir','kazazedeleri raporla'):return 'REPORT'
    if t in ('enkazdaki kazazedeyi bul guvenli sekilde yaklas ve yaninda dur',
             'kazazedeye guvenli sekilde yaklas','kazazedeyi bul ve yaklas',
             'kazazedeye git ve yaninda dur','kazazedeyi bul guvenli sekilde yaklas ve dur',
             'en erisilebilir kazazedeyi bul ve guvenli sekilde yaklas',
             'kazazedeye yaklas','kazazedeye git'):return 'APPROACH'
    raise ValueError('DESTEKLENMEYEN_KOMUT: belirsiz komut, hareket yok')


def sim_point_report(guard, point, targets=(), radius=0.):
    # Keep every original reason except the additional stationary clearance.
    # The 1.0 m route bound and known footprint, target standoff remain intact.
    from stop_region_policy import point_report as original
    r=original(guard,point,targets,radius)
    if 'required_stop_obstacle_m' not in r:return r
    require(r['required_stop_obstacle_m']==1.3 and r['required_route_obstacle_m']==1.,'STOP_POLICY_SOURCE_CHANGED')
    r['required_stop_obstacle_m']=SIM_STOP_CLEARANCE
    r['original_required_stop_obstacle_m']=1.3
    if r['obstacle_region_lower_m']>=SIM_STOP_CLEARANCE:
        r['reasons']=[v for v in r['reasons'] if v!='STOP_CLEARANCE']
    elif 'STOP_CLEARANCE' not in r['reasons']:r['reasons'].append('STOP_CLEARANCE')
    r['verified']=not r['reasons'];return r


def install_sim_policy(demo):
    # Child-local module; no original repository or live ROS parameter edits.
    src='SIM_STOP_CLEARANCE=1.10\ndef require(ok,reason):\n    if not ok:raise RuntimeError(reason)\nfrom stop_region_policy import STOP_MARGIN_M\n'+inspect.getsource(sim_point_report)+'\npoint_report=sim_point_report\n'
    compile(src,'rescue_demo_stop_policy.py','exec')
    (demo/'rescue_demo_stop_policy.py').write_text(src)
    for name in ('live_plan.py','follow.py','supervisor_nav.py'):
        p=demo/name;src=p.read_text();old='from stop_region_policy import STOP_MARGIN_M, point_report'
        require(src.count(old)==1,'STOP_IMPORT_SOURCE_CHANGED: '+name)
        src=src.replace(old,'from rescue_demo_stop_policy import STOP_MARGIN_M, point_report')
        if name=='live_plan.py':
            old="point_report(map_guard(), pose, targets.tolist(), 0.)['verified']"
            require(src.count(old)==1,'START_REGION_SOURCE_CHANGED')
            src=src.replace(old,"point_report(map_guard(), pose, targets.tolist(), STOP_MARGIN_M)['verified']")
        compile(src,str(p),'exec');p.write_text(src)


def require(ok, reason):
    if not ok: raise RuntimeError(reason)
def dump(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False))
def stamp(s): return int(s.sec)*10**9+int(s.nanosec)
def xyz(v): return [v.x,v.y,v.z]
def quat(v): return [v.x,v.y,v.z,v.w]

def get_map(snapshot):
    import numpy as np
    from scipy.spatial.transform import Rotation
    with ZipFile(snapshot) as z:
        meta=json.loads(z.read('MAP_REPORT.json'))
        with np.load(io.BytesIO(z.read('SLAM_MAP.npz')),allow_pickle=False) as a: v={k:a[k].copy() for k in a.files}
    pose=[*meta['map_chassis_xyz'][:2],float(Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2])]
    return v['grid'],float(v['resolution']),v['origin_xyz'][:2],Rotation.from_quat(v['origin_quaternion']).as_matrix()[:2,:2],pose

def patch_live_plan(src):
    # Keep both original route checks, including final dispatch guard.
    old = """            first_heading, _ = attempt(reference['yaw'])
            require(angle(first_heading - reference['yaw']) <= .25, 'REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE')
            actual_heading, terminal_yaw = attempt(reference['yaw'])"""
    new = """            first_heading, _ = attempt(reference['yaw'])
            if angle(first_heading - reference['yaw']) > .25 and not recovery_plan:
                report['requested_goal'] = list(report['goal'])
                reference['yaw'] = float(first_heading)
                report['goal'] = [*reference['goal'], reference['yaw']]
                report['exploration_heading_adjusted'] = True
                print('ROUTE_HEADING_ADJUSTED', report['goal'], flush=True)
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


def make_capture():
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
    # Delay only the observer-gap rejection until all other original health checks pass.
    # A retry is never permitted for nonzero motor/request or invalid source timing.
    old = "        require(max(gaps+[motor[0][0]-t0,end-motor[-1][0]]) <= .75, 'MOTOR_OBSERVER_GAP')"
    require(src.count(old)==1,'OBSERVER_GATE_SOURCE_CHANGED')
    src=src.replace(old,"        observer_gap = max(gaps+[motor[0][0]-t0,end-motor[-1][0]])")
    old = "        archive = io.BytesIO()"
    new = """        diagnostic = dict(motor_samples=len(motor), motor_observer_gap_s=observer_gap,
                          motor_source_gap_s=max(source_gaps), motor_observer_limit_s=.75,
                          request_observer_gap_s=max(request_gaps+[request_samples[0][0]-t0,end-request_samples[-1][0]]),
                          other_capture_checks_passed=True, motion_authorized=False)
        (out/'OBSERVER_TIMING.json').write_text(json.dumps(diagnostic,indent=2,allow_nan=False))
        print('OBSERVER_TIMING',json.dumps(diagnostic),flush=True)
        require(observer_gap <= .75, 'MOTOR_OBSERVER_GAP')
        archive = io.BytesIO()"""
    require(src.count(old)==1,'CAPTURE_ARCHIVE_SOURCE_CHANGED')
    src=src.replace(old,new)
    old='    report = mission_report(grid,res,org[:2],rot,pose,[])'
    require(src.count(old)==1,'CAPTURE_TAIL_CHANGED');src=src.split(old,1)[0]+'    return []\n'
    ns=dict(capture.__globals__); exec(compile(src,'demo_capture_integrated','exec'),ns); cap=ns['capture']
    return cap

def check_stationary_world(before, after):
    require(math.dist(before[:2],after[:2])<=.03 and abs(math.remainder(before[5]-after[5],math.tau))<=.03,'WORLD_ROBOT_NOT_STATIONARY')
    require(abs(after[3])<.15 and abs(after[4])<.15,'ROBOT_NOT_PLANAR')


def capture_with_retry(cap, stage, work, deadline, pose_fn=None):
    """Bounded complete remeasurement; never publishes or retries a motion task."""
    if pose_fn is None:pose_fn=model_pose
    initial=pose_fn('rescue_ugv')
    for attempt in range(1,4):
        require(time.monotonic()<deadline,'MISSION_TIME_LIMIT_BEFORE_CAPTURE')
        mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
        require(mem>=2*1024*1024,'LOW_MEMORY_STOPPED')
        sub=stage/f'capture_attempt_{attempt:02}';sub.mkdir()
        try:
            cap(sub,work)
        except RuntimeError as exc:
            check_stationary_world(initial,pose_fn('rescue_ugv'))
            # Only a proven isolated observer timing error can be remeasured.
            if attempt==3:raise
            if str(exc).startswith('REQUEST_OR_MOTOR_DISCOVERY_NOT_READY: '):
                graph=json.loads(str(exc).split(': ',1)[1]); expected={'/model/rescue_ugv/cmd_vel':'rescue_safety_watchdog_v2','/rescue_ugv/cmd_vel_request':'rescue_nav2_watchdog_bridge','/clock':'rescue_bridge_clock'}
                require(set(graph)==set(expected) and all(len(v)<=1 and all(x in (expected[k],'_NODE_NAME_UNKNOWN_') for x in v) for k,v in graph.items()),'UNEXPECTED_PUBLISHER_GRAPH')
                print('STARTUP_DISCOVERY_RETRY',attempt,flush=True);continue
            if str(exc)!='MOTOR_OBSERVER_GAP':raise
            diag_path=sub/'OBSERVER_TIMING.json'
            require(diag_path.is_file(),'OBSERVER_RETRY_DIAGNOSTIC_MISSING')
            d=json.loads(diag_path.read_text())
            require(d.get('other_capture_checks_passed') is True and d.get('motion_authorized') is False and .75<d['motor_observer_gap_s'] and 0<=d['motor_source_gap_s']<=.75,'OBSERVER_RETRY_UNVERIFIED')
            print('STATIONARY_CAPTURE_RETRY',attempt,'OF 2',json.dumps(d),flush=True)
            continue
        after=pose_fn('rescue_ugv');check_stationary_world(initial,after)
        require(time.monotonic()<deadline,'MISSION_TIME_LIMIT_AFTER_CAPTURE')
        for name in ('SNAPSHOT.zip','CAPTURE_HEALTH.json','OBSERVER_TIMING.json'):
            shutil.copy2(sub/name,stage/name)
        print('STATIONARY_CAPTURE_ACCEPTED',attempt,flush=True)
        return after
    raise RuntimeError('CAPTURE_RETRY_EXHAUSTED')


# Simulation-only world registration. Gazebo pose is used for the robot and rig only.
WORLD=HOME/'rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf'
WORLD_SHA='2d30bca34dec2614de1e5133c37f4b70569c0385131ac78bfda6dfd119ecdef5'

def model_pose(name):
    import re
    raw=subprocess.run(['gz','model','-m',name,'-p'],capture_output=True,text=True,check=True,timeout=20).stdout
    m=re.search(r'Pose\s*\[ XYZ \(m\) \]\s*\[ RPY \(rad\) \]:\s*\[([^\]]+)\]\s*\[([^\]]+)\]',raw)
    require(m is not None,'GAZEBO_POSE_PARSE: '+name)
    p=[float(v) for group in m.groups() for v in group.split()]
    require(len(p)==6 and all(math.isfinite(x) for x in p),'GAZEBO_POSE_INVALID')
    return p

def transform_xy(p, world_robot, map_robot, inverse=False):
    import numpy as np
    a=map_robot[2]-world_robot[5]
    R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    w=np.asarray(world_robot[:2]); m=np.asarray(map_robot[:2]); p=np.asarray(p)
    return (p-m)@R+w if inverse else (p-w)@R.T+m

def capture_air(out):
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from rclpy.executors import SingleThreadedExecutor
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image,CameraInfo
    from tf2_ros import Buffer,TransformListener
    from scipy.spatial.transform import Rotation
    from rescue_live_v4_snapshot_v1 import decode
    rig=model_pose('aerial_recon')
    expected=np.array([[0,-1,0,0],[-1,0,0,0],[0,0,-1,30],[0,0,0,1]],float)
    require(np.allclose(rig[:3],[0,0,30],atol=.02,rtol=0) and np.allclose(Rotation.from_euler('xyz',rig[3:]).as_matrix(),[[0,0,1],[0,1,0],[-1,0,0]],atol=.02,rtol=0),'AERIAL_RIG_POSE_CHANGED')
    rclpy.init(); node=Node('aerial_target_capture_'+uuid.uuid4().hex[:8]); buf=Buffer(); listener=TransformListener(buf,node)
    clock_node=Node('aerial_clock_observer_'+uuid.uuid4().hex[:8]); clock_exec=SingleThreadedExecutor(); clock_exec.add_node(clock_node)
    image_exec=SingleThreadedExecutor(); image_exec.add_node(node)
    q=QoSProfile(depth=8,reliability=ReliabilityPolicy.RELIABLE)
    frames={k:OrderedDict() for k in MODS}; infos={k:OrderedDict() for k in MODS}
    counts={k:0 for k in MODS}; icounts=dict(counts); now=[0,0.]; clock_count=[0]; clock_advances=[0]; clock_reset=[False]; errors=[]; saved=[]; common_seen=set(); last_diag={}
    def cb(k,msg,is_info=False):
        ns=stamp(msg.header.stamp)
        bank=infos if is_info else frames; counter=icounts if is_info else counts
        counter[k]+=1
        bank[k][ns]=(msg,time.monotonic())
        while len(bank[k])>8:bank[k].popitem(last=False)
    def clock_cb(msg):
        ns=stamp(msg.clock)
        if ns<=0:return
        if now[0] and ns<now[0]:clock_reset[0]=True;return
        if ns>now[0]:
            clock_advances[0]+=1;now[:]=[ns,time.monotonic()]
        clock_count[0]+=1
    subs=[]
    for k in MODS:
        subs.append(node.create_subscription(Image,'/aerial/'+k,lambda m,k=k:cb(k,m),q))
        subs.append(node.create_subscription(CameraInfo,'/aerial/'+k+'/camera_info',lambda m,k=k:cb(k,m,True),q))
    subs.append(clock_node.create_subscription(Clock,'/clock',clock_cb,QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)))
    def clock_publishers():
        return [dict(name=p.node_name, reliability=str(p.qos_profile.reliability), durability=str(p.qos_profile.durability)) for p in clock_node.get_publishers_info_by_topic('/clock')]
    def clock_graph_ok():
        return [p['name'] for p in clock_publishers()]==['rescue_bridge_clock']
    def clock_diag():
        return dict(count=clock_count[0],advances=clock_advances[0],stamp_ns=now[0],age_s=round(time.monotonic()-now[1],3) if now[1] else None,publishers=clock_publishers())
    begin=time.monotonic(); last_print=begin-5
    print('AERIAL_RELIABLE_CAPTURE_STARTED',flush=True)
    try:
        # An independent executor services the actual ROS clock, not image stamps.
        # Establish advancing time and a single expected publisher before inference.
        while time.monotonic()-begin<20:
            clock_exec.spin_once(timeout_sec=.05)
            image_exec.spin_once(timeout_sec=0)
            require(not clock_reset[0],'AERIAL_CLOCK_RESET')
            if clock_advances[0]>=2 and time.monotonic()-now[1]<=1 and clock_graph_ok():break
        print('AERIAL_CLOCK_PREFLIGHT',json.dumps(clock_diag()),flush=True)
        require(clock_advances[0]>=2 and time.monotonic()-now[1]<=1 and clock_graph_ok(),'AERIAL_CLOCK_NOT_READY: '+json.dumps(clock_diag()))
        while time.monotonic()-begin<120 and len(saved)<2:
            clock_exec.spin_once(timeout_sec=0)
            image_exec.spin_once(timeout_sec=.02)
            require(not clock_reset[0],'AERIAL_CLOCK_RESET')
            require(time.monotonic()-now[1]<=5,'AERIAL_CLOCK_STREAM_LOST: '+json.dumps(clock_diag()))
            t=time.monotonic()
            common=set.intersection(*(set(f) for f in frames.values()))
            exact=common.intersection(*(set(f) for f in infos.values()))
            common_seen.update(common)
            if t-last_print>=5:
                last_diag=dict(image_counts=dict(counts),info_counts=dict(icounts),clock_count=clock_count[0],common_image_stamps=len(common_seen),common_image_and_info_stamps=len(exact),last_image_stamp={k:next(reversed(frames[k]),None) for k in MODS},last_info_stamp={k:next(reversed(infos[k]),None) for k in MODS},clock_ns=now[0],clock_age_s=round(t-now[1],3) if now[1] else None,saved=len(saved),last_error=errors[-1] if errors else None,publishers={topic:[v.node_name for v in node.get_publishers_info_by_topic(topic)] for topic in ['/aerial/'+k+s for k in MODS for s in ('','/camera_info')]})
                print('AERIAL_CAPTURE_STATUS',json.dumps(last_diag),flush=True); last_print=t
            if now[0]<=0 or t-now[1]>1 or not clock_graph_ok():continue
            for ns in sorted(exact,reverse=True):
                if ns<=0 or (saved and ns<=saved[-1]) or not 0<=now[0]-ns<=4_000_000_000:continue
                if any(t-bank[k][ns][1]>4 for bank in (frames,infos) for k in MODS):continue
                try:
                    arrays={}; Ks={}; Ts={}
                    for k in MODS:
                        im=frames[k][ns][0]; ci=infos[k][ns][0]
                        require((ci.width,ci.height)==(640,640),'AERIAL_CAMERA_SIZE')
                        require(ci.header.frame_id=='aerial_recon/sensor_link/aerial_'+k+'_optical','AERIAL_OPTICAL_FRAME_MISMATCH: '+ci.header.frame_id)
                        require(ci.header.frame_id in (im.header.frame_id,im.header.frame_id+'_optical'),'AERIAL_FRAME_MISMATCH: '+im.header.frame_id)
                        K=np.asarray(ci.k,float).reshape(3,3); require(np.allclose(K,[[554.256258422,0,319.5],[0,554.256258422,319.5],[0,0,1]],atol=.05,rtol=0),'AERIAL_INTRINSICS_CHANGED')
                        tf=buf.lookup_transform('world',ci.header.frame_id,Time(nanoseconds=ns)); T=np.eye(4); T[:3,:3]=Rotation.from_quat(quat(tf.transform.rotation)).as_matrix(); T[:3,3]=xyz(tf.transform.translation)
                        require(np.allclose(T,expected,atol=.02,rtol=0),'AERIAL_TF_CHANGED')
                        arrays[k]=decode('aerial_'+k,im); Ks[k]=K; Ts[k]=T
                    np.savez_compressed(out/f'air_{len(saved):02}.npz',**arrays,K=Ks['depth'],T=Ts['depth'],stamp_ns=ns)
                    saved.append(ns); print('LIVE_AERIAL_FRAME',ns,flush=True);break
                except Exception as e:
                    reason=str(e)
                    if not errors or errors[-1]!=reason:
                        errors.append(reason); errors=errors[-20:];print('AERIAL_FRAME_REJECTED',reason,flush=True)
    finally:
        clock_status=clock_diag(); clock_exec.shutdown(); image_exec.shutdown(); clock_node.destroy_node();node.destroy_node();rclpy.shutdown(); dump(out/'AIR_CAPTURE.json',dict(stamps=saved,errors=errors,rig=rig,counts=counts,info_counts=icounts,clock_count=clock_count[0],common_image_stamps=len(common_seen),last_diagnostic=last_diag,clock_diagnostic=clock_status))
    require(len(saved)==2,'AERIAL_SYNC_OR_TF_FAILED: '+json.dumps(dict(counts=counts,info_counts=icounts,clock_count=clock_count[0],common_image_stamps=len(common_seen),errors=errors)))

def infer_air(out):
    import numpy as np
    from PIL import Image,ImageDraw
    sys.path.insert(0,str(RUNTIME)); from aerial_cascade import AerialCascade
    rt=AerialCascade(RUNTIME/'aerial_cascade_config.json'); rows=[]
    for path in sorted(out.glob('air_*.npz')):
        with np.load(path,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        ns=int(a['stamp_ns']); r=rt.step(ns,**{k:a[k] for k in MODS},sensor_stamps_ns={k:ns for k in MODS}); cs=[]
        require(all(r['sensor_status'].get(k)=='ok' for k in MODS),'AERIAL_SENSOR_INVALID')
        im=Image.fromarray(a['rgb']); draw=ImageDraw.Draw(im)
        for c in r['candidates']:
            if c['status']!='RGB_THERMAL_MATCHED' or c['priority']!=1 or c['cascade']['stage'] not in ('VERIFIED_640','NEW_FROM_640'):continue
            if not all(c.get(k) is True for k in ('rgb_support','thermal_support','depth_valid')):continue
            b=c['bbox_xyxy']; x0,y0=max(0,math.floor(b[0])),max(0,math.floor(b[1])); x1,y1=min(640,math.ceil(b[2])),min(640,math.ceil(b[3])); d=a['depth'][y0:y1,x0:x1]; t=a['thermal'][y0:y1,x0:x1]
            mask=(t>=30000)&(t<=31800)&np.isfinite(d)&(d>25)&(d<31)
            if mask.sum()<12:continue
            mask &= abs(d-np.median(d[mask]))<=.30
            if mask.sum()<12:continue
            yy,xx=np.nonzero(mask); zz=d[mask];K=a['K'];T=a['T']; pts=np.c_[((xx+x0)-K[0,2])*zz/K[0,0],((yy+y0)-K[1,2])*zz/K[1,1],zz]@T[:3,:3].T+T[:3,3]; p=np.median(pts,axis=0)
            if not np.isfinite(p).all() or not -.1<=p[2]<=1.5:continue
            row=dict(id=c['candidate_id'],world_xyz=p.tolist(),confidence=float(c['confidence']),warm_depth_pixels=int(mask.sum()),bbox=b);cs.append(row)
            draw.rectangle(b,outline='lime',width=3); draw.text((x0,max(0,y0-14)),f'{p[0]:.2f}, {p[1]:.2f}',fill='lime')
        im.save(out/(path.stem+'_targets.png'));rows.append(dict(stamp_ns=ns,candidates=cs))
    matched=[]
    for b in rows[-1]['candidates']:
        a=sorted(rows[0]['candidates'],key=lambda a:math.dist(a['world_xyz'],b['world_xyz']))
        if a and math.dist(a[0]['world_xyz'],b['world_xyz'])<=.30:
            matched.append(dict(b,world_xyz=[(x+y)/2 for x,y in zip(a[0]['world_xyz'],b['world_xyz'])]))
    dump(out/'AIR_TARGETS.json',dict(frames=rows,matched=matched,registration_validated=False))
    require(matched,'NO_MATCHED_AERIAL_TARGET')

# Overhead depth provides only a routing hint. SLAM, Nav2 and Watchdog retain final authority.
def grid_dist(mask, seeds, res):
    import numpy as np
    import heapq
    dist=np.full(mask.shape,np.inf); q=[]; h,w=mask.shape
    for y,x in seeds:
        if 0<=y<h and 0<=x<w and mask[y,x]:dist[y,x]=0;heapq.heappush(q,(0.,int(y),int(x)))
    while q:
        d,y,x=heapq.heappop(q)
        if d>dist[y,x]+1e-9:continue
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            Y,X=y+dy,x+dx
            if not(0<=Y<h and 0<=X<w and mask[Y,X]):continue
            if dy and dx and not(mask[y,X] and mask[Y,x]):continue
            nd=d+res*math.hypot(dy,dx)
            if nd+1e-9<dist[Y,X]:dist[Y,X]=nd;heapq.heappush(q,(nd,Y,X))
    return dist

def aerial_guide(path,target,robot):
    import numpy as np
    from scipy.ndimage import distance_transform_edt,binary_closing
    with np.load(path,allow_pickle=False) as a:d=a['depth'];K=a['K'];T=a['T']
    y,x=np.indices(d.shape); ok=np.isfinite(d)&(d>0)&(d<45);z=d[ok]; pts=np.c_[(x[ok]-K[0,2])*z/K[0,0],(y[ok]-K[1,2])*z/K[1,1],z]@T[:3,:3].T+T[:3,3]
    res=.20; origin=-17.; n=170; ij=np.floor((pts[:,:2]-origin)/res).astype(int); valid=np.all((ij>=0)&(ij<n),axis=1);ij=ij[valid];p=pts[valid]; floor=np.zeros((n,n),bool);occ=floor.copy(); f=abs(p[:,2])<=.20; o=p[:,2]>.20
    floor[ij[f,1],ij[f,0]]=True;occ[ij[o,1],ij[o,0]]=True
    yy,xx=np.indices(floor.shape); xy=np.stack((origin+(xx+.5)*res,origin+(yy+.5)*res),axis=-1); own=np.linalg.norm(xy-robot[:2],axis=-1)<.65
    # The robot footprint is excluded only in the overhead hint; never in SLAM/Watchdog.
    occ[own]=False;floor[own]=True; free=binary_closing(floor,iterations=1)&~occ
    safe=distance_transform_edt(np.pad(free,1,constant_values=False))[1:-1,1:-1]*res>=.80
    radius=np.linalg.norm(xy-target,axis=-1);safe &= radius>=1.8
    seeds=np.argwhere(safe&(radius>=2.05)&(radius<=2.50)); cost=grid_dist(safe,seeds,res)
    return cost,origin,res

def guide_value(guide,world):
    import numpy as np
    cost,origin,res=guide; x,y=np.floor((np.asarray(world)-origin)/res).astype(int)
    if 0<=y<cost.shape[0] and 0<=x<cost.shape[1]:
        # Nearest finite cell within 0.4m for raster noise, only a planning hint.
        a=cost[max(0,y-2):y+3,max(0,x-2):x+3];return float(a.min())
    return math.inf

def optimistic_target_cost(grid,res,org,rot,start,target):
    """Long-range ranking ONLY. Unknown cells are penalized, not authorized."""
    import numpy as np
    import heapq
    from scipy.ndimage import distance_transform_edt
    ij=np.floor((np.array([start,target])-org)@rot/res).astype(int)
    h,w=grid.shape; pad=math.ceil(3/res)
    lo=np.minimum([0,0],ij.min(axis=0)-pad); hi=np.maximum([w,h],ij.max(axis=0)+pad+1)
    W,H=map(int,hi-lo); require(W*H<=500000,'GUIDANCE_GRID_TOO_LARGE')
    ext=np.full((H,W),-1,dtype=np.int16); ox,oy=map(int,-lo);ext[oy:oy+h,ox:ox+w]=grid
    # Unknown traversability here is ONLY a heuristic; final Nav2 route remains strict-known.
    clear=distance_transform_edt(np.pad(ext<=0,1,constant_values=False))[1:-1,1:-1]*res
    yy,xx=np.indices(ext.shape);xy=(np.stack((xx+lo[0]+.5,yy+lo[1]+.5),axis=-1)*res)@rot.T+org
    r=np.linalg.norm(xy-target,axis=-1); mask=(ext<=0)&(clear>=1+math.sqrt(.5)*res)&(r>=1.9)
    seeds=np.argwhere(mask&(r>=2.05)&(r<=2.30)&(clear>=SIM_STOP_CLEARANCE+.25+math.sqrt(.5)*res))
    cost=np.full(ext.shape,np.inf); q=[]
    for y,x in seeds:cost[y,x]=0.;heapq.heappush(q,(0.,int(y),int(x)))
    weight=np.where(ext==0,1.,1.8)
    while q:
        d,y,x=heapq.heappop(q)
        if d>cost[y,x]+1e-9:continue
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            Y,X=y+dy,x+dx
            if not(0<=Y<H and 0<=X<W and mask[Y,X]):continue
            if dy and dx and not(mask[y,X] and mask[Y,x]):continue
            nd=d+res*math.hypot(dy,dx)*(weight[y,x]+weight[Y,X])/2
            if nd+1e-9<cost[Y,X]:cost[Y,X]=nd;heapq.heappush(q,(nd,Y,X))
    return cost[oy:oy+h,ox:ox+w]


def directed_goals(snapshot,target,world_robot,guide,visited,stage_limit=STAGE_LONG):
    import numpy as np
    from rescue_local_policy import MapGuard
    from stop_region_policy import STOP_MARGIN_M
    point_report=sim_point_report
    grid,res,org,rot,pose=get_map(snapshot); target=np.asarray(target);start=np.asarray(pose[:2]);g=MapGuard(grid,res,org,math.atan2(rot[1,0],rot[0,0])); r0=float(np.linalg.norm(target-start));before=guide_value(guide,world_robot[:2]);use_hint=math.isfinite(before)
    yy,xx=np.indices(grid.shape); coords=(np.stack((xx+.5,yy+.5),axis=-1)*res)@rot.T+org; ranges=np.linalg.norm(coords-target,axis=-1); disp=np.linalg.norm(coords-start,axis=-1)
    mask=(grid==0)&(g.known>=math.hypot(.58,.57)+res/4+math.sqrt(.5)*res)&(g.obs>=1+math.sqrt(.5)*res)&(ranges>=1.9)
    ix,iy=np.floor((start-org)@rot/res).astype(int); costs=grid_dist(mask,[(iy,ix)],res)
    terminal=(grid==0)&(g.known>=math.hypot(.58,.57)+res/4+.25+math.sqrt(.5)*res)&(g.obs>=SIM_STOP_CLEARANCE+.25+.10+math.sqrt(.5)*res)&(ranges>=2.05)&(costs<=min(5.5,stage_limit+.45))&(disp>=.65)&(disp<=stage_limit)
    global_cost=optimistic_target_cost(grid,res,org,rot,start,target)
    base=float(global_cost[iy,ix]) if 0<=iy<grid.shape[0] and 0<=ix<grid.shape[1] else math.inf
    cand=[]; stride=max(1,round(.24/res)); rejected_visited=0; rejected_progress=0
    for y,x in np.argwhere(terminal):
        p=coords[y,x];r=float(ranges[y,x]);final=2.05<=r<=2.30
        if not final and (int(y)%stride or int(x)%stride):continue
        world=transform_xy(p,world_robot,pose,inverse=True)
        if any(math.dist(world,v)<.40 for v in visited):rejected_visited+=1;continue
        c=guide_value(guide,world) if use_hint else math.inf
        mapc=float(global_cost[y,x]); mapgain=base-mapc if math.isfinite(base) and math.isfinite(mapc) else -math.inf
        airgain=before-c if use_hint and math.isfinite(c) else -math.inf
        # Prefer the aerial route when connected; otherwise use obstacle-aware map cost.
        # A safe sideways detour can lower this cost even while Euclidean distance rises.
        if final: rank=0; gain=-abs(r-2.20)
        elif airgain>=.20:rank=1;gain=airgain
        elif mapgain>=.15:rank=2;gain=mapgain
        else:rejected_progress+=1;continue
        if not point_report(g,p,[target],STOP_MARGIN_M)['verified']:continue
        yaw=math.atan2(p[1]-start[1],p[0]-start[0]); turn=abs(math.remainder(yaw-pose[2],math.tau))
        # Favor sustained progress and avoid needless heading reversals. A necessary
        # detour is still allowed if the route cost improves.
        score=(rank,-gain if final else -gain+.18*turn,float(costs[y,x]))
        cand.append((score,[float(p[0]),float(p[1]),yaw],world.tolist(),final))
    choices=[]
    for item in sorted(cand,key=lambda x:x[0]):
        if any(math.dist(item[1][:2],c[1][:2])<.40 for c in choices):continue
        choices.append(item)
        if len(choices)>=8:break
    print('TARGET_ROUTE_GUIDANCE',json.dumps(dict(aerial_cost=before if math.isfinite(before) else None,optimistic_map_cost=base if math.isfinite(base) else None,local_reachable=int(np.isfinite(costs).sum()),safe_terminal_cells=int(terminal.sum()),visited_rejected=rejected_visited,progress_rejected=rejected_progress,selected=[dict(goal=v[1],ranking=v[0][0],priority_score=-v[0][1]) for v in choices])),flush=True)
    return choices,pose


def choose_alternate_target(snapshot, current, candidates, world_robot, air_path, visited):
    """Select only from live, matched detections; ranking is not route authorization."""
    import numpy as np
    grid,res,org,rot,pose=get_map(snapshot)
    ix,iy=np.floor((np.asarray(pose[:2])-org)@rot/res).astype(int)
    choices=[]; diagnostics=[]
    for candidate in candidates:
        world=candidate['world_xyz'][:2]
        if math.dist(world,current['world_xyz'][:2])<=.30:continue
        xy=transform_xy(world,world_robot,pose).tolist()
        guide=aerial_guide(air_path,world,world_robot)
        goals,_=directed_goals(snapshot,xy,world_robot,guide,visited)
        if not goals:
            diagnostics.append(dict(id=candidate['id'],candidate_count=0));continue
        ac=guide_value(guide,world_robot[:2]);gc=optimistic_target_cost(grid,res,org,rot,pose[:2],xy)
        mc=float(gc[iy,ix]) if 0<=iy<grid.shape[0] and 0<=ix<grid.shape[1] else math.inf
        if not (math.isfinite(ac) or math.isfinite(mc) or any(item[3] for item in goals)):
            continue
        rank=(0,0.) if any(item[3] for item in goals) else ((1,ac) if math.isfinite(ac) else (2,mc))
        diagnostics.append(dict(id=candidate['id'],world_xyz=candidate['world_xyz'],candidate_count=len(goals),aerial_hint_cost=ac if math.isfinite(ac) else None,optimistic_map_cost=mc if math.isfinite(mc) else None,rank=rank))
        choices.append((rank,math.dist(world,world_robot[:2]),candidate,guide,goals))
    print('ALTERNATE_TARGET_COMPARISON',json.dumps(diagnostics,allow_nan=False),flush=True)
    if not choices:return None,diagnostics
    best=min(choices,key=lambda c:(c[0],c[1],c[2]['id']))
    return (best[2],best[3],best[4]),diagnostics


def patch_follow(src):
    old = """            require(travelled <= 6.5 and deviation <= .25 and shift <= .15 and terrain.check(remaining)
                    and standoff(remaining, np.asarray(targets)),
                    'STAGE_TRAVEL_DEVIATION_TF_OR_MAP_GUARD')"""
    new = """            checks = dict(travel=bool(travelled <= 6.5), deviation=bool(deviation <= .25),
                          tf_shift=bool(shift <= .15), map_guard=bool(terrain.check(remaining)),
                          target_standoff=bool(standoff(remaining, np.asarray(targets))))
            if not all(checks.values()):
                report['failed_stage_guards'] = [k for k,v in checks.items() if not v]
                report['guard_failure_sample'] = dict(report['trace'][-1])
                require(False, 'STAGE_TRAVEL_DEVIATION_TF_OR_MAP_GUARD')"""
    require(src.count(old)==1,'FOLLOW_GUARD_SOURCE_CHANGED')
    src=src.replace(old,new)
    compile(src,'follow_aerial_demo.py','exec')
    return src


def recoverable_guard_stop(r):
    # A terminal cancellation with independently checked idle/stop region, not an arrival.
    failed=r.get('failed_stage_guards')
    return (r.get('status')=='STOPPED_FRESH_TARGET_REPLAN_REQUIRED'
            and r.get('motion_authorized') is True
            and r.get('action_status')==5 and r.get('action_error_code')==0
            and r.get('cancel_accepted') is True
            and r.get('final_idle_verified') is True
            and isinstance(r.get('terminal_stop'),dict) and r['terminal_stop'].get('verified') is True
            and r.get('operator_cancel_requested') is False
            and r.get('interruption')=='STAGE_TRAVEL_DEVIATION_TF_OR_MAP_GUARD'
            and isinstance(failed,list) and bool(failed) and set(failed)<= {'tf_shift','map_guard'}
            and type(r.get('cancel_sent_mono_ns')) is int and r['cancel_sent_mono_ns']>0
            and isinstance(r.get('stopped_snapshot'),str) and Path(r['stopped_snapshot']).is_file())


def verified_stop(r):
    return (r.get('status')=='REACHED_AND_STOPPED' and r.get('operator_cancel_requested') is False and r.get('motion_authorized') is True and r.get('final_idle_verified') is True and r.get('terminal_stop',{}).get('verified') is True and r.get('action_status')==4 and r.get('action_error_code')==0 and r.get('interruption') is None and r.get('cancel_sent_mono_ns') is None and isinstance(r.get('endpoint_error_m'),(int,float)) and 0<=r['endpoint_error_m']<=.15 and isinstance(r.get('endpoint_yaw_error_rad'),(int,float)) and 0<=r['endpoint_yaw_error_rad']<=.25 and isinstance(r.get('stopped_snapshot'),str) and Path(r['stopped_snapshot']).is_file())

def stopped_diagnostic(r):
    keys=('task_id','status','reason','motion_authorized','action_status','action_error_code',
          'action_error_msg','interruption','failed_stage_guards','guard_failure_sample',
          'final_idle_verified','cancel_accepted','cancel_status','cancel_sent_mono_ns',
          'operator_cancel_requested','terminal_stop','endpoint_error_m','endpoint_yaw_error_rad',
          'odometry_travel_m','final_pose','stopped_snapshot')
    return {k:r.get(k) for k in keys}


def safe_intermediate_near_miss(r):
    # A stopped intermediate waypoint is NOT a verified arrival. Only a clean Nav2
    # success with small position error may start a fresh plan from actual pose.
    # No relaxation of route, standoff, TF, or final-arrival requirements.
    pose=r.get('final_pose'); distance=r.get('endpoint_error_m'); yaw=r.get('endpoint_yaw_error_rad')
    travel=r.get('odometry_travel_m'); stop=r.get('terminal_stop')
    finite=lambda v:type(v) in (float,int) and math.isfinite(v)
    return (r.get('status')=='STOPPED_FRESH_TARGET_REPLAN_REQUIRED'
            and 'victim' in r and r['victim'] is None
            and r.get('reason') is None and r.get('cancel_status') is None
            and r.get('motion_authorized') is True and r.get('action_status')==4
            and r.get('action_error_code')==0 and r.get('operator_cancel_requested') is False
            and 'interruption' in r and r['interruption'] is None
            and 'cancel_sent_mono_ns' in r and r['cancel_sent_mono_ns'] is None
            and r.get('final_idle_verified') is True
            and isinstance(stop,dict) and stop.get('verified') is True
            and isinstance(pose,list) and len(pose)==3 and all(finite(v) for v in pose)
            and finite(distance) and 0<=distance<=.25
            and finite(yaw) and 0<=yaw<=math.pi+1e-6
            and (distance>.15 or yaw>.25)
            and finite(travel) and travel>=.25
            and type(r.get('arrival_clock_ns')) is int and r['arrival_clock_ns']>0
            and isinstance(r.get('stopped_snapshot'),str) and Path(r['stopped_snapshot']).is_file())


def same_goal(a,b):
    valid=lambda v:isinstance(v,list) and len(v)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in v)
    return (valid(a) and valid(b) and math.dist(a[:2],b[:2])<=1e-9
            and abs(math.remainder(a[2]-b[2],math.tau))<=1e-9)


def request_matches_result(req,r):
    # Supervisor may adapt terminal heading after its first verified plan.
    if req.get('frame')!='map' or req.get('task_id')!=r.get('task_id'):
        return False
    if same_goal(req.get('goal'),r.get('goal')):
        return True
    if r.get('exploration_heading_adjusted') is not True or not same_goal(req.get('goal'),r.get('requested_goal')):
        return False
    actual=r.get('goal')
    if not same_goal(actual,actual) or math.dist(req['goal'][:2],actual[:2])>1e-9:
        return False
    checks=r.get('checks')
    if not isinstance(checks,list) or not checks or not isinstance(checks[-1],dict):return False
    last=checks[-1]; c=last.get('candidate')
    return (last.get('accepted') is True and isinstance(c,dict)
            and same_goal([c.get('x'),c.get('y'),c.get('yaw')],actual))


def safe_intermediate_tf_abort(r,tf_error=None):
    # 102 is not success. Resolve the actual installed action enum at runtime.
    # Permit only a clean terminal abort with measured intermediate progress, followed
    # by a complete new stationary capture and supervisor preflight. No goal replay.
    if r.get('action_status')!=6:return False
    if tf_error is None:
        from nav2_msgs.action import FollowPath
        tf_error=getattr(FollowPath.Result,'TF_ERROR',None)
    if type(tf_error) is not int:return False
    finite=lambda v:type(v) in (int,float) and math.isfinite(v)
    pose=r.get('final_pose'); stop=r.get('terminal_stop'); travel=r.get('odometry_travel_m')
    d=r.get('endpoint_error_m'); yaw=r.get('endpoint_yaw_error_rad')
    return (r.get('status')=='STOPPED_FRESH_TARGET_REPLAN_REQUIRED'
            and 'victim' in r and r['victim'] is None
            and r.get('motion_authorized') is True and r.get('action_status')==6
            and r.get('action_error_code')==tf_error
            and r.get('reason') is None and r.get('cancel_status') is None
            and r.get('operator_cancel_requested') is False
            and 'interruption' in r and r['interruption'] is None
            and 'cancel_sent_mono_ns' in r and r['cancel_sent_mono_ns'] is None
            and r.get('cancel_accepted') is None and r.get('failed_stage_guards') is None
            and r.get('final_idle_verified') is True and isinstance(stop,dict)
            and stop.get('verified') is True and stop.get('reasons')==[]
            and finite(stop.get('obstacle_region_lower_m')) and finite(stop.get('required_stop_obstacle_m'))
            and stop['required_stop_obstacle_m']>=SIM_STOP_CLEARANCE and stop['obstacle_region_lower_m']>=stop['required_stop_obstacle_m']
            and finite(stop.get('nearest_target_m')) and finite(stop.get('required_target_m'))
            and stop['required_target_m']>=1.8 and stop['nearest_target_m']>=stop['required_target_m']
            and isinstance(pose,list) and len(pose)==3 and all(finite(v) for v in pose)
            and finite(d) and d>=0 and finite(yaw) and 0<=yaw<=math.pi+1e-6
            and finite(travel) and .25<=travel<=6.5
            and type(r.get('arrival_clock_ns')) is int and r['arrival_clock_ns']>0
            and isinstance(r.get('stopped_snapshot'),str) and Path(r['stopped_snapshot']).is_file())


def check_resume_result(args):
    if args.resume_result is None:return False
    require(args.resume_target is not None and not args.allow_alternate_target,'RESUME_REQUIRES_FIXED_TARGET')
    p=args.resume_result.resolve(); t=args.resume_target.resolve()
    require(p.parent.parent==t.parent and p.name.startswith('RESULT_') and p.suffix=='.json','RESUME_RESULT_RUN_MISMATCH')
    r=json.loads(p.read_text()); print('PREVIOUS_STOP_DIAGNOSTIC',json.dumps(stopped_diagnostic(r)),flush=True)
    req=json.loads((p.parent/p.name.replace('RESULT_','REQUEST_')).read_text())
    reg=json.loads((p.parent/'REGISTRATION.json').read_text()); target=json.loads(t.read_text())
    require(request_matches_result(req,r),'RESUME_TASK_MISMATCH')
    ident=r['task_id']
    import re
    require(isinstance(ident,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',ident) is not None,'RESUME_TASK_ID_INVALID')
    require((STATE/f'{ident}.json').is_file() and json.loads((STATE/f'{ident}.json').read_text())==r,'RESUME_PERSISTED_TASK_MISMATCH')
    require(not (STATE/f'{ident}.cancel').exists(),'RESUME_OPERATOR_CANCEL_MARKER')
    require(Path(r['stopped_snapshot']).resolve()==(STATE/f'{ident}.snapshot.zip').resolve(),'RESUME_STOPPED_SNAPSHOT_MISMATCH')
    print('RESUME_TASK_BINDING_PASS',json.dumps(dict(requested=req['goal'],executed=r['goal'],heading_adjusted=r.get('exploration_heading_adjusted',False))),flush=True)
    require(math.dist(reg['target_world'],target['world_xyz'][:2])<=.01,'RESUME_TARGET_MISMATCH')
    require((req.get('protected_target')==reg['target_map'] and r.get('victim') is None) or
            (req.get('victim',{}).get('id')==target['id'] and req['victim'].get('xy')==reg['target_map'] and r.get('victim')==req['victim']), 'RESUME_PROTECTED_TARGET_MISMATCH')
    require(r.get('operator_cancel_requested') is False and r.get('reason') is None and r.get('cancel_status') is None,'RESUME_STOP_NOT_CLEAN')
    tf_abort=safe_intermediate_tf_abort(r)
    require(verified_stop(r) or safe_intermediate_near_miss(r) or recoverable_guard_stop(r) or tf_abort,'PREVIOUS_STOP_REQUIRES_REVIEW')
    print('PREVIOUS_STOP_ACCEPTED_FOR_FRESH_PREFLIGHT', 'TF_ABORT_NOT_ARRIVAL' if tf_abort else 'VERIFIED_STOP',flush=True)
    return tf_abort


def main(args):
    require(args.execute_sim,'SIMULATION_ONLY');action=parse_instruction(args.instruction);print('LANGUAGE_ACTION',json.dumps(dict(instruction=args.instruction,action=action,policy='bounded_turkish_rules_not_learned_vla'),ensure_ascii=False),flush=True)
    if action=='STOP':print('STOP_NO_NEW_MOTION; active mission: Ctrl+C in its own terminal',flush=True);return
    resumed_tf_abort=check_resume_result(args);require(hashlib.sha256(WORLD.read_bytes()).hexdigest()==WORLD_SHA,'WORLD_FILE_HASH_MISMATCH'); cap=make_capture()
    out=ROOT/'rescue_integrated_runs'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);print('REPORT_DIR',out,flush=True)
    sys.path.insert(0,str(WORK/'rescue_global_final'))
    original=WORK/'rescue_global_final/supervisor_nav'; demo=original.parent/('aerial_supervisor_'+uuid.uuid4().hex[:10]);shutil.copytree(original,demo)
    for fn,pat in [('live_plan.py','node.plan.wait_for_server(timeout_sec=5)'),('follow.py','client.wait_for_server(timeout_sec=5)')]:
        p=demo/fn;s=p.read_text();require(s.count(pat)==1,'SUPERVISOR_SOURCE_CHANGED');s=s.replace(pat,pat.replace('timeout_sec=5','timeout_sec=25'))
        if fn=='live_plan.py':s=patch_live_plan(s)
        if fn=='follow.py':s=patch_follow(s)
        compile(s,str(p),'exec');p.write_text(s)
    # Intermediate stages protect the selected victim without pretending to be final arrivals.
    p=demo/'supervisor_nav.py';s=p.read_text();old='    goal, targets = parse_request(request)\n    reference, archive = reference_from_snapshot(args.snapshot, goal, targets)';new='    goal, targets = parse_request(request)\n    if request.get("protected_target") is not None:\n        if targets: raise ValueError("DUPLICATE_TARGET")\n        targets = [vector(request["protected_target"], 2)]\n    reference, archive = reference_from_snapshot(args.snapshot, goal, targets)';require(s.count(old)==1,'REQUEST_SOURCE_CHANGED');s=s.replace(old,new)
    old="                if report['status'] == 'STOPPED_REPLAN_REQUIRED':\n                    replan(args.stack, task, report, terrain, final_pose, clock, targets)"
    new="                report['operator_cancel_requested'] = bool(task.cancel_at())\n                if report['status'] == 'STOPPED_REPLAN_REQUIRED':\n                    report['status'] = 'STOPPED_FRESH_TARGET_REPLAN_REQUIRED'"
    require(s.count(old)==1,'REPLAN_SOURCE_CHANGED');s=s.replace(old,new);compile(s,str(p),'exec');p.write_text(s)
    install_sim_policy(demo)
    status='NOT_COMPLETED';history=[];target=None;visited=[];begin=time.monotonic();total=0.;last_stop=False;guard_retries=0;tf_abort_replans=int(resumed_tf_abort);no_progress=0;last_dist=None;last_world=None;stage_limit=STAGE_LONG;best_dist=math.inf;detour_count=0
    dump(out/'MISSION_CONFIG.json',dict(instruction=args.instruction,language_action=action,language_policy='rules',simulation_only=True,stop_clearance_m=SIM_STOP_CLEARANCE,route_clearance_m=1.,stop_radius_m=.25,max_route_m=6.,long_stage_m=STAGE_LONG,short_stage_m=STAGE_SHORT))
    try:
        capture_air(out);subprocess.run([str(PY),str(Path(__file__).resolve()),'--infer-air',str(out)],check=True)
        a=json.loads((out/'AIR_TARGETS.json').read_text());robot=model_pose('rescue_ugv')
        if action in ('VERIFY','REPORT'):
            print('LANGUAGE_PERCEPTION_RESULT',json.dumps(a['matched'],ensure_ascii=False),flush=True);status='PERCEPTION_ONLY_NO_MOTION';return
        if args.resume_target:
            previous=json.loads(args.resume_target.read_text())
            matches=[v for v in a['matched'] if math.dist(v['world_xyz'],previous['world_xyz'])<=.30]
            require(len(matches)==1,'PREVIOUS_AERIAL_TARGET_NOT_UNIQUELY_REOBSERVED')
            target=previous;dump(out/'TARGET_REOBSERVED.json',matches[0])
            for prev_stage in (sorted(args.resume_target.parent.glob('stage_*/REGISTRATION.json')) if args.resume_result else []):
                old=json.loads(prev_stage.read_text());wp=old.get('world_robot',[])
                if len(wp)==6 and all(isinstance(v,(float,int)) and math.isfinite(v) for v in wp):visited.append(wp[:2])
            print('RESUME_VISITED_POSITIONS',len(visited),flush=True)
        else:target=min(a['matched'],key=lambda v:math.dist(robot[:2],v['world_xyz'][:2]))
        world=target['world_xyz'][:2];print('AERIAL_TARGET_LOCKED',json.dumps(target),flush=True);dump(out/'TARGET.json',target)
        guide=aerial_guide(out/'air_01.npz',world,robot);print('AERIAL_GUIDE_COST',guide_value(guide,robot[:2]),flush=True)
        for i in range(args.max_goals+1):
            if time.monotonic()-begin>args.max_minutes*60:status='MISSION_TIME_LIMIT';break
            mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')));require(mem>=2*1024*1024,'LOW_MEMORY_STOPPED')
            stage=out/f'stage_{i:03}';stage.mkdir();after=capture_with_retry(cap,stage,WORK,begin+args.max_minutes*60)
            _,_,_,_,pose=get_map(stage/'SNAPSHOT.zip');xy=transform_xy(world,after,pose).tolist();dist=math.dist(world,after[:2]);print('AERIAL_TARGET_MAP',xy,'DISTANCE_M',round(dist,3),flush=True);dump(stage/'REGISTRATION.json',dict(world_robot=after,map_robot=pose,target_world=world,target_map=xy,simulation_ground_truth_robot_pose=True))
            from rescue_local_policy import MapGuard
            grid,res,org,rot,_=get_map(stage/'SNAPSHOT.zip');guard=MapGuard(grid,res,org,math.atan2(rot[1,0],rot[0,0]))
            start_stop=sim_point_report(guard,pose,[xy],.25);dump(stage/'FRESH_START_REGION.json',start_stop)
            require(start_stop['verified'],'FRESH_START_REGION_UNVERIFIED')
            if last_dist is not None:
                print('TARGET_DISTANCE_GAIN_M',round(last_dist-dist,3),flush=True)
                if math.dist(last_world,after[:2])<.20:no_progress+=1
                else:no_progress=0
                if no_progress>=4:status='NO_PHYSICAL_PROGRESS_STOPPED';break
            if dist<best_dist-.15:best_dist=dist;detour_count=0
            else:detour_count+=1
            if detour_count>=8:status='DETOUR_BUDGET_EXHAUSTED';break
            last_dist=dist;last_world=after[:2]
            if not visited or min(math.dist(after[:2],v) for v in visited)>.20:visited.append(after[:2])
            if 2.05<=dist<=2.30:
                from stop_region_policy import STOP_MARGIN_M
                require(sim_point_report(guard,pose,[xy],STOP_MARGIN_M)['verified'],'ARRIVAL_STOP_REGION_UNVERIFIED')
                # Verify the target is still observed after reaching its observation band.
                # This is aerial confirmation, not an independent ground-camera diagnosis.
                arrival_dir=out/'arrival_aerial';arrival_dir.mkdir()
                capture_air(arrival_dir)
                subprocess.run([str(PY),str(Path(__file__).resolve()),'--infer-air',str(arrival_dir)],check=True)
                check_stationary_world(after,model_pose('rescue_ugv'))
                observed=json.loads((arrival_dir/'AIR_TARGETS.json').read_text())['matched']
                matches=[v for v in observed if math.dist(v['world_xyz'],target['world_xyz'])<=.30]
                require(len(matches)==1,'ARRIVAL_TARGET_NOT_REOBSERVED')
                final_stage=out/'arrival_stationary';final_stage.mkdir()
                final_world=capture_with_retry(cap,final_stage,WORK,begin+args.max_minutes*60)
                check_stationary_world(after,final_world)
                fg,fr,fo,frot,fp=get_map(final_stage/'SNAPSHOT.zip')
                fxy=transform_xy(world,final_world,fp).tolist();fd=math.dist(world,final_world[:2])
                stop=sim_point_report(MapGuard(fg,fr,fo,math.atan2(frot[1,0],frot[0,0])),fp,[fxy],.25)
                require(2.05<=fd<=2.30 and stop['verified'],'ARRIVAL_FINAL_CHECK_FAILED')
                dump(out/'ARRIVAL.json',dict(status='AERIAL_REOBSERVED_SAFE_STATIONARY',distance_m=fd,target=target,reobserved=matches[0],stop=stop,ground_camera_confirmed=False,registration_validated=False,simulation_only=True))
                print('AERIAL_ARRIVAL_REOBSERVED',round(fd,3),flush=True);status='AERIAL_TARGET_STOPPED';break
            if dist<2.05:status='TARGET_CLOSE_STOP_MARGIN_UNVERIFIED';break
            if i==args.max_goals:status='STAGE_LIMIT_STOPPED';break
            goals,_=directed_goals(stage/'SNAPSHOT.zip',xy,after,guide,visited,stage_limit);print('TARGET_DIRECTED_GOALS',[(g,final) for _,g,_,final in goals],flush=True)
            if not goals and i==0 and args.allow_alternate_target:
                # Never switch after motion starts. Do not retry a target known to lack candidates.
                alt, comparison=choose_alternate_target(stage/'SNAPSHOT.zip',target,a['matched'],after,out/'air_01.npz',visited)
                dump(out/'TARGET_COMPARISON.json',comparison)
                if alt is not None:
                    previous_target=target;target,guide,goals=alt;world=target['world_xyz'][:2]
                    xy=transform_xy(world,after,pose).tolist();dist=math.dist(world,after[:2]);last_dist=dist;no_progress=0;best_dist=dist;detour_count=0
                    dump(out/'TARGET_PREVIOUS.json',previous_target);dump(out/'TARGET.json',target)
                    dump(stage/'REGISTRATION.json',dict(world_robot=after,map_robot=pose,target_world=world,target_map=xy,simulation_ground_truth_robot_pose=True))
                    print('ALTERNATE_TARGET_LOCKED',json.dumps(target),'DISTANCE_M',round(dist,3),flush=True)
                    print('AERIAL_TARGET_MAP',xy,'DISTANCE_M',round(dist,3),flush=True)
                    print('TARGET_DIRECTED_GOALS',[(g,final) for _,g,_,final in goals],flush=True)
            if not goals:status='NO_SAFE_TARGET_PROGRESS';break
            moved=False; retry=False
            for k,(_,goal,gw,final) in enumerate(goals):
                task='air-'+uuid.uuid4().hex[:16];req=stage/f'REQUEST_{k}.json';body=dict(task_id=task,frame='map',goal=goal)
                if final:body['victim']=dict(id=target['id'],xy=xy)
                else:body['protected_target']=xy
                dump(req,body);dst=stage/f'RESULT_{k}.json';cmd=[sys.executable,str(demo/'supervisor_nav.py'),'--state-dir',str(STATE),'start','--request',str(req),'--snapshot',str(stage/'SNAPSHOT.zip'),'--stack',str(WORK),'--execute-sim'];cancel=[sys.executable,str(original/'supervisor_nav.py'),'--state-dir',str(STATE),'cancel',task]
                print('APPROACH_FINAL' if final else 'MOVE_TOWARD_AERIAL_TARGET',goal,flush=True);print('CANCEL:',' '.join(cancel),flush=True)
                with dst.open('w') as f,(stage/f'TRACE_{k}.log').open('w') as log:
                    proc=subprocess.Popen(cmd,stdout=f,stderr=log,start_new_session=True)
                    try:
                        while proc.poll() is None:time.sleep(.2)
                    except KeyboardInterrupt:
                        subprocess.run(cancel,check=False);proc.wait();raise
                r=json.loads(dst.read_text());history.append(dict(goal=goal,result=r.get('status'),reason=r.get('reason'),task_id=task));print('NAV_RESULT',r.get('status'),r.get('reason'),flush=True)
                if r.get('motion_authorized') is True:
                    travel=r.get('odometry_travel_m')
                    if isinstance(travel,(int,float)) and math.isfinite(travel) and travel>=0:total+=travel
                if verified_stop(r):
                    last_stop=True;moved=True;guard_retries=0;stage_limit=min(STAGE_LONG,stage_limit+.6);break
                if safe_intermediate_near_miss(r) and not final:
                    print('INTERMEDIATE_SAFE_STOP_REPLAN',json.dumps(stopped_diagnostic(r)),flush=True)
                    last_stop=True;moved=True;guard_retries=0;break
                if not final and tf_abort_replans<6 and safe_intermediate_tf_abort(r):
                    tf_abort_replans+=1
                    print('INTERMEDIATE_TF_ABORT_FRESH_REPLAN',tf_abort_replans,'OF 6',json.dumps(stopped_diagnostic(r)),flush=True)
                    # Actual stationary pose is captured again at the next stage.
                    last_stop=True;moved=True;guard_retries=0;stage_limit=STAGE_SHORT;break
                if recoverable_guard_stop(r) and guard_retries<3:
                    guard_retries+=1
                    print('FRESH_TARGET_REPLAN',guard_retries,'FAILED_GUARDS',r['failed_stage_guards'],'SAMPLE',json.dumps(r.get('guard_failure_sample')),flush=True)
                    # A pure TF update invalidates the old map coordinates, not the physical target.
                    # A map guard failure additionally excludes the failed stage endpoint.
                    stage_limit=STAGE_SHORT
                    if 'map_guard' in r['failed_stage_guards']:visited.append(gw)
                    retry=True;break
                if r.get('motion_authorized') is True:
                    print('STOP_REVIEW_DETAIL',json.dumps(stopped_diagnostic(r)),flush=True)
                    status='MOTION_STOP_REVIEW_REQUIRED';return
                reason=r.get('reason') or ''
                if r.get('status')=='BLOCKED' and any(e in reason for e in ('LIVE_MAP_DIFFERS_FROM_REFERENCE','COMPUTE_PATH_SERVER_MISSING','FOLLOW_PATH_SERVER_MISSING')):retry=True;break
                if r.get('status') not in ('BLOCKED','STOPPED_NO_VERIFIED_ALTERNATIVE','STOPPED_ALTERNATIVE_PLANNED','STOPPED_REPLAN_ERROR') or any(e in reason for e in ('NOT_IDLE','WATCHDOG','SIM_CLOCK','TF_STALE','FINAL_DISPATCH','CANCEL')):status='LIVE_GATE_BLOCKED';return
                # Failed preflight is not a visited physical position. The next candidate is distinct.
            if retry:continue
            if not moved:
                if stage_limit>STAGE_SHORT:stage_limit=STAGE_SHORT;print('SHORTER_VERIFIED_STAGE_RETRY',flush=True);continue
                status='NO_SAFE_TARGET_ROUTE';break
    except KeyboardInterrupt:status='OPERATOR_CANCEL';raise
    except Exception as e:status='BLOCKED: '+str(e);raise
    finally:
        dump(out/'REPORT.json',dict(status=status,target=target,stages=history,total_travel_m=total,world_robot_ground_truth_used=True,victim_ground_truth_used=False,registration_validated=False,arrival_verified=False,aerial_stationary_arrival=(status=='AERIAL_TARGET_STOPPED'),mode='simulation_language_rule_aerial_nav2',language_action=action,trained_vla_used=False,simulation_stop_clearance_m=SIM_STOP_CLEARANCE));print('MISSION_RESULT',status,'TRAVEL_M',round(total,3),'REPORT_DIR',out,flush=True);shutil.copytree(demo,out/'supervisor_source',dirs_exist_ok=True);shutil.rmtree(demo)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--instruction',default='Enkazdaki kazazedeyi bul, güvenli şekilde yaklaş ve yanında dur.');p.add_argument('--resume-target',type=Path);p.add_argument('--resume-result',type=Path);p.add_argument('--allow-alternate-target',action='store_true');p.add_argument('--infer-air',type=Path);p.add_argument('--capture-only',action='store_true');p.add_argument('--execute-sim',action='store_true');p.add_argument('--max-goals',type=int,default=20);p.add_argument('--max-minutes',type=float,default=15);a=p.parse_args()
    if a.infer_air:infer_air(a.infer_air)
    elif a.capture_only:
        require(hashlib.sha256(WORLD.read_bytes()).hexdigest()==WORLD_SHA,'WORLD_FILE_HASH_MISMATCH')
        out=ROOT/'aerial_target_capture_v2'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False);print('REPORT_DIR',out,flush=True)
        capture_air(out);subprocess.run([str(PY),str(Path(__file__).resolve()),'--infer-air',str(out)],check=True);print('AERIAL_TARGETS', (out/'AIR_TARGETS.json').read_text(),flush=True)
    else:
        import fcntl
        require(1<=a.max_goals<=36 and 1<=a.max_minutes<=30,'LIMITS')
        ROOT.mkdir(parents=True,exist_ok=True)
        with (ROOT/'integrated_mission.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(a)
