#!/usr/bin/env python3
"""One alternate bounded simulation exploration goal, V4 + V2 thermal review evidence, no direct motor publishing.
Reuses existing SearchNode, FrontierPlanner, preflight_path and the existing safety chain.
Default is route preflight only; --execute-sim permits one Nav2 goal, never an approach.
"""
import argparse, hashlib, importlib.util, json, math, os, sys, threading, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

SOURCE_SEARCH_SHA256 = 'a02ae354cb74690739786b17582fbc97507d8dade3cde21065eb32e7af805dde'
INSTRUCTION = "Güvenli bölgeyi keşfet."
ROOT = Path.home() / 'fusion_v3_dev'
UGV = Path.home() / 'rescue_ugv'
DELIVERY = ROOT / 'arzu_v4_delivery/Arzu_V4_Teslim'
MODEL = DELIVERY / 'models/v4_kara_320.onnx'
EXPECTED = '97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5'
TOPICS = {'rgb':'/rescue_ugv/camera','thermal':'/rescue_ugv/thermal','depth':'/rescue_ugv/depth'}

V2_RUNTIME = ROOT / 'runtime_shadow/ARZU_PERCEPTION_RUNTIME_V2'
V2_HASHES = {'perception_runtime.py': '2bb984976bb5c9aaac131abd67b4250027db799f69cabedeeaa56b21884ded76', 'config.json': 'a3a2c7ba6f0875e1e452774686c5e7d837844f765b4ee429f41b1e390270e987', 'npcompat.py': '5568ccbde310b91f6108594124b56634e259bda1be8c4f9a40d42ead7a518bde', 'edge_pipeline.py': '3b7f25067e738904039519a1b62dfbcc98323e14dee5369d1717b180b33bc6ac'}
SOURCE_CAPTURE_V1_SHA256 = '2db76e1b76ee76ef69827aa0de4eb9284f247802342c54a55c6786ba86cfcb9c'
RAM_MIN_MIB = 2048


def load_hypothesis_channel(runtime_dir=V2_RUNTIME):
    runtime_dir=Path(runtime_dir).resolve()
    for name,expected in V2_HASHES.items():
        if hashlib.sha256((runtime_dir/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('RUNTIME_V2_HASH_MISMATCH '+name)
    # Load the delivered module, not a separately tuned implementation.
    sys.path.insert(0,str(runtime_dir))
    try:
        import perception_runtime as rt
        if Path(rt.__file__).resolve()!=runtime_dir/'perception_runtime.py':
            raise RuntimeError('RUNTIME_V2_IMPORT_MISMATCH')
        cfg=json.loads((runtime_dir/'config.json').read_text())['ground']['thermal_hypothesis']
    finally:
        sys.path.remove(str(runtime_dir))
    return lambda th,d: rt.ground_thermal_hypotheses(th,d,cfg)


def review_trigger(row):
    return bool(row['thermal_boxes'] or any(h['status']=='THERMAL_DEPTH_HYPOTHESIS'
                for h in row.get('thermal_hypotheses',[])))


def independent_candidate(c,pose):
    x,y=float(c['x']),float(c['y'])
    h=math.atan2(y-pose[1],x-pose[0])
    diff=abs(math.atan2(math.sin(h-(-1.2104)),math.cos(h-(-1.2104))))
    return (math.hypot(x-1.331,y+3.531)>=1.5 and diff>=math.radians(45)
            and float(c['clearance_threshold_m'])>=.85)


def v2_selftest(hyp):
    th=np.full((240,320),29315,np.uint16);d=np.ones(th.shape,np.float32)
    assert not review_trigger({'thermal_boxes':[],'thermal_hypotheses':hyp(th,d)})
    th[30:33,40:44]=30800
    hs=hyp(th,d)
    assert len(hs)==1 and hs[0]['status']=='THERMAL_DEPTH_HYPOTHESIS' and hs[0]['valid_depth_pixels']==12
    assert review_trigger({'thermal_boxes':[],'thermal_hypotheses':hs})
    assert all(hs[0][k] is False for k in ('semantic_confirmed','registration_validated','motion_authorized'))
    d[30:33,40:44]=np.nan
    assert not review_trigger({'thermal_boxes':[],'thermal_hypotheses':hyp(th,d)})
    assert review_trigger({'thermal_boxes':[{}]})
    assert not independent_candidate({'x':1.331,'y':-3.531,'clearance_threshold_m':.85},(0,0,0))
    assert independent_candidate({'x':2.,'y':2.,'clearance_threshold_m':.85},(0,0,0))
    assert not independent_candidate({'x':2.,'y':2.,'clearance_threshold_m':.70},(0,0,0))
    print('EXPERT_V2_SELFTEST_OK 9',flush=True)


def decode(msg, kind):
    enc = msg.encoding.lower()
    if kind == 'rgb':
        bands = {'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4}.get(enc)
        if bands is None:
            raise ValueError('Unsupported RGB encoding: '+enc)
        dtype = np.dtype('u1')
    else:
        expected = ('16uc1','mono16') if kind == 'thermal' else ('32fc1',)
        if enc not in expected:
            raise ValueError('Unsupported '+kind+' encoding: '+enc)
        bands = 1
        dtype = np.dtype(('>' if msg.is_bigendian else '<') + ('u2' if kind=='thermal' else 'f4'))
    width, height = int(msg.width), int(msg.height)
    rowbytes = width * bands * dtype.itemsize
    if (height,width)!=(240,320) or msg.step < rowbytes or len(msg.data)<msg.step*height:
        raise ValueError(f'Invalid {kind} layout {width}x{height}, step={msg.step}')
    raw = np.frombuffer(msg.data, dtype=np.uint8, count=msg.step*height).reshape(height,msg.step)
    arr = np.ascontiguousarray(raw[:,:rowbytes]).view(dtype)
    if kind=='rgb':
        arr=arr.reshape(height,width,bands)[:,:,:3]
        if enc.startswith('bg'): arr=arr[:,:,::-1]
        return np.ascontiguousarray(arr)
    return arr.reshape(height,width).astype(np.uint16 if kind=='thermal' else np.float32,copy=True)

def thermal_candidates(boxes, evidence):
    if len(boxes) != len(evidence['candidates']):
        raise ValueError('invalid box/evidence count')
    return [b for b,r in zip(boxes,evidence['candidates'])
            if r['warm_pixels_in_box'] >= 12 and r['warm_box_fraction'] >= .03]


def available_mib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])/1024
    raise RuntimeError('MemAvailable unavailable')


def selftest():
    b=[{'xyxy':[10,10,30,30],'confidence':.9}]
    assert thermal_candidates(b,{'candidates':[{'warm_pixels_in_box':12,'warm_box_fraction':.03,'status':'LOCAL_DEPTH_DISCONTINUITY'}]})==b
    assert not thermal_candidates(b,{'candidates':[{'warm_pixels_in_box':11,'warm_box_fraction':.99}]})
    assert not thermal_candidates(b,{'candidates':[{'warm_pixels_in_box':20,'warm_box_fraction':.02}]})
    try: thermal_candidates(b,{'candidates':[]})
    except ValueError: pass
    else: raise AssertionError('missing evidence accepted')
    print('SEARCH_ONCE_SELFTEST_OK 4',flush=True)


class Sync:
    def __init__(self,node,model,evidence_fn,out,hypothesis_fn):
        from sensor_msgs.msg import Image as RosImage
        from rclpy.qos import qos_profile_sensor_data
        self.node=node;self.model=model;self.evidence_fn=evidence_fn;self.out=out;self.hypothesis_fn=hypothesis_fn
        self.lock=threading.Lock();self.buffers={k:OrderedDict() for k in TOPICS}
        self.last_ns=0;self.last_good=0.;self.rows=[]
        self.latest_raw=None;self.evidence_frames={}
        self.subs=[node.create_subscription(RosImage,t,lambda m,k=k:self.receive(k,m),qos_profile_sensor_data) for k,t in TOPICS.items()]
    def receive(self,k,m):
        ns=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        if ns<=0:return
        with self.lock:
            self.buffers[k][ns]=(time.monotonic(),m)
            while len(self.buffers[k])>12:self.buffers[k].popitem(last=False)
    def sample(self):
        with self.lock:
            common=set.intersection(*(set(b) for b in self.buffers.values()))
            if not common:return None
            ns=max(common)
            if ns<=self.last_ns:return None
            group=[self.buffers[k][ns] for k in TOPICS]
        now=time.monotonic(); sim=self.node.get_clock().now().nanoseconds
        if any(now-t>1.7 for t,_ in group) or not 0<=sim-ns<=1_700_000_000:return None
        rgb,th,d=[decode(m,k) for k,(_,m) in zip(TOPICS,group)]
        im=Image.fromarray(rgb); start=time.perf_counter(); boxes=self.model(im,.50,.45)
        ev=self.evidence_fn(d,th,boxes); accepted=thermal_candidates(boxes,ev)
        hyps=self.hypothesis_fn(th,d)
        if time.monotonic()-min(t for t,_ in group)>1.7:return None
        row={'stamp_ns':ns,'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'rgb_boxes':boxes,'thermal_boxes':accepted,'thermal_hypotheses':hyps,'depth_evidence':ev,'compute_ms':(time.perf_counter()-start)*1000,'motion_authorized_by_perception':False}
        self.last_ns=ns; self.last_good=time.monotonic();self.rows.append(row)
        self.latest_raw=(row, {'rgb':rgb,'thermal':th,'depth':d}, {
            k:{'stamp_ns':ns,'frame_id':m.header.frame_id,'encoding':m.encoding,
               'width':int(m.width),'height':int(m.height),'step':int(m.step)}
            for k,(_,m) in zip(TOPICS,group)})
        if len(self.rows)==1 or boxes:
            im.save(self.out/f'rgb_{ns}.png');draw=ImageDraw.Draw(im)
            for b in boxes:draw.rectangle(b['xyxy'],outline='lime' if b in accepted else 'orange',width=2)
            im.save(self.out/f'overlay_{ns}.png')
        print('LIVE_V4',json.dumps({'stamp_ns':ns,'rgb':len(boxes),'thermal':len(accepted),'hypotheses':sum(h['status']=='THERMAL_DEPTH_HYPOTHESIS' for h in hyps),'depth_status':ev['status'],'ms':round(row['compute_ms'],2)},allow_nan=False),flush=True)
        return row


    def mark(self, role, row):
        # Keep selected raw NPZ arrays in RAM; original RGB diagnostic PNGs may be written.
        if self.latest_raw is None or self.latest_raw[0] is not row:
            raise RuntimeError('CAPTURE_ROW_MISMATCH')
        rawrow,arrays,metadata=self.latest_raw
        self.evidence_frames[role]=(rawrow,arrays,metadata)

    def save_evidence(self, report):
        return save_frames(self.out,self.evidence_frames,report)


def save_frames(out, frames, report):
    records=[]
    for role,(row,arrays,metadata) in frames.items():
        name=f"{role}_{row['stamp_ns']}.npz"
        path=out/name
        np.savez_compressed(path,**arrays)
        records.append({'role':role,'file':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'stamp_ns':row['stamp_ns'],'modalities':metadata,
                        'rgb_sha256':row['rgb_sha256'], 'rgb_boxes':row['rgb_boxes'],
                        'thermal_boxes':row['thermal_boxes'],'thermal_hypotheses':row.get('thermal_hypotheses',[]),'depth_evidence':row['depth_evidence']})
    pre=next((r for r in records if r['role']=='pre_explore'),None)
    start=report.get('goal_request_stamp_ns')
    stop_verified=report.get('odometry_stopped_verified') is True
    eligible=bool(pre and start is not None and 0<=start-pre['stamp_ns']<=600_000_000
                  and report.get('status')=='NAV2_SUCCEEDED' and report.get('final_action_status')==4
                  and report.get('cancel_terminal_verified') is True and stop_verified
                  and report.get('execute_sim') is True and not review_trigger(pre))
    candidate={'proposed_training_label':'EXPLORE','source':'successful_scripted_teacher',
               'frame':pre['file'],'requires_review':True,'approved_for_training':False} if eligible else None
    outreport={'status':'EXPERT_CAPTURE_COMPLETE','source_search_sha256':SOURCE_SEARCH_SHA256,
               'instruction_tr':INSTRUCTION,'frames':records,'navigation_status':report.get('status'),
               'source_capture_v1_sha256':SOURCE_CAPTURE_V1_SHA256,'thermal_channel_source_hashes':V2_HASHES,
               'candidate_review_observations':[r['file'] for r in records if review_trigger(r)],
               'goal_request_stamp_ns':start,'goal':report.get('goal'),
               'odometry_stopped_verified':stop_verified,'final_action_status':report.get('final_action_status'),
               'cancel_terminal_verified':report.get('cancel_terminal_verified'),
               'explore_review_candidate':candidate,'approved_training_samples':0,
               'motion_authorized_by_capture':False,'registration_validated':False,
               'limitations':['exact image triplet stamps; LiDAR and odom raw arrays not captured',
                              'only bounded exploration teacher; no APPROACH/REPORT execution',
                              'candidate and periodic frames are observations, not VERIFY or STOP expert labels',
                              'Arzu V2 independent thermal channel only; original V4 RGB path retained',
                              'review required; no independent scene or split assigned']}
    (out/'EXPERT_CAPTURE.json').write_text(json.dumps(outreport,indent=2,allow_nan=False)+'\n')
    return outreport


def capture_selftest():
    import tempfile
    row={'stamp_ns':1000000000,'rgb_sha256':'test','rgb_boxes':[],'thermal_boxes':[],'depth_evidence':{}}
    arrays={'rgb':np.zeros((240,320,3),np.uint8),'thermal':np.full((240,320),30000,np.uint16),'depth':np.ones((240,320),np.float32)}
    report={'status':'NAV2_SUCCEEDED','final_action_status':4,'cancel_terminal_verified':True,
            'odometry_stopped_verified':True,'goal_request_stamp_ns':1100000000,'execute_sim':True}
    with tempfile.TemporaryDirectory() as d:
        p=Path(d); r=save_frames(p,{'pre_explore':(row,arrays,{})},report)
        assert r['explore_review_candidate'] and r['approved_training_samples']==0
        with np.load(p/r['frames'][0]['file'],allow_pickle=False) as f:
            assert all(np.array_equal(f[k],v) for k,v in arrays.items())
        for k,v in [('status','CANDIDATE_DURING_MOTION'),('final_action_status',5),('odometry_stopped_verified',False),('goal_request_stamp_ns',2000000000),('execute_sim',False)]:
            assert save_frames(p,{'pre_explore':(row,arrays,{})},{**report,k:v})['explore_review_candidate'] is None
    print('EXPERT_CAPTURE_SELFTEST_OK 7',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--goal-seconds',type=int,default=75);ap.add_argument('--runtime-v2',type=Path,default=V2_RUNTIME);a=ap.parse_args();selftest();capture_selftest();hypothesis_fn=load_hypothesis_channel(a.runtime_v2);v2_selftest(hypothesis_fn)
    if a.self_test:return 0
    if not 30<=a.goal_seconds<=120:ap.error('goal-seconds 30..120')
    if available_mib()<RAM_MIN_MIB:raise RuntimeError('LOW_RAM_BEFORE_START')
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from nav2_msgs.action import NavigateToPose
    from action_msgs.msg import GoalStatusArray
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
    from tf2_ros import TransformException
    sys.path[:0]=[str(UGV),str(ROOT)]
    import rescue_nav2_otonom_arama as search
    from fusion_v3 import evidence_v3
    spec=importlib.util.spec_from_file_location('v4_edge',DELIVERY/'tools/edge_pipeline.py');edge=importlib.util.module_from_spec(spec);spec.loader.exec_module(edge)
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=EXPECTED:raise RuntimeError('MODEL_HASH_MISMATCH')
    model=edge.OnnxVictimModel(MODEL,imgsz=320,threads=2)
    out=ROOT/'expert_capture_v2'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    report={'status':'STARTED','model_sha256':EXPECTED,'confidence':.50,'nms_iou':.45,'execute_sim':a.execute_sim,'candidate_confirmed_ground_truth':False,'registration_validated':False,'trained_vla_used':False,'route_checks':[],'route_selection':'SOLA independent from first route','thermal_channel_source_hashes':V2_HASHES,'cancel_terminal_verified':None,'limitations':['one exploration goal only','thermal candidate is not verified victim','depth evidence advisory only','no approach or localization claim','simulation only']}
    node=None;executor=None;thread=None;sync=None;handle=None;pending=None;future=None;active_status=[]
    def stationary():
        data,stamps=node.snapshot()
        if 'odom' not in data or time.monotonic()-stamps.get('odom',0)>1.7:return False
        v=data['odom'].twist.twist; vals=[v.linear.x,v.linear.y,v.angular.z]
        return all(math.isfinite(x) for x in vals) and math.hypot(*vals[:2])<=.02 and abs(vals[2])<=.03
    def graph():
        return node.graph_ok() and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2']
    def healthy():return node.ready() and graph() and available_mib()>=RAM_MIN_MIB
    def wait(f,seconds):return search.await_future(f,seconds)
    def check_sample(seconds=6):
        end=time.monotonic()+seconds
        while time.monotonic()<end and rclpy.ok():
            if not healthy():raise RuntimeError('SENSOR_GRAPH_OR_RAM_LOSS')
            row=sync.sample()
            if row is not None:return row
            time.sleep(.05)
        raise RuntimeError('EXACT_SYNC_TIMEOUT')
    def capture_stationary_candidate(row):
        sync.mark('candidate_before_motion',row)
        if not stationary() or active_status:raise RuntimeError('CANDIDATE_IDLE_UNVERIFIED')
        report['status']='CANDIDATE_BEFORE_MOTION';report['odometry_stopped_verified']=True
        for i in range(3):
            observed=check_sample()
            if not stationary() or active_status:raise RuntimeError('CANDIDATE_IDLE_LOST')
            sync.mark(f'post_stop_{i}',observed)
        return 0
    def status_cb(msg):active_status[:]=[int(s.status) for s in msg.status_list if s.status in (1,2,3)]
    def stop_goal():
        nonlocal handle,future
        if handle is None:return
        if future is None:future=handle.get_result_async()
        if not future.done():
            cancel=handle.cancel_goal_async();wait(cancel,6)
        terminal=wait(future,8) and future.result() is not None and int(future.result().status) in (4,5,6)
        report['cancel_terminal_verified']=bool(terminal)
        if terminal:report['final_action_status']=int(future.result().status);handle=None
    try:
        rclpy.init();node=search.SearchNode();sync=Sync(node,model,evidence_v3,out,hypothesis_fn)
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        status_sub=node.create_subscription(GoalStatusArray,'/navigate_to_pose/_action/status',status_cb,qos)
        executor=SingleThreadedExecutor();executor.add_node(node);thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
        end=time.monotonic()+30;pose=None
        while time.monotonic()<end and rclpy.ok():
            if node.ready() and graph():
                try:pose=node.pose();break
                except TransformException:pass
            time.sleep(.2)
        if pose is None:raise RuntimeError('INITIAL_TF_OR_GRAPH_TIMEOUT')
        print('INITIAL_TF_READY',pose,flush=True)
        if not stationary() or active_status:raise RuntimeError('ROBOT_NOT_IDLE')
        if not node.plan.wait_for_server(timeout_sec=5) or not node.nav.wait_for_server(timeout_sec=5):raise RuntimeError('NAV2_ACTION_UNAVAILABLE')
        row=check_sample();sync.mark('initial',row)
        if review_trigger(row):return capture_stationary_candidate(row)
        planner=search.FrontierPlanner(.85,70.0);data,_=node.snapshot();planner.camera_observe(data['map'],pose)
        candidates=planner.choose(data['map'],pose,'SOLA');report['planner_stats']=planner.last_stats
        candidates=[c for c in candidates if independent_candidate(c,pose)]
        print('ALT_CANDIDATES',json.dumps(candidates),flush=True)
        choice=None
        for candidate in candidates[:12]:
            if not healthy() or not stationary() or active_status:raise RuntimeError('PREFLIGHT_GUARD_FAILED')
            row=check_sample()
            if review_trigger(row):return capture_stationary_candidate(row)
            candidate=dict(candidate,strict_known_route=True,max_route_length_m=6.0)
            ok,reason=search.preflight_path(node,candidate);report['route_checks'].append({'goal':candidate,'accepted':ok,'reason':reason})
            if ok:choice=candidate;break
        if choice is None:report['status']='NO_VERIFIED_ROUTE';return 2
        report['goal']=choice;print('VERIFIED_GOAL',json.dumps(choice),flush=True)
        if not a.execute_sim:report['status']='ROUTE_PREFLIGHT_ONLY';return 0
        if not healthy() or not stationary() or active_status:raise RuntimeError('FINAL_MOTION_GUARD_FAILED')
        row=check_sample()
        if review_trigger(row):return capture_stationary_candidate(row)
        if not healthy() or not stationary() or active_status:raise RuntimeError('FINAL_MOTION_GUARD_FAILED')
        sync.mark('pre_explore',row)
        goal=NavigateToPose.Goal();goal.pose=search.make_goal(node,choice['x'],choice['y'],choice['yaw'])
        report['goal_request_stamp_ns']=node.get_clock().now().nanoseconds
        pending=node.nav.send_goal_async(goal)
        if not wait(pending,8):raise RuntimeError('GOAL_ACCEPT_TIMEOUT')
        handle=pending.result();pending=None
        if handle is None or not handle.accepted:handle=None;raise RuntimeError('GOAL_REJECTED')
        future=handle.get_result_async();start=time.monotonic();anchor=node.pose();last_motion=start
        report['status']='NAVIGATING'
        last_capture_ns=row['stamp_ns']; periodic_count=0
        while not future.done() and rclpy.ok():
            if not healthy():report['status']='SENSOR_GRAPH_OR_RAM_LOSS';break
            if time.monotonic()-start>a.goal_seconds:report['status']='GOAL_TIMEOUT';break
            row=sync.sample()
            if row and review_trigger(row):
                sync.mark('candidate_during_motion',row);report['status']='CANDIDATE_DURING_MOTION';break
            if row and periodic_count<16 and row['stamp_ns']-last_capture_ns>=2_000_000_000:
                sync.mark(f'motion_observation_{periodic_count:02d}',row);periodic_count+=1;last_capture_ns=row['stamp_ns']
            if time.monotonic()-sync.last_good>3:report['status']='EXACT_SYNC_LOSS';break
            current=node.pose();angle=math.atan2(math.sin(current[2]-anchor[2]),math.cos(current[2]-anchor[2]))
            if math.hypot(current[0]-anchor[0],current[1]-anchor[1])>=.10 or abs(angle)>=math.radians(10):anchor=current;last_motion=time.monotonic()
            if time.monotonic()-last_motion>20:report['status']='NO_PROGRESS';break
            time.sleep(.10)
        if report['status']=='NAVIGATING' and future.done():report['status']='NAV2_SUCCEEDED' if int(future.result().status)==4 else 'NAV2_NOT_SUCCEEDED'
        stop_goal()
        if handle is not None:raise RuntimeError('GOAL_TERMINAL_UNVERIFIED')
        end=time.monotonic()+5
        while time.monotonic()<end and not stationary():time.sleep(.1)
        report['odometry_stopped_verified']=stationary()
        if not report['odometry_stopped_verified']:raise RuntimeError('ODOMETRY_STOP_UNVERIFIED')
        if report['status'] in ('NAV2_SUCCEEDED','CANDIDATE_DURING_MOTION'):
            report['final_pose']=list(node.pose());report['goal_error_m']=math.hypot(report['final_pose'][0]-choice['x'],report['final_pose'][1]-choice['y'])
            final=[]
            for i in range(3):
                observed=check_sample()
                if not stationary():raise RuntimeError('POST_STOP_ODOMETRY_NOT_STATIONARY')
                sync.mark(f'post_stop_{i}',observed);final.append(bool(observed['thermal_boxes']))
            report['post_stop_thermal_candidate']=final
        return 0 if report['status'] in ('NAV2_SUCCEEDED','CANDIDATE_DURING_MOTION') else 2
    except (Exception,KeyboardInterrupt) as exc:
        report['previous_status']=report['status'];report['status']='ERROR_OR_INTERRUPTED';report['error']=f'{type(exc).__name__}: {exc}';print('SEARCH_ERROR',report['error'],flush=True);return 2
    finally:
        if pending is not None:
            try:
                if wait(pending,8):
                    h=pending.result()
                    if h is not None and h.accepted:handle=h
                else:report['goal_acceptance_unresolved']=True
            except Exception:report['goal_acceptance_unresolved']=True
        if handle is not None:
            try:stop_goal()
            except Exception:report['cancel_terminal_verified']=False
        if handle is not None or report.get('goal_acceptance_unresolved') or report.get('cancel_terminal_verified') is False:
            print('STOP_SESSION_REQUIRED: goal status unresolved; run rescue_durdur.sh',flush=True)
        report['samples']=sync.rows if sync else [];report['unique_rgb']=len({r['rgb_sha256'] for r in report['samples']})
        report['available_ram_mib_end']=available_mib()
        (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if sync is not None:
            try:
                if handle is not None or report.get('goal_acceptance_unresolved') or report.get('cancel_terminal_verified') is False:
                    print('EXPERT_CAPTURE_SKIPPED_UNRESOLVED_GOAL',flush=True)
                else:
                    evidence=sync.save_evidence(report);print('EXPERT_CAPTURE_COMPLETE',len(evidence['frames']), 'REVIEW_CANDIDATE',bool(evidence['explore_review_candidate']),flush=True)
            except Exception as exc:print('EXPERT_CAPTURE_WRITE_ERROR',repr(exc),flush=True)
        print('SEARCH_ONCE_RESULT',report['status'],'REPORT_DIR',out,flush=True)
        if executor is not None:executor.shutdown(timeout_sec=3)
        if thread is not None:thread.join(timeout=3)
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':raise SystemExit(main())
