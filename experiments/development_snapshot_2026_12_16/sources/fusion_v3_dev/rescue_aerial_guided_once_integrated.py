#!/usr/bin/env python3
"""One bounded simulation exploration goal ranked toward prior aerial evidence, no direct motor publishing.
Reuses existing SearchNode, FrontierPlanner, preflight_path and the existing safety chain.
Default is route preflight only; --execute-sim permits one Nav2 goal, never an approach.
"""
import argparse, hashlib, importlib.util, json, math, os, sys, threading, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT = Path.home() / 'fusion_v3_dev'
UGV = Path.home() / 'rescue_ugv'
DELIVERY = ROOT / 'arzu_v4_delivery/Arzu_V4_Teslim'
MODEL = DELIVERY / 'models/v4_kara_320.onnx'
EXPECTED = '97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5'
TOPICS = {'rgb':'/rescue_ugv/camera','thermal':'/rescue_ugv/thermal','depth':'/rescue_ugv/depth'}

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
    def __init__(self,node,model,evidence_fn,out):
        from sensor_msgs.msg import Image as RosImage
        from rclpy.qos import qos_profile_sensor_data
        self.node=node;self.model=model;self.evidence_fn=evidence_fn;self.out=out
        self.lock=threading.Lock();self.buffers={k:OrderedDict() for k in TOPICS}
        self.last_ns=0;self.last_good=0.;self.rows=[]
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
        if time.monotonic()-min(t for t,_ in group)>1.7:return None
        row={'stamp_ns':ns,'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'rgb_boxes':boxes,'thermal_boxes':accepted,'depth_evidence':ev,'compute_ms':(time.perf_counter()-start)*1000,'motion_authorized_by_perception':False}
        self.last_ns=ns; self.last_good=time.monotonic();self.rows.append(row)
        if len(self.rows)==1 or boxes:
            im.save(self.out/f'rgb_{ns}.png');draw=ImageDraw.Draw(im)
            for b in boxes:draw.rectangle(b['xyxy'],outline='lime' if b in accepted else 'orange',width=2)
            im.save(self.out/f'overlay_{ns}.png')
        print('LIVE_V4',json.dumps({'stamp_ns':ns,'rgb':len(boxes),'thermal':len(accepted),'depth_status':ev['status'],'ms':round(row['compute_ms'],2)},allow_nan=False),flush=True)
        return row


def load_hint(path, reference, pose, now_ns, target_id=None):
    """Prior same-session evidence, only a directional hint, never a goal."""
    evidence=json.loads(Path(path).read_text())
    nav=json.loads(Path(reference).read_text())
    if evidence.get('status')!='AERIAL_EVIDENCE_JOIN_COMPLETE' or any(evidence.get(k) is not False for k in ('registration_validated','localization_validated','motion_authorized')):
        raise ValueError('INVALID_AERIAL_EVIDENCE')
    if nav.get('status')!='NAV2_SUCCEEDED' or nav.get('odometry_stopped_verified') is not True or nav.get('cancel_terminal_verified') is not True:
        raise ValueError('REFERENCE_NAV_NOT_VERIFIED')
    stamps=[int(s['stamp_ns']) for s in nav['samples']]
    if not stamps or not 0<int(evidence['aerial_stamp_ns'])<=min(stamps)<=max(stamps)<=now_ns:
        raise ValueError('SESSION_CLOCK_INCONSISTENT')
    ref=nav['final_pose']; delta=math.hypot(pose[0]-ref[0],pose[1]-ref[1]); yaw=abs(math.atan2(math.sin(pose[2]-ref[2]),math.cos(pose[2]-ref[2])))
    if delta>.25 or yaw>math.radians(10):raise ValueError('REFERENCE_POSE_CHANGED: use a fresh verified reference')
    eligible=[]
    for c in evidence['candidates']:
        if c.get('status')!='RGB_THERMAL_DEPTH_SUPPORTED' or not all(c.get(k) is True for k in ('rgb_support','thermal_support','depth_valid')):continue
        if any(c.get(k) is not False for k in ('registration_validated','localization_validated','motion_authorized')):continue
        xy=c['candidate_map_xy_m']; conf=float(c['confidence']); iou=float(c['thermal_bbox_iou'])
        if len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy) or not 0<=conf<=1 or not .5<=iou<=1:continue
        if target_id and c['frame_local_id']!=target_id:continue
        eligible.append(dict(id=c['frame_local_id'],xy_m=list(map(float,xy)),confidence=conf,distance_m=math.hypot(pose[0]-xy[0],pose[1]-xy[1])))
    if not eligible:raise ValueError('NO_SUPPORTED_AERIAL_HINT')
    hint=min(eligible,key=lambda x:(x['distance_m'],-x['confidence']))
    hint.update(aerial_stamp_ns=int(evidence['aerial_stamp_ns']),age_sim_s=(now_ns-int(evidence['aerial_stamp_ns']))/1e9,reference_pose_delta_m=delta,registration_validated=False,motion_authorized=False,usage='EXPLORATION_RANK_ONLY')
    return hint


def rank_toward_hint(candidates, pose, hint):
    # Never synthesize a goal or change a planner-generated yaw.
    # Keep existing clearance and route validation intact.
    tx,ty=hint['xy_m']; initial=math.hypot(tx-pose[0],ty-pose[1]); ranked=[]
    for candidate in candidates[:12]:
        c=dict(candidate); x,y,yaw=map(float,(c['x'],c['y'],c['yaw']))
        if not all(math.isfinite(v) for v in (x,y,yaw)):continue
        dist=math.hypot(tx-x,ty-y); gain=initial-dist
        if dist<1.5 or gain<.20:continue
        bearing=math.atan2(ty-y,tx-x); view=abs(math.atan2(math.sin(bearing-yaw),math.cos(bearing-yaw)))
        c.update(aerial_hint_id=hint['id'],aerial_hint_distance_m=round(dist,4),aerial_hint_progress_m=round(gain,4),aerial_hint_view_error_deg=round(math.degrees(view),3))
        ranked.append(c)
    # Prefer distance progress, then original camera heading alignment.
    return sorted(ranked,key=lambda c:(-c['aerial_hint_progress_m'],c['aerial_hint_view_error_deg']))


def hint_selftest():
    hint={'id':'A03','xy_m':[0.,-5.]}; pose=(0.,0.,0.)
    c=[{'x':0.,'y':-2.,'yaw':-.5},{'x':0.,'y':1.,'yaw':0.},{'x':0.,'y':-4.5,'yaw':0.},{'x':0.,'y':-1.,'yaw':-1.}]
    result=rank_toward_hint(c,pose,hint)
    assert [r['y'] for r in result]==[-2.,-1.]
    assert result[0]['yaw']==c[0]['yaw'] and 'aerial_hint_id' not in c[0]
    assert not rank_toward_hint(c[1:3],pose,hint)
    assert not rank_toward_hint([],pose,hint)
    print('AERIAL_RANK_SELFTEST_OK 4',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--self-test',action='store_true');ap.add_argument('--goal-seconds',type=int,default=75);ap.add_argument('--aerial-evidence',type=Path);ap.add_argument('--reference-nav',type=Path);ap.add_argument('--target-id');ap.add_argument('--same-session',action='store_true');a=ap.parse_args();selftest();hint_selftest()
    if a.self_test:return 0
    if not (a.aerial_evidence and a.reference_nav and a.same_session):ap.error('aerial evidence, verified reference nav and explicit same-session confirmation required')
    if not 30<=a.goal_seconds<=120:ap.error('goal-seconds 30..120')
    if available_mib()<1800:raise RuntimeError('LOW_RAM_BEFORE_START')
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
    out=ROOT/'aerial_guided_once'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    report={'status':'STARTED','model_sha256':EXPECTED,'confidence':.50,'nms_iou':.45,'execute_sim':a.execute_sim,'candidate_confirmed_ground_truth':False,'registration_validated':False,'trained_vla_used':False,'route_checks':[],'cancel_terminal_verified':None,'limitations':['one exploration goal only','prior same-session aerial hint, not refreshed or registration validated','thermal candidate is not verified victim','depth evidence advisory only','no approach or localization claim','simulation only']}
    node=None;executor=None;thread=None;sync=None;handle=None;pending=None;future=None;active_status=[]
    def stationary():
        data,stamps=node.snapshot()
        if 'odom' not in data or time.monotonic()-stamps.get('odom',0)>1.7:return False
        v=data['odom'].twist.twist; vals=[v.linear.x,v.linear.y,v.angular.z]
        return all(math.isfinite(x) for x in vals) and math.hypot(*vals[:2])<=.02 and abs(vals[2])<=.03
    def graph():
        return node.graph_ok() and [p.node_name for p in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]==['rescue_safety_watchdog_v2']
    def healthy():return node.ready() and graph() and available_mib()>=1500
    def wait(f,seconds):return search.await_future(f,seconds)
    def check_sample(seconds=6):
        end=time.monotonic()+seconds
        while time.monotonic()<end and rclpy.ok():
            if not healthy():raise RuntimeError('SENSOR_GRAPH_OR_RAM_LOSS')
            row=sync.sample()
            if row is not None:return row
            time.sleep(.05)
        raise RuntimeError('EXACT_SYNC_TIMEOUT')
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
        rclpy.init();node=search.SearchNode();sync=Sync(node,model,evidence_v3,out)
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
        row=check_sample()
        if row['thermal_boxes']:report['status']='CANDIDATE_BEFORE_MOTION';report['final_pose']=list(node.pose());report['initial_idle_verified']=stationary() and not active_status;return 0
        planner=search.FrontierPlanner(.85,70.0);data,_=node.snapshot();planner.camera_observe(data['map'],pose)
        candidates=planner.choose(data['map'],pose,'ILERI');report['planner_stats']=planner.last_stats
        hint=load_hint(a.aerial_evidence,a.reference_nav,pose,node.get_clock().now().nanoseconds,a.target_id)
        report['aerial_hint']=hint;print('AERIAL_HINT',json.dumps(hint),flush=True)
        candidates=rank_toward_hint(candidates,pose,hint)
        report['aerial_ranked_candidates']=candidates
        print('AERIAL_RANKED',json.dumps([{'x':c['x'],'y':c['y'],'progress_m':c['aerial_hint_progress_m'],'distance_m':c['aerial_hint_distance_m']} for c in candidates]),flush=True)
        if not candidates:report['status']='NO_PROGRESS_TOWARD_AERIAL_HINT';return 2
        choice=None
        for candidate in candidates[:12]:
            if not healthy() or not stationary() or active_status:raise RuntimeError('PREFLIGHT_GUARD_FAILED')
            row=check_sample()
            if row['thermal_boxes']:report['status']='CANDIDATE_BEFORE_MOTION';report['final_pose']=list(node.pose());report['initial_idle_verified']=stationary() and not active_status;return 0
            candidate=dict(candidate,strict_known_route=True,max_route_length_m=6.0)
            ok,reason=search.preflight_path(node,candidate);report['route_checks'].append({'goal':candidate,'accepted':ok,'reason':reason})
            if ok:choice=candidate;break
        if choice is None:report['status']='NO_VERIFIED_ROUTE';return 2
        report['goal']=choice;print('VERIFIED_GOAL',json.dumps(choice),flush=True)
        if not a.execute_sim:report['status']='ROUTE_PREFLIGHT_ONLY';return 0
        if not healthy() or not stationary() or active_status:raise RuntimeError('FINAL_MOTION_GUARD_FAILED')
        row=check_sample()
        if row['thermal_boxes']:report['status']='CANDIDATE_BEFORE_MOTION';report['final_pose']=list(node.pose());report['initial_idle_verified']=stationary() and not active_status;return 0
        if not healthy() or not stationary() or active_status:raise RuntimeError('FINAL_MOTION_GUARD_FAILED')
        goal=NavigateToPose.Goal();goal.pose=search.make_goal(node,choice['x'],choice['y'],choice['yaw'])
        pending=node.nav.send_goal_async(goal)
        if not wait(pending,8):raise RuntimeError('GOAL_ACCEPT_TIMEOUT')
        handle=pending.result();pending=None
        if handle is None or not handle.accepted:handle=None;raise RuntimeError('GOAL_REJECTED')
        future=handle.get_result_async();start=time.monotonic();anchor=node.pose();last_motion=start
        report['status']='NAVIGATING'
        while not future.done() and rclpy.ok():
            if not healthy():report['status']='SENSOR_GRAPH_OR_RAM_LOSS';break
            if time.monotonic()-start>a.goal_seconds:report['status']='GOAL_TIMEOUT';break
            row=sync.sample()
            if row and row['thermal_boxes']:report['status']='CANDIDATE_DURING_MOTION';break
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
            for _ in range(3):final.append(bool(check_sample()['thermal_boxes']))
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
        print('SEARCH_ONCE_RESULT',report['status'],'REPORT_DIR',out,flush=True)
        if executor is not None:executor.shutdown(timeout_sec=3)
        if thread is not None:thread.join(timeout=3)
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':raise SystemExit(main())
