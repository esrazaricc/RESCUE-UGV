#!/usr/bin/env python3
"""Bounded read-only capture at the current stopped pose. No navigation or motor interface."""
import argparse, hashlib, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

def stationary_guard(v, age, skew):
    return (all(math.isfinite(x) for x in (*v, age, skew)) and
            0 <= age <= 1.7 and 0 <= skew <= 0.5 and
            max(abs(v[0]), abs(v[1])) <= .01 and abs(v[2]) <= .02)

def pose_guard(anchor, pose):
    if not all(math.isfinite(x) for x in (*anchor, *pose)): return False
    delta=math.atan2(math.sin(pose[2]-anchor[2]), math.cos(pose[2]-anchor[2]))
    return math.hypot(pose[0]-anchor[0],pose[1]-anchor[1]) <= .025 and abs(delta)<=math.radians(1)

def selftest():
    assert stationary_guard([0,0,0],.1,.1)
    assert not stationary_guard([.02,0,0],.1,.1)
    assert not stationary_guard([0,0,.03],.1,.1)
    assert not stationary_guard([0,0,0],2,.1)
    assert not stationary_guard([0,0,0],.1,.6)
    assert not stationary_guard([0,float('nan'),0],.1,.1)
    assert pose_guard([0,0,math.pi],[.01,0,-math.pi])
    assert not pose_guard([0,0,0],[.03,0,0])
    assert not pose_guard([0,0,0],[0,0,.02])
    print('STATIONARY_CAPTURE_SELFTEST_OK 9',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--frames',type=int,default=20);p.add_argument('--timeout',type=float,default=90);p.add_argument('--outdir',type=Path);a,ros_args=p.parse_known_args()
    if a.self_test: selftest();return 0
    if not 1<=a.frames<=30 or not 5<=a.timeout<=120 or a.outdir is None:p.error('require --outdir, 1..30 frames, 5..120 s timeout')
    from rescue_v4_search_calib_alt import decode, thermal_candidates, available_mib, MODEL, EXPECTED, DELIVERY
    from fusion_v3 import evidence_v3
    import rclpy
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from rescue_stationary_tf_support import Probe, TOPICS, stamp, TransformException
    if available_mib()<1800: raise RuntimeError('LOW_RAM_BEFORE_CAPTURE')
    sha=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha!=EXPECTED:raise RuntimeError('MODEL_HASH_MISMATCH')
    spec=importlib.util.spec_from_file_location('v4_edge_capture',DELIVERY/'tools/edge_pipeline.py');edge=importlib.util.module_from_spec(spec);spec.loader.exec_module(edge)
    model=edge.OnnxVictimModel(MODEL,imgsz=320,threads=2)
    class Capture(Probe):
        def __init__(self):
            super().__init__()
            from collections import deque
            self.images={k:deque(maxlen=12) for k in TOPICS}
            self.odom=None
            self.create_subscription(Odometry,'/model/rescue_ugv/odometry',self.on_odom,qos_profile_sensor_data)
        def on_image(self,k,m):
            super().on_image(k,m);self.images[k][-1]['msg']=m
        def on_odom(self,m):self.odom=(time.monotonic(),m)
    a.outdir.mkdir(parents=True,exist_ok=False)
    report={'status':'INCOMPLETE','requested':a.frames,'model_sha256':sha,'confidence':.50,'nms_iou':.45,'samples':[],'motion_authorized':False,'registration_validated':False,'localization_validated':False,'limitations':['stationary viewpoint only','metadata TF availability is not geometric registration','no ground truth or confirmed victim','no motion commands']}
    node=None;last={k:0 for k in TOPICS};anchor=None;reason='WAITING';error=None
    try:
        rclpy.init(args=ros_args);node=Capture();end=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<end and len(report['samples'])<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            if available_mib()<1800:raise RuntimeError('LOW_RAM_DURING_CAPTURE')
            row,reason=node.inspect(last,'map')
            if row is None:continue
            ns=row['stamps_ns']['rgb'];last=row['stamps_ns'].copy()
            if row['skew_ms']!=0:reason='NONEXACT_TRIPLET';continue
            if report['samples'] and ns-report['samples'][-1]['stamps_ns']['rgb']<500_000_000:continue
            if node.odom is None:reason='ODOM_MISSING';continue
            received,odom=node.odom;tw=odom.twist.twist
            if not stationary_guard([tw.linear.x,tw.linear.y,tw.angular.z],time.monotonic()-received,abs(stamp(odom)-ns)/1e9):
                if time.monotonic()-received<=1.7 and max(abs(tw.linear.x),abs(tw.linear.y))>.01 or time.monotonic()-received<=1.7 and abs(tw.angular.z)>.02:raise RuntimeError('ROBOT_MOVING')
                reason='ODOM_STALE_OR_UNSYNCED';continue
            try:
                m=next(x['msg'] for x in node.images['rgb'] if x['stamp']==ns)
                tr=node.buffer.lookup_transform('map','rescue_ugv/chassis',Time.from_msg(m.header.stamp))
            except TransformException as exc:reason='CHASSIS_TF '+str(exc);continue
            t=tr.transform.translation;q=tr.transform.rotation
            pose=[t.x,t.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))]
            if anchor is None:anchor=pose
            if not pose_guard(anchor,pose):raise RuntimeError('POSE_DRIFT_OR_INVALID')
            data={k:decode(next(x['msg'] for x in node.images[k] if x['stamp']==last[k]),k) for k in TOPICS}
            im=Image.fromarray(data['rgb']);start=time.perf_counter();boxes=model(im,.50,.45);ev=evidence_v3(data['depth'],data['thermal'],boxes);accepted=thermal_candidates(boxes,ev)
            name=f'frame_{len(report["samples"]):03d}.npz';np.savez_compressed(a.outdir/name,**data)
            row.update(file=name,rgb_sha256=hashlib.sha256(data['rgb'].tobytes()).hexdigest(),rgb_boxes=boxes,thermal_boxes=accepted,depth_evidence=ev,map_pose=pose,odom_stamp_ns=stamp(odom),compute_ms=(time.perf_counter()-start)*1000)
            report['samples'].append(row)
            print('STATIONARY_FRAME',len(report['samples']),'rgb',len(boxes),'thermal',len(accepted),'depth',ev['status'],flush=True)
        if len(report['samples'])==a.frames:report['status']='STATIONARY_CAPTURE_COMPLETE'
    except (Exception,KeyboardInterrupt) as exc:error=repr(exc)
    finally:
        rows=report['samples'];report.update(completed=len(rows),last_reason=reason,error=error,rgb_positive=sum(bool(r['rgb_boxes']) for r in rows),thermal_positive=sum(bool(r['thermal_boxes']) for r in rows),unique_rgb=len({r['rgb_sha256'] for r in rows}),anchor_map_pose=anchor)
        (a.outdir/'STATIONARY_CAPTURE.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'},allow_nan=False),flush=True)
        if node is not None:node.destroy_node()
        rclpy.try_shutdown()
    return 0 if report['status']=='STATIONARY_CAPTURE_COMPLETE' else 1
if __name__=='__main__':raise SystemExit(main())
