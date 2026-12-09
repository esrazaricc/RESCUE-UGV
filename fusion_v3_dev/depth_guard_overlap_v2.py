#!/usr/bin/env python3
"""Read-only hazard attribution: thermal/RGB overlap, near-floor geometry and scan evidence. No motion."""
import argparse, json, time, io, zipfile, hashlib
from pathlib import Path
from collections import deque
import numpy as np
from depth_guard_probe_v1 import rotation, assess, BASE

CAM = {'intrinsics':[190.68057512399065,190.68057512399065,159.5,119.5], 'target_from_optical_translation_m':[.36,0,.12], 'target_from_optical_quaternion_xyzw':[-.5,.5,-.5,.5]}
MODEL_HASH='2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811'

def analyze(d,t,boxes,cam,ground_z):
    base=assess(d,cam,ground_z)
    if t.shape!=d.shape or t.dtype!=np.uint16: raise ValueError('thermal layout')
    valid=np.isfinite(d)&(d>.1)&(d<30)
    v,u=np.nonzero(valid); z=d[v,u].astype(float)
    fx,fy,cx,cy=cam['intrinsics']
    p=np.column_stack(((u-cx)*z/fx,(v-cy)*z/fy,z))@rotation(cam['target_from_optical_quaternion_xyzw']).T+np.asarray(cam['target_from_optical_translation_m'])
    x,y,h=p[:,0],p[:,1],p[:,2]-ground_z
    corridor=(x>=.36)&(x<=2)&(np.abs(y)<=.43)
    warm=(t[v,u]>=30000)&(t[v,u]<=31800)
    in_box=np.zeros(len(v),bool)
    for b in boxes:
        x0,y0,x1,y1=np.asarray(b['xyxy'],float)
        in_box |= (u>=np.floor(x0))&(u<np.ceil(x1))&(v>=np.floor(y0))&(v<np.ceil(y1))
    def split(mask):
        n=int(mask.sum()); both=int((mask&warm&in_box).sum())
        return {'pixels':n,'warm_and_rgb_box':both,'warm_only':int((mask&warm&~in_box).sum()),'rgb_box_only':int((mask&~warm&in_box).sum()),'neither':int((mask&~warm&~in_box).sum()),'joint_fraction':both/n if n else None}
    base['overlap']={'low':split(corridor&(h>=.06)&(h<=.36)),'higher':split(corridor&(h>.36)&(h<=.75))}
    return base

def scan_evidence(m, trans, q):
    r=np.asarray(m.ranges,float); a=float(m.angle_min)+np.arange(len(r))*float(m.angle_increment)
    good=np.isfinite(r)&(r>=float(m.range_min))&(r<=float(m.range_max))
    p=np.column_stack((r[good]*np.cos(a[good]),r[good]*np.sin(a[good]),np.zeros(good.sum())))@rotation(q).T+np.asarray(trans)
    mask=(p[:,0]>=.36)&(p[:,0]<=2)&(np.abs(p[:,1])<=.43)
    return {'rays':len(r),'valid_returns':int(good.sum()),'corridor_returns':int(mask.sum()),'nearest_x_m':float(p[mask,0].min()) if mask.any() else None}

def replay(a):
    ref=json.loads(a.reference.read_text()); rows=[]
    if ref['model_sha256']!=MODEL_HASH: raise ValueError('reference model mismatch')
    with zipfile.ZipFile(a.archive) as z:
        for s in ref['samples']:
            blob=z.read('sevde_15/samples/'+s['file'])
            if hashlib.sha256(blob).hexdigest()!=s['sha256']: raise ValueError('hash mismatch')
            with np.load(io.BytesIO(blob),allow_pickle=False) as f: out=analyze(f['derinlik'],f['termal'],s['boxes'],CAM,a.ground_z)
            rows.append({'file':s['file'],**out})
            print('REPLAY',s['file'],json.dumps(out['overlap']),flush=True)
    return rows, None, 'OK'

def live(a,rosargs):
    import rclpy
    from rclpy.time import Time
    from live_tf_preflight import Probe, TOPICS, stamp
    from live_multimodal_v2 import Detector, decode, check_alignment
    class OverlapProbe(Probe):
        def __init__(self):
            self.scans=deque(maxlen=160)
            super().__init__()
        def on_image(self,k,m):
            super().on_image(k,m); self.images[k][-1]['msg']=m
        def on_scan(self,m):
            super().on_scan(m); self.scans.append(m)
    det=Detector(a.model); rclpy.init(args=rosargs); node=OverlapProbe(); rows=[]; error=None; reason='NOT_STARTED'; last={k:0 for k in TOPICS}
    try:
        deadline=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<deadline and len(rows)<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            row,reason=node.inspect(last,BASE)
            if row is None: continue
            try: check_alignment(row)
            except ValueError as exc: reason=str(exc); continue
            st=row['stamps_ns']['depth']; scans=[m for m in node.scans if abs(stamp(m)-st)<=100_000_000]
            if not scans: reason='WAITING_SCAN_WITHIN_100MS'; continue
            m=min(scans,key=lambda m:abs(stamp(m)-st))
            try: tf=node.buffer.lookup_transform(BASE,m.header.frame_id,Time.from_msg(m.header.stamp))
            except Exception as exc: reason='SCAN_TF_'+str(exc); continue
            tr=tf.transform.translation; q=tf.transform.rotation
            data={k:decode(next(v['msg'] for v in node.images[k] if v['stamp']==row['stamps_ns'][k]),k) for k in TOPICS}
            boxes=det(data['rgb']); res=analyze(data['depth'],data['thermal'],boxes,row['cameras']['depth'],a.ground_z)
            scan=scan_evidence(m,[tr.x,tr.y,tr.z],[q.x,q.y,q.z,q.w]); scan['skew_ms']=abs(stamp(m)-st)/1e6
            rows.append({'stamp_ns':st,'boxes':boxes,'scan':scan,**res}); last=row['stamps_ns'].copy(); reason='OK'
            print('OVERLAP_FRAME',len(rows),json.dumps({'overlap':res['overlap'],'scan':scan}),flush=True)
    except (Exception,KeyboardInterrupt) as e: error=repr(e)
    finally: node.destroy_node(); rclpy.try_shutdown()
    return rows,error,reason

def main():
    p=argparse.ArgumentParser();p.add_argument('--replay',action='store_true');p.add_argument('--archive',type=Path,default=Path('RESCUE_SEVDE_15_TEST.zip'));p.add_argument('--reference',type=Path,default=Path('SEVDE_15_RAPOR.json'));p.add_argument('--model',type=Path,default=Path('arzu_v2.onnx'));p.add_argument('--frames',type=int,default=10);p.add_argument('--timeout',type=float,default=90);p.add_argument('--ground-z',type=float,default=-.24);p.add_argument('--out',type=Path,default=Path('DEPTH_GUARD_OVERLAP_V2.json'));a,rosargs=p.parse_known_args()
    if not 1<=a.frames<=120 or a.timeout<=0: p.error('invalid limits')
    rows,error,reason=replay(a) if a.replay else live(a,rosargs)
    passed=error is None and len(rows)==(15 if a.replay else a.frames)
    report={'status':'DEPTH_OVERLAP_COMPLETE' if passed else 'DEPTH_OVERLAP_INCOMPLETE','mode':'replay_nominal_camera' if a.replay else 'live','completed':len(rows),'error':error,'last_reason':reason,'motion_authorized':False,'clearance_validated':False,'registration_validated':False,'samples':rows,'limitations':['joint thermal and RGB box overlap is not semantic ground truth','no point-level LiDAR/depth correspondence or verified free space','nominal ground plane and observed front corridor only','live scan matching within 100ms is not exact cross-sensor synchronization','replay uses nominal camera transform, cached boxes, no scan','no control publishers']}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False));print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
    return 0 if passed else 1
if __name__=='__main__': raise SystemExit(main())
