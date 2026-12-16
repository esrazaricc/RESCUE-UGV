#!/usr/bin/env python3
"""Read-only WSL replay parity + stationary live perception. No robot commands."""
import argparse, hashlib, io, json, time, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from fusion_v3 import evidence_v3
from voxel_tracker_v2 import associate

MODEL_HASH='2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811'
THRESH=.65
NMS=.45

def sha(b): return hashlib.sha256(b).hexdigest()

def iou(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(overlap/max(1e-9,np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-overlap))

class Detector:
    def __init__(self,p):
        import onnxruntime as ort
        self.hash=sha(p.read_bytes())
        if self.hash!=MODEL_HASH: raise ValueError('ARZU_V2_HASH_MISMATCH')
        opt=ort.SessionOptions(); opt.intra_op_num_threads=4; opt.inter_op_num_threads=1
        self.s=ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
        if self.s.get_providers()!=['CPUExecutionProvider']: raise ValueError('CPU provider required')
        if self.s.get_inputs()[0].shape!=[1,3,320,320] or self.s.get_outputs()[0].shape!=[1,5,2100]: raise ValueError('unexpected model shape')
    def __call__(self,rgb):
        if rgb.shape!=(240,320,3) or rgb.dtype!=np.uint8: raise ValueError('RGB layout')
        # Native 320x240 input: YOLO letterbox adds 40 pixels above and below, no resize.
        canvas=np.full((320,320,3),114,np.uint8); canvas[40:280]=rgb
        x=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)/np.float32(255)
        y=self.s.run(None,{self.s.get_inputs()[0].name:x})[0][0].T
        if y.shape!=(2100,5) or not np.isfinite(y).all(): raise ValueError('bad model output')
        boxes=[]
        for cx,cy,w,h,c in y[y[:,4]>=THRESH]:
            if w<=0 or h<=0: continue
            box=np.clip([cx-w/2,cy-h/2-40,cx+w/2,cy+h/2-40],0,[320,240,320,240])
            if box[2]>box[0] and box[3]>box[1]: boxes.append({'xyxy':box.tolist(),'confidence':float(c)})
        keep=[]
        for b in sorted(boxes,key=lambda b:b['confidence'],reverse=True):
            if all(iou(b['xyxy'],k['xyxy'])<=NMS for k in keep): keep.append(b)
        return keep

def parity(det,archive,reference):
    ref=json.loads(reference.read_text()); rows=[]
    if ref['model_sha256']!=MODEL_HASH or len(ref['samples'])!=15: raise ValueError('reference mismatch')
    with zipfile.ZipFile(archive) as z:
        for s in ref['samples']:
            blob=z.read('sevde_15/samples/'+s['file'])
            if sha(blob)!=s['sha256']: raise ValueError('reference sample hash mismatch')
            with np.load(io.BytesIO(blob),allow_pickle=False) as a: b=det(a['rgb'])
            old=s['boxes']; overlaps=[]; diffs=[]; remaining=b.copy()
            for k in old:
                if not remaining: break
                j=max(range(len(remaining)),key=lambda j:iou(k['xyxy'],remaining[j]['xyxy']))
                q=remaining.pop(j); overlaps.append(iou(k['xyxy'],q['xyxy'])); diffs.append(abs(k['confidence']-q['confidence']))
            passed=len(old)==len(b) and all(v>=.95 for v in overlaps) and all(v<=.025 for v in diffs)
            rows.append(dict(file=s['file'],reference_boxes=len(old),new_boxes=len(b),min_iou=min(overlaps,default=None),max_confidence_difference=max(diffs,default=None),passed=passed))
            print('PARITY',s['file'],passed,overlaps,diffs,flush=True)
    return {'passed':all(r['passed'] for r in rows),'samples':rows,'min_iou_required':.95,'max_confidence_difference_allowed':.025}

def decode(m,k):
    expected={'rgb':('rgb8',np.dtype('u1'),3),'depth':('32FC1',np.dtype('f4'),1),'thermal':('mono16',np.dtype('u2'),1)}
    enc,dt,ch=expected[k]; n=320*dt.itemsize*ch
    if (m.width,m.height,m.encoding)!=(320,240,enc) or m.step<n or len(m.data)!=m.step*240: raise ValueError('invalid image '+k)
    raw=np.frombuffer(bytes(m.data),np.uint8).reshape(240,m.step)[:,:n].copy()
    endian=dt.newbyteorder('>' if m.is_bigendian else '<')
    return raw.view(endian).reshape((240,320,3) if ch==3 else (240,320)).astype(dt,copy=False)

def rotation(q):
    x,y,z,w=np.asarray(q,float); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def check_alignment(row):
    # Conservative metadata gate: exact time + matching camera intrinsics/extrinsics. Not proof of physical registration.
    if row['skew_ms']!=0: raise ValueError('nonexact triplet')
    a=row['cameras']['depth']
    for b in row['cameras'].values():
        if not np.allclose(a['intrinsics'],b['intrinsics'],atol=.01,rtol=0): raise ValueError('camera intrinsics mismatch')
        if np.linalg.norm(np.array(a['target_from_optical_translation_m'])-b['target_from_optical_translation_m'])>.001: raise ValueError('camera translation mismatch')
        if np.linalg.norm(rotation(a['target_from_optical_quaternion_xyzw'])-rotation(b['target_from_optical_quaternion_xyzw']))>.001: raise ValueError('camera orientation mismatch')

def cloud(d,t,b,cam):
    x0,y0,x1,y1=np.clip([np.floor(b[0]),np.floor(b[1]),np.ceil(b[2]),np.ceil(b[3])],0,[320,240,320,240]).astype(int)
    mask=np.zeros(d.shape,bool); mask[y0:y1,x0:x1]=True
    mask &= (t>=30000)&(t<=31800)&np.isfinite(d)&(d>.1)&(d<30)
    v,u=np.nonzero(mask); z=d[v,u].astype(float)
    if len(z)<12: raise ValueError('too few valid points')
    fx,fy,cx,cy=cam['intrinsics']; p=np.column_stack(((u-cx)*z/fx,(v-cy)*z/fy,z))
    return p@rotation(cam['target_from_optical_quaternion_xyzw']).T+np.asarray(cam['target_from_optical_translation_m'])

def live(a,det,ros_args,report):
    import rclpy
    from live_tf_preflight import Probe, TOPICS, stamp
    class LiveProbe(Probe):
        def on_image(self,k,m):
            super().on_image(k,m)
            self.images[k][-1]['msg']=m
    rclpy.init(args=ros_args); node=LiveProbe(); last={k:0 for k in TOPICS}; tracks=[]; reason='NOT_STARTED'
    try:
        end=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<end and len(report['samples'])<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            row,reason=node.inspect(last,'map')
            if row is None: continue
            last=row['stamps_ns'].copy()
            try: check_alignment(row)
            except ValueError as exc: reason=str(exc); continue
            # No callback runs concurrently: exact inspected payload is still in buffer.
            data={k:decode(next(m['msg'] for m in node.images[k] if m['stamp']==last[k]),k) for k in TOPICS}
            start=time.perf_counter(); boxes=det(data['rgb']); t1=time.perf_counter(); ev=evidence_v3(data['depth'],data['thermal'],boxes); t2=time.perf_counter()
            row.update(boxes=boxes,evidence=ev,vision_ms=(t1-start)*1000,fusion_ms=(t2-t1)*1000,motion_authorized=False,registration_validated=False,localization_validated=False)
            cs=[c for c in ev['candidates'] if c['status']=='RGB_THERMAL_DEPTH_CANDIDATE']
            if cs:
                cloud_start=time.perf_counter(); p=cloud(data['depth'],data['thermal'],max(cs,key=lambda c:c['confidence'])['bbox'],row['cameras']['depth'])
                cloud_end=time.perf_counter(); tid,reason2=associate(tracks,p,last['rgb'],len(report['samples'])); track_end=time.perf_counter(); row.update(track_id=tid,association=reason2,view_surface_median_m=np.median(p,axis=0).tolist(),cloud_ms=(cloud_end-cloud_start)*1000,tracking_ms=(track_end-cloud_end)*1000)
            row['total_compute_ms']=(time.perf_counter()-start)*1000
            name=f'frame_{len(report["samples"]):03d}.npz'; np.savez_compressed(a.outdir/name,**data); row['file']=name
            report['samples'].append(row); print('LIVE_FRAME',len(report['samples']),'boxes',len(boxes),ev['status'],'track',row.get('track_id'),'ms',round(row['total_compute_ms'],2),flush=True)
        report['sensor_counts']=node.counts; report['last_reason']=reason
        for t in tracks:
            c,lo,hi,n=t['stats']; report['tracks'].append(dict(track_id=t['id'],frames=t['frames'],voxel_count=n,observed_surface_center_map_m=c.tolist(),observed_extent_m=(hi-lo).tolist(),localization_validated=False,motion_authorized=False))
        report['status']='LIVE_STREAM_PASS' if len(report['samples'])==a.frames else 'LIVE_STREAM_INCOMPLETE'
    finally:
        node.destroy_node(); rclpy.try_shutdown()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',type=Path,default=Path('arzu_v2.onnx')); p.add_argument('--archive',type=Path,default=Path('RESCUE_SEVDE_15_TEST.zip')); p.add_argument('--reference',type=Path,default=Path('SEVDE_15_RAPOR.json')); p.add_argument('--outdir',type=Path,default=Path('live_multimodal_v2_run')); p.add_argument('--frames',type=int,default=20); p.add_argument('--timeout',type=float,default=120); p.add_argument('--parity-only',action='store_true'); a,ros_args=p.parse_known_args()
    if not 1<=a.frames<=120 or a.timeout<=0: p.error('invalid limits')
    a.outdir.mkdir(parents=True,exist_ok=False)
    report=dict(status='FAILED',model_sha256=MODEL_HASH,requested=a.frames,samples=[],tracks=[],motion_authorized=False,registration_validated=False,localization_validated=False,limitations=['stationary read-only test; no action or navigation publisher','parity tolerances are development choices; no exact decoder identity claim','metadata alignment is not geometric calibration','same stationary viewpoint can repeat; frames are not independent views','incremental first-point voxel map capped at 16 tracks and 50000 voxels per track; no expiry or validated association','top supported detection only; heuristic association; not validated for nearby victims','map coordinates are not Gazebo world coordinates; surface estimate is not validated victim center'])
    try:
        det=Detector(a.model); report['parity']=parity(det,a.archive,a.reference)
        if not report['parity']['passed']: raise RuntimeError('YOLO_PARITY_FAILED: do not run live')
        print('YOLO_PARITY_PASS',flush=True)
        if a.parity_only: report['status']='YOLO_PARITY_PASS'
        else: live(a,det,ros_args,report)
    except (Exception,KeyboardInterrupt) as e:
        report['error']=repr(e); print('ERROR',repr(e),flush=True)
    finally:
        report['completed']=len(report['samples']); report['status_counts']=dict(Counter(r['evidence']['status'] for r in report['samples']))
        report['tracking_median_ms']=float(np.median([r['tracking_ms'] for r in report['samples'] if 'tracking_ms' in r])) if any('tracking_ms' in r for r in report['samples']) else None
        report['tracking_p95_ms']=float(np.percentile([r['tracking_ms'] for r in report['samples'] if 'tracking_ms' in r],95)) if any('tracking_ms' in r for r in report['samples']) else None
        report['median_compute_ms']=float(np.median([r['total_compute_ms'] for r in report['samples']])) if report['samples'] else None
        (a.outdir/'LIVE_MULTIMODAL_V2.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print('LIVE_MULTIMODAL_V2_COMPLETE',json.dumps({k:v for k,v in report.items() if k not in ('samples','parity','limitations')}),flush=True)
    return 0 if report['status'] in ('LIVE_STREAM_PASS','YOLO_PARITY_PASS') else 1
if __name__=='__main__': raise SystemExit(main())
