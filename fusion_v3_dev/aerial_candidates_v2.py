#!/usr/bin/env python3
"""Read-only aerial thermal/depth hypotheses. No victim IDs, TF broadcaster or control."""
import argparse, io, json, math, time, zipfile
from pathlib import Path
from collections import deque
import numpy as np
import cv2

# Measured stationary simulation anchor, session-specific; never for navigation.
ANCHOR=np.array([11.491205,-11.077218]); YAW=2.945243
C,S=math.cos(YAW),math.sin(YAW)
R2=np.array([[C,S],[-S,C]])

def rotation(q):
    x,y,z,w=np.asarray(q,float)
    if abs(np.linalg.norm(q)-1)>1e-3: raise ValueError('invalid quaternion')
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def detect(t,d,cam):
    if t.shape!=(640,640) or t.dtype!=np.uint16 or d.shape!=t.shape or d.dtype!=np.float32: raise ValueError('sensor layout')
    warm=(t>=30000)&(t<=31800)
    n,labels,stats,_=cv2.connectedComponentsWithStats(warm.astype(np.uint8),connectivity=8)
    if n-1>256: raise ValueError('too many thermal components; scene outside prototype limits')
    fx,fy,cx,cy=cam['intrinsics']; rot=rotation(cam['target_from_optical_quaternion_xyzw']); trans=np.asarray(cam['target_from_optical_translation_m'])
    parts=[]
    for i in range(1,n):
        u0,v0,w,h,area=map(int,stats[i]); v,u=np.where(labels[v0:v0+h,u0:u0+w]==i); v+=v0; u+=u0
        z=d[v,u]; valid=np.isfinite(z)&(z>.1)&(z<60)
        if valid.sum()==0 or valid.mean()<.5: continue
        u=u[valid]; v=v[valid]; z=z[valid].astype(float)
        p=np.column_stack(((u-cx)*z/fx,(v-cy)*z/fy,z))@rot.T+trans
        parts.append(dict(id=i,area=area,uv=np.column_stack((u,v)),p=p,lo=p[:,:2].min(axis=0),hi=p[:,:2].max(axis=0)))
    # Agglomerate nearby pieces; bound overall XY span to avoid unlimited chaining.
    groups=[[i] for i in range(len(parts))]
    def bounds(g): return np.min([parts[i]['lo'] for i in g],axis=0),np.max([parts[i]['hi'] for i in g],axis=0)
    while True:
        best=None
        for i in range(len(groups)):
            lo,hi=bounds(groups[i])
            for j in range(i+1,len(groups)):
                l,h=bounds(groups[j]); gap=float(np.linalg.norm(np.maximum(0,np.maximum(lo-h,l-hi))))
                # Axis-aligned bounding box separation, in metres.
                if gap>.75 or np.linalg.norm(np.maximum(hi,h)-np.minimum(lo,l))>2.5: continue
                if best is None or gap<best[0]: best=(gap,i,j)
        if best is None: break
        _,i,j=best; groups[i]+=groups.pop(j)
    out=[]
    for g in groups:
        p=np.concatenate([parts[i]['p'] for i in g]); uv=np.concatenate([parts[i]['uv'] for i in g]); area=sum(parts[i]['area'] for i in g)
        if len(p)<12 or len(p)/area<.5: continue
        center=p.mean(axis=0)
        out.append(dict(status='THERMAL_DEPTH_HYPOTHESIS',warm_pixels=area,valid_depth_pixels=len(p),components=len(g),bbox_uv=[*uv.min(axis=0).tolist(),*uv.max(axis=0).tolist()],visible_surface_world_m=center.tolist(),extent_world_m=np.ptp(p,axis=0).tolist(),semantic_confirmed=False,motion_authorized=False))
    out.sort(key=lambda c:-c['warm_pixels'])
    return dict(warm_pixels=int(warm.sum()),raw_components=n-1,candidates=out)

def decode(m,k):
    enc,dt,ch={'rgb':('rgb8',np.dtype('u1'),3),'depth':('32FC1',np.dtype('f4'),1),'thermal':('mono16',np.dtype('u2'),1)}[k]; width=640*dt.itemsize*ch
    if (m.width,m.height,m.encoding)!=(640,640,enc) or m.step<width or len(m.data)!=m.step*640: raise ValueError('invalid image '+k)
    raw=np.frombuffer(bytes(m.data),np.uint8).reshape(640,m.step)[:,:width].copy()
    return raw.view(dt.newbyteorder('>' if m.is_bigendian else '<')).reshape((640,640,3) if ch==3 else (640,640)).astype(dt,copy=False)

def alignment(row):
    if row['skew_ms']!=0: raise ValueError('nonexact timestamp')
    a=row['cameras']['depth']
    for b in row['cameras'].values():
        if not np.allclose(a['intrinsics'],b['intrinsics'],atol=.01,rtol=0) or not np.allclose(a['target_from_optical_translation_m'],b['target_from_optical_translation_m'],atol=.001,rtol=0) or not np.allclose(rotation(a['target_from_optical_quaternion_xyzw']),rotation(b['target_from_optical_quaternion_xyzw']),atol=.001,rtol=0): raise ValueError('camera metadata mismatch')

def live(a,ros_args):
    import rclpy
    from rclpy.time import Time
    from tf2_ros import TransformException
    from aerial_preflight_v1 import Probe, TOPICS
    class Live(Probe):
        def __init__(self):
            super().__init__(); self.images={k:deque(maxlen=8) for k in TOPICS}
        def on_image(self,k,m):
            super().on_image(k,m); self.images[k][-1]['msg']=m
    rclpy.init(args=ros_args); node=Live(); rows=[]; last={k:0 for k in TOPICS}; reason='NOT_STARTED'; error=None
    try:
        end=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<end and len(rows)<a.frames:
            rclpy.spin_once(node,timeout_sec=.05); row,reason=node.inspect(last,'world')
            if row is None: continue
            last=row['stamps_ns'].copy(); alignment(row)
            data={k:decode(next(m['msg'] for m in node.images[k] if m['stamp']==last[k]),k) for k in TOPICS}
            start=time.perf_counter(); result=detect(data['thermal'],data['depth'],row['cameras']['depth']); row['compute_ms']=(time.perf_counter()-start)*1000
            # Stationary anchor only. Do not mistake this for verified map/world registration.
            anchor_ok=False; anchor_reason='not enabled'
            if a.stationary_anchor:
                try:
                    tr=node.buffer.lookup_transform('map','rescue_ugv/chassis',Time.from_msg(next(m['header'].stamp for m in node.images['rgb'] if m['stamp']==last['rgb'])))
                    t=tr.transform.translation; q=tr.transform.rotation
                    anchor_ok=np.linalg.norm([t.x,t.y,t.z])<=.02 and np.max(np.abs(rotation([q.x,q.y,q.z,q.w])-np.eye(3)))<=.02
                    anchor_reason='map chassis near session anchor; world pose not independently sampled at this stamp' if anchor_ok else 'map chassis moved from anchor'
                except TransformException as exc: anchor_reason=str(exc)
            for c in result['candidates']:
                c['provisional_map_xy_m']=(R2@(np.array(c['visible_surface_world_m'][:2])-ANCHOR)).tolist() if anchor_ok else None
            row.update(result,anchor_check=bool(anchor_ok),anchor_reason=anchor_reason,registration_validated=False,localization_validated=False,motion_authorized=False)
            name=f'frame_{len(rows):03d}.npz'; np.savez_compressed(a.outdir/name,**data); row['file']=name; rows.append(row)
            print('AERIAL_FRAME',len(rows),'warm',result['warm_pixels'],'components',result['raw_components'],'hypotheses',json.dumps(result['candidates']),flush=True)
    except (KeyboardInterrupt,Exception) as exc: error=repr(exc)
    finally:
        passed=len(rows)==a.frames and error is None
        report=dict(status='AERIAL_CANDIDATES_COMPLETE' if passed else 'AERIAL_CANDIDATES_INCOMPLETE',completed=len(rows),requested=a.frames,sensor_counts=node.counts,last_reason=reason,error=error,registration_validated=False,localization_validated=False,motion_authorized=False,samples=rows,limitations=['temperature-based hypotheses, not semantic victim confirmation','provisional map XY uses fixed simulation anchor only, no TF broadcast','camera metadata checks not geometric registration proof','group gap .75m, group diagonal 2.5m, minimum 12 valid pixels are development heuristics','no movement, navigation or independent accuracy test'])
        (a.outdir/'AERIAL_CANDIDATES_V1.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True); node.destroy_node(); rclpy.try_shutdown()
    return 0 if passed else 1

def main():
    p=argparse.ArgumentParser(); p.add_argument('--frames',type=int,default=10); p.add_argument('--timeout',type=float,default=120); p.add_argument('--outdir',type=Path,required=True); p.add_argument('--stationary-anchor',action='store_true'); a,ros_args=p.parse_known_args();
    if not 1<=a.frames<=60 or a.timeout<=0: p.error('invalid limits')
    a.outdir.mkdir(parents=True,exist_ok=False); return live(a,ros_args)
if __name__=='__main__': raise SystemExit(main())
