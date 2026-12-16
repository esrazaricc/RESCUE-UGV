#!/usr/bin/env python3
"""Read-only front depth hazard probe; no control or clearance authority."""
import argparse, json, time, math, io, zipfile
from pathlib import Path
import numpy as np

BASE='rescue_ugv/chassis'

def rotation(q):
    x,y,z,w=np.asarray(q,dtype=float)
    if not np.isfinite([x,y,z,w]).all() or abs(np.linalg.norm(q)-1)>1e-3: raise ValueError('invalid quaternion')
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def assess(d, cam, ground_z):
    if d.shape!=(240,320) or not np.isfinite(ground_z): raise ValueError('invalid depth geometry')
    fx,fy,cx,cy=map(float,cam['intrinsics']); t=np.asarray(cam['target_from_optical_translation_m'],float)
    if not np.isfinite([fx,fy,cx,cy]).all() or min(fx,fy)<=0 or not np.isfinite(t).all(): raise ValueError('invalid camera')
    valid=np.isfinite(d)&(d>.1)&(d<30)
    v,u=np.nonzero(valid); z=d[v,u].astype(float)
    pts=np.column_stack(((u-cx)*z/fx,(v-cy)*z/fy,z))@rotation(cam['target_from_optical_quaternion_xyzw']).T+t
    x,y,h=pts[:,0],pts[:,1],pts[:,2]-ground_z
    corridor=(x>=.36)&(x<=2.0)&(np.abs(y)<=.43)
    low=corridor&(h>=.06)&(h<=.36)
    high=corridor&(h>.36)&(h<=.75)
    floor=corridor&(np.abs(h)<=.03)
    def stats(m):
        return {'pixels':int(m.sum()),'nearest_x_from_chassis_m':float(x[m].min()) if m.any() else None}
    # Any qualifying point is evidence, even if isolated. No minimum-count safety bypass.
    return dict(status='FRONT_OBSTACLE_EVIDENCE' if (low|high).any() else 'NO_EVIDENCE_NOT_CLEAR',valid_pixels=int(valid.sum()),invalid_pixels=int(d.size-valid.sum()),low=stats(low),higher=stats(high),floor=stats(floor),ground_z_chassis_m=ground_z,motion_authorized=False,clearance_validated=False)

def selftest():
    cam={'intrinsics':[190.680575,190.680575,159.5,119.5],'target_from_optical_translation_m':[.36,0,.12],'target_from_optical_quaternion_xyzw':[-.5,.5,-.5,.5]}
    v,u=np.indices((240,320)); ray=(v-119.5)/190.680575
    d=np.full((240,320),np.nan,dtype=np.float32); np.divide(.36,ray,out=d,where=ray>0)
    a=assess(d,cam,-.24); assert a['low']['pixels']==0 and a['higher']['pixels']==0 and a['floor']['pixels']>0
    raised=d.copy(); raised[150:180,145:175]=.75
    b=assess(raised,cam,-.24); assert b['low']['pixels']>0
    c=assess(np.full_like(d,np.nan),cam,-.24); assert c['valid_pixels']==0 and not c['motion_authorized']
    print('SYNTHETIC_CHECKS_PASS',json.dumps({'floor_only':a,'raised_patch':b,'missing_depth':c}),flush=True)

def live(a,rosargs):
    import rclpy
    from live_tf_preflight import Probe, TOPICS
    from live_multimodal_v2 import decode
    class DepthProbe(Probe):
        def on_image(self,k,m):
            super().on_image(k,m)
            if k=='depth': self.images[k][-1]['msg']=m
    rclpy.init(args=rosargs); node=DepthProbe(); rows=[]; last={k:0 for k in TOPICS}; reason='NOT_STARTED'; error=None
    try:
        end=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<end and len(rows)<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            row,reason=node.inspect(last,BASE)
            if row is None: continue
            last=row['stamps_ns'].copy()
            m=next(v['msg'] for v in node.images['depth'] if v['stamp']==last['depth'])
            d=decode(m,'depth'); res=assess(d,row['cameras']['depth'],a.ground_z)
            rows.append(dict(stamp_ns=last['depth'],**res)); print('DEPTH_FRAME',len(rows),json.dumps(res),flush=True)
    except (Exception,KeyboardInterrupt) as exc: error=repr(exc)
    finally:
        report=dict(status='DEPTH_PROBE_COMPLETE' if len(rows)==a.frames and error is None else 'DEPTH_PROBE_INCOMPLETE',requested=a.frames,completed=len(rows),last_reason=reason,error=error,lidar_metadata=node.scan,frames_with_low_evidence=sum(r['low']['pixels']>0 for r in rows),frames_with_higher_evidence=sum(r['higher']['pixels']>0 for r in rows),motion_authorized=False,clearance_validated=False,samples=rows,limitations=['nominal ground plane in chassis frame; only stationary level simulation','front observed corridor only; blind spots and occlusions; no clearance assertion','no LiDAR scan comparison, only metadata','obstacles not semantically classified; noise can trigger evidence','no motor, costmap or navigation publisher'])
        a.out.write_text(json.dumps(report,indent=2,allow_nan=False)); print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
        node.destroy_node(); rclpy.try_shutdown()
    return 0 if report['status']=='DEPTH_PROBE_COMPLETE' else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--frames',type=int,default=20);p.add_argument('--timeout',type=float,default=90);p.add_argument('--ground-z',type=float,default=-.24);p.add_argument('--out',type=Path,default=Path('DEPTH_GUARD_PROBE_V1.json'));a,rosargs=p.parse_known_args()
    if not 1<=a.frames<=120 or a.timeout<=0 or not math.isfinite(a.ground_z): p.error('invalid limits')
    if a.self_test: selftest(); return 0
    return live(a,rosargs)
if __name__=='__main__': raise SystemExit(main())
