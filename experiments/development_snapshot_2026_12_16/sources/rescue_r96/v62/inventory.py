"""Passive candidate inventory. No scene files or target-count input."""
import json,math,hashlib
from pathlib import Path
import numpy as np
from perception_runtime import linear_sum_assignment
from aerial_cascade import AerialCascadeV6

class Book:
    def __init__(self):
        self.rows=[]
        self.seen=set()
    def add(self,points,digest,stamp):
        if digest in self.seen:return False
        self.seen.add(digest)
        pairs={}
        if points and self.rows:
            D=np.array([[math.dist(t['xy'],p['xy']) for p in points] for t in self.rows])
            ii,jj=linear_sum_assignment(np.where(D<=.80,D,1e5))
            pairs={j:int(i) for i,j in zip(ii,jj) if D[i,j]<=.80}
        for j,p in enumerate(points):
            if j not in pairs:
                t=dict(id='A%03d'%(len(self.rows)+1),samples=[],state='NEEDS_GROUND_VIEW',arrival_verified=False)
                self.rows.append(t)
            else:t=self.rows[pairs[j]]
            t['samples'].append(dict(p,stamp_ns=int(stamp)))
            t['xy']=np.median([a['xy'] for a in t['samples']],axis=0).tolist()
            t['observations']=len(t['samples'])
            t['radius95_max_m']=max(a['radius'] for a in t['samples'])
            t['views']=len({tuple(np.round(a['camera'],1)) for a in t['samples']})
        return True

class Inventory:
    def __init__(self):
        self.net=AerialCascadeV6(Path(__file__).with_name('aerial_cascade_config.json'))
        self.book=Book()
        self.frames=[]
    def feed(self,stamp,a,xyz,quat,K):
        net=self.net
        if not all(np.isfinite(K)) or min(K[:2])<=0:raise ValueError('Invalid intrinsics')
        net.loc.fx,net.loc.fy,net.loc.cx,net.loc.cy=K
        net.loc.set_static_transform(xyz,quat)
        digest=hashlib.sha256()
        for k in ('rgb','thermal','depth'):digest.update(a[k].tobytes())
        key=digest.hexdigest()
        if key in self.book.seen:
            self.frames.append(dict(stamp=stamp,duplicate=True))
            return
        args=dict(source='aerial',stamp_ns=stamp,sensor_stamps_ns=dict.fromkeys(a,stamp),**a)
        scan=net.scan.infer(**args)
        # Run full 640 even when 320 misses a small or partly visible object.
        result=net.verify.infer(**args)
        pts=[]
        for c in result['candidates']:
            if not (c['priority']==1 and c['rgb_support'] and c['thermal_support'] and c['depth_valid']):continue
            pos,_=net._locate(c,stamp,a['depth'],a['thermal'])
            if not pos or pos['range_source']!='depth' or pos['depth_pixels']!='thermal_mask_pixels':continue
            pts.append(dict(xy=pos['xyz_m'][:2],radius=pos['horizontal_95_radius_m'],camera=xyz,box=c['bbox_xyxy'],score=c['confidence']))
        self.book.add(pts,key,stamp)
        self.frames.append(dict(stamp=stamp,duplicate=False,scan320=scan['candidate_count'],verify640=result['candidate_count'],supported=len(pts),
                                hypotheses=result['candidates'],temperature_max_K=float(a['thermal'].max())/100))
    def report(self):
        return dict(motion_authorized=False,registration_validated=False,frame='world',confirmed_people=0,search_complete=False,
                    candidate_count=len(self.book.rows),unique_frames=len(self.book.seen),queue=self.book.rows,frames=self.frames)
def replay(folder):
    inv=Inventory()
    for line in (folder/'frames.jsonl').read_text().splitlines():
        r=json.loads(line)
        tf=r['tf_map_from_optical']
        with np.load(folder/r['file']) as z:a={k:z[k] for k in ('rgb','thermal','depth')}
        inv.feed(r['stamp_ns'],a,tf['xyz'],tf['quat_xyzw'],inv.net.cfg['localization']['intrinsics_fx_fy_cx_cy'])
    d=inv.report();d['frame']='recorded_map'
    return d
if __name__=='__main__':
    import sys
    d=replay(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(d))
    print(d['candidate_count'],d['unique_frames'],[(t['xy'],t['views']) for t in d['queue']])
