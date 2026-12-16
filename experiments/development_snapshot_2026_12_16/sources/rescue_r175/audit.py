import json,math,sys,time,platform
from pathlib import Path
import numpy as np
from itertools import combinations

def project(a,pose,b):
    x,y,h,_,_,yaw=pose
    l,t,r,bottom=b
    v,u=np.indices(a['depth'].shape)
    d=a['depth'].astype(float)
    q=(u>=int(l))&(u<math.ceil(r))&(v>=int(t))&(v<math.ceil(bottom))&np.isfinite(d)&(d>.1)&(d<30)
    w=q&(a['thermal']>=30000)&(a['thermal']<=31800)
    if not w.any():raise ValueError('NO_WARM_DEPTH')
    f=160/math.tan(1.3962634/2)
    s,c=math.sin(yaw),math.cos(yaw)
    forward=.36+d[w];left=(159.5-u[w])*d[w]/f
    points=np.column_stack((x+c*forward-s*left,y+s*forward+c*left,h+.12+(119.5-v[w])*d[w]/f))
    return points,dict(warm_pixels=len(points),surface_xyz_m=np.median(points,axis=0).tolist(),
        warm_p10_p50_p90_m=np.percentile(d[w],[10,50,90]).tolist(),box_p20_m=float(np.percentile(d[q],20)),
        cold_near4=int(np.sum(q&~w&(d<4))),warm_near4=int(np.sum(w&(d<4))))

def run(net=None):
    rows=json.loads(Path('recorded.json').read_text())
    out=dict(mode='CPU_REPLAY' if net else 'RECORDED_BOXES',machine=platform.machine(),views={},pairs=[],
        motion_authorized=False,registration_validated=False,confirmed_people=0)
    clouds={}
    if net:
        from replay import focus
        from review174 import review
        out['model']=net.model_info()
    for n,row in rows.items():
        with np.load('frames/'+n+'.npz',allow_pickle=False) as z:a={k:z[k] for k in ['rgb','depth','thermal']}
        t=row['stamp'];v=out['views'][n]={}
        if net:
            start=time.perf_counter()
            info=net.infer(source='ground',stamp_ns=t,sensor_stamps_ns=dict.fromkeys(a,t),**a)
            crops=focus(net,a,info,n)
            v['pipeline_ms']=(time.perf_counter()-start)*1000
            obs=review([info]+crops,a['depth'],a['thermal'])
        else:obs=row['review']
        v['review']=obs
        # Compare identical 160px crops only, one vote per virtual pose.
        matches=[o for o in obs if o['support'] and o['crop'] and o['crop'][2]==160]
        if len(matches)!=1:
            v['state']='NO_UNIQUE_SUPPORTED_CROP'
            print(n,v['state']);continue
        obj=matches[0]
        clouds[n],v['geometry']=project(a,row['pose'],obj['box'])
        v['state']='DEPTH_CONFLICT' if 'depth_inconsistent' in obj['reasons'] else 'REVIEW_ONLY'
        print(n,v['state'],obj['confidence'],v['geometry']['surface_xyz_m'])
    for i,j in combinations(clouds,2):
        a,b=clouds[i],clouds[j]
        dist=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
        med=np.linalg.norm(np.median(a,axis=0)-np.median(b,axis=0))
        out['pairs'].append(dict(views=[i,j],median_xyz_gap_m=float(med),
            nearest_median_m=[float(np.median(dist.min(axis=k))) for k in (1,0)]))
    print('PAIRS',out['pairs'])
    print('HOLD / NO MOTION')
    return out
if __name__=='__main__':
    from modelpath import runtime
    result=run(runtime() if '--infer' in sys.argv else None)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,allow_nan=False))
