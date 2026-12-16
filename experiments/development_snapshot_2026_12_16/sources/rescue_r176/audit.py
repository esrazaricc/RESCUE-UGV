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

