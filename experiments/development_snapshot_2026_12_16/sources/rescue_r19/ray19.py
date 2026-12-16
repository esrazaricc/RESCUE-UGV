import math
import numpy as np

def visibility(g,r,rot,origin,p,t):
    q=np.asarray(t['map_hint'])
    delta=q-p
    distance=np.linalg.norm(delta)
    if not np.isfinite(distance) or distance<=0:raise ValueError('INVALID_RANGE')
    lateral=np.array([-delta[1],delta[0]])/distance
    aims=q+np.array([-.5,0,.5])[:,None]*min(1.,float(t['radius_m']))*lateral
    rays=np.linspace(p,aims,max(2,math.ceil(distance*3/r)+1))
    x,y=np.floor((rays-origin)@rot/r).astype(int).transpose(2,0,1)
    inside=(x>=0)&(y>=0)&(x<g.shape[1])&(y<g.shape[0])
    vals=np.full(x.shape,-1);vals[inside]=g[y[inside],x[inside]]
    blocked=int((vals>0).any(axis=0).sum())
    unknown=float((vals<0).mean())
    state='OCCLUDED' if blocked==3 else 'PARTIAL' if blocked else 'UNKNOWN' if unknown else 'CLEAR_2D'
    return dict(blocked=blocked,unknown_fraction=round(unknown,4),state=state)
