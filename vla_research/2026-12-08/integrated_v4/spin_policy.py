"""Read-only geometry gates for the simulation spin pilot."""
import math
import numpy as np

STOP_CLEARANCE = 1.15
DRIFT_LIMIT = .05

def angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def map_gate(grid, res, origin, xy, slam=False):
    g = np.asarray(grid)
    origin, xy = np.asarray(origin, float), np.asarray(xy, float)
    if g.ndim != 2 or not np.isfinite([res,*origin,*xy]).all() or res <= 0:
        raise ValueError('INVALID_GRID')
    radius = math.hypot(.58,.57) + res/4 + DRIFT_LIMIT
    gx,gy = (xy-origin)/res
    c0,c1=math.floor(gx-radius/res),math.ceil(gx+radius/res)+1
    r0,r1=math.floor(gy-radius/res),math.ceil(gy+radius/res)+1
    rr,cc=np.mgrid[r0:r1,c0:c1]
    mask=np.hypot(np.maximum(np.abs(cc+.5-gx)-.5,0),np.maximum(np.abs(rr+.5-gy)-.5,0))*res<=radius
    inside=(rr>=0)&(rr<g.shape[0])&(cc>=0)&(cc<g.shape[1]); values=g[rr[mask&inside],cc[mask&inside]]
    unknown=-1 if slam else 255; lethal=100 if slam else 254
    c,r=math.floor(gx),math.floor(gy)
    center=int(g[r,c]) if 0<=r<g.shape[0] and 0<=c<g.shape[1] else None
    # V53's conservative distance at the center cell, less one cell diagonal.
    yy,xx=np.where(g==lethal)
    clear=float(np.hypot(xx-c,yy-r).min()*res-math.sqrt(2)*res) if len(xx) and center is not None else None
    u=int(np.count_nonzero(values==unknown)); l=int(np.count_nonzero(values==lethal)); o=int(np.count_nonzero(mask&~inside))
    good=bool(not u and not l and not o and center is not None and (center==0 if slam else center<253) and (slam or (clear is not None and clear>=STOP_CLEARANCE)))
    return dict(ok=good, radius_m=radius, center_cost=center, clearance_m=clear, unknown_cells=u, lethal_cells=l, outside_cells=o, inflated_253_cells=int(np.count_nonzero(values==253)) if not slam else 0)

def scan_gate(ranges, rmin,rmax,increment):
    a=np.asarray(ranges,float); valid=np.isfinite(a)&(a>=rmin)&(a<=rmax)
    bad=~(valid|np.isposinf(a)); n=int(valid.sum()); closest=float(a[valid].min()) if n else None
    good=bool(a.ndim==1 and len(a)>=300 and abs(increment)*len(a)>=6.20 and n>=300 and not bad.any() and closest>=STOP_CLEARANCE)
    return dict(ok=good, valid=n, rays=len(a), invalid=int(bad.sum()), min_m=closest)


def terminal_gate(delta_deg,drift_m):
    """Odometry-only final verification; not independent ground truth."""
    return bool(math.isfinite(delta_deg) and math.isfinite(drift_m) and abs(delta_deg-45)<=5 and 0<=drift_m<=DRIFT_LIMIT)
