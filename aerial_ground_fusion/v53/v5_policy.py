"""Bounded candidate selection and same-session checkpoint matching, simulation only."""
import math
import numpy as np
from stage_geometry import clearance, check_path, RES

def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def resume_match(cp, xy, axis, oxy, oy, ts):
    if not np.isfinite([*xy,axis,*oxy,oy,ts]).all():return False
    heading_error=min(abs(wrap(axis-cp['heading'])),abs(wrap(axis+math.pi-cp['heading'])))
    return (ts>cp['stamp_ns'] and np.linalg.norm(np.asarray(xy)-cp['xy'])<=.12
            and np.linalg.norm(np.asarray(oxy)-cp['odom_xy'])<=.05
            and abs(wrap(oy-cp['odom_yaw']))<=.05 and heading_error<=.20)

def candidates(cur,end,path):
    cur=np.asarray(cur);end=np.asarray(end);path=np.asarray(path)
    d=float(np.linalg.norm(cur-end));out=[]
    if d>.65:
        ds=np.linalg.norm(path-cur,axis=1)
        return [p for p in path[(ds>=.40)&(ds<=.60)][::-1]]
    # Grid centers near the original endpoint; not a replacement for live route checks.
    pool=list(path)
    for dx in range(-8,9):
        for dy in range(-8,9):pool.append(end+RES*np.array([dx,dy]))
    seen=set()
    for p in pool:
        key=tuple(np.round(p,6));dist=float(np.linalg.norm(p-cur));remaining=float(np.linalg.norm(p-end))
        if key in seen or not .20<=dist<=.60 or d-remaining<.08:continue
        seen.add(key)
        if clearance(p)>=1.27 and check_path([cur,p]):out.append((remaining,-clearance(p),key,p))
    out.sort(key=lambda x:x[:3]);return [x[-1] for x in out]
