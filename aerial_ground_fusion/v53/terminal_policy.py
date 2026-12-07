"""Short terminal segment policy. No ROS dependencies or motor commands."""
import math
import numpy as np
from stage_geometry import clearance, check_path, RES

STAGE_RADIUS=.20
PRECISE_XY=.05

def terminal_candidates(cur,end,path):
    cur=np.asarray(cur);end=np.asarray(end);d=float(np.linalg.norm(cur-end))
    pool=list(np.asarray(path)) + [end+RES*np.array([dx,dy]) for dx in range(-3,4) for dy in range(-3,4)]
    rows=[];seen=set()
    for q in pool:
        key=tuple(np.round(q,6));dist=float(np.linalg.norm(q-cur));remain=float(np.linalg.norm(q-end))
        if key in seen or not .10<=dist<=.60 or remain>STAGE_RADIUS or d-remain<.04:continue
        seen.add(key)
        if clearance(q)>=1.27 and check_path([cur,q]):rows.append((remain,-clearance(q),key,q))
    return [r[-1] for r in sorted(rows,key=lambda r:r[:3])]

def terminal_verified(status,code,error,remaining,stop_safe):
    return (status==4 and code==0 and all(math.isfinite(v) for v in (error,remaining))
            and 0<=error<=.25 and 0<=remaining<=STAGE_RADIUS and stop_safe is True)
