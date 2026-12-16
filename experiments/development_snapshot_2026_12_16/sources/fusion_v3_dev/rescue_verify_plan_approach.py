"""Conservative staged verification: approach from long range before lateral views.
Only known-free SLAM paths; existing collision and stopping margins unchanged.
"""
import math
import numpy as np
from scipy.sparse.csgraph import dijkstra
from rescue_mission_plan import graph, clearance
from rescue_verify_plan import current_targets, confirmed, route_standoff, distance


def stage_minimum(initial):
    # Preserve existing stand-off near the target. Long-range approach is limited
    # to 2 m per segment and cannot enter the 3.5 m approach buffer.
    return max(3.5, initial-2.0) if initial>4.0 else max(1.8,initial-.15)


def viewpoints(g,res,origin,rot,pose,target,visited=(),diagnostic=None):
    d={} if diagnostic is None else diagnostic
    g=np.asarray(g); origin=np.asarray(origin); rot=np.asarray(rot); pose=np.asarray(pose[:2]); target=np.asarray(target[:2]); initial=distance(pose,target)
    minimum=stage_minimum(initial); far=initial>4.
    d.update(initial_range_m=initial,minimum_target_distance_m=minimum,mode='STAGED_APPROACH' if far else 'LATERAL_VIEW')
    if initial<1.8:d['reason']='START_INSIDE_STANDOFF';return []
    kc=clearance(g==0,res); oc=clearance((g==0)|(g==-1),res)
    y,x=np.indices(g.shape); xy=(np.stack((x,y),axis=-1)+.5)*res@rot.T+origin
    rng=np.linalg.norm(xy-target,axis=-1)
    mask=(g==0)&(kc>=.85)&(oc>=1.)&(rng>=minimum)
    st=tuple(np.floor(((pose-origin)@rot)/res).astype(int)[::-1]);
    if not (0<=st[0]<g.shape[0] and 0<=st[1]<g.shape[1]):d['reason']='START_OUTSIDE_MAP';return []
    d.update(start_known_clearance_m=float(kc[st]),start_obstacle_clearance_m=float(oc[st]),start_cell=int(g[st]))
    if not mask[st]:d['reason']='START_FAILS_KNOWN_OR_CLEARANCE';return []
    dist=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape)).reshape(g.shape)
    possible=np.argwhere(np.isfinite(dist)&(dist>=.65)&(dist<=2.5)&(oc>=1.38));d['reachable_safe_stop_cells']=len(possible)
    result=[]; stride=max(1,round(.16/res));d.update(after_baseline=0,ray_blocked=0,after_range=0,after_history=0)
    for i,j in possible:
        if i%stride or j%stride:continue
        p=xy[i,j]; baseline=distance(p,pose)
        if not .65<=baseline<=1.8:continue
        d['after_baseline']+=1
        if rng[i,j]>initial+1.:continue
        d['after_range']+=1
        if any(distance(p,v)<.55 for v in visited):continue
        d['after_history']+=1
        n=max(2,int(rng[i,j]/res)); ray=p+(target-p)*np.linspace(0,max(0,1-.6/rng[i,j]),n)[:,None]
        cells=np.floor(((ray-origin)@rot)/res).astype(int); inside=(cells[:,0]>=0)&(cells[:,0]<g.shape[1])&(cells[:,1]>=0)&(cells[:,1]<g.shape[0]); cells=cells[inside]
        if not len(cells):continue
        blocked=bool(np.any(g[cells[:,1],cells[:,0]]>0));d['ray_blocked']+=int(blocked)
        # 2-D ray is only a visibility proxy, NOT a path collision test. At long
        # range, allow tentative views with a ranking penalty; live observer
        # cancels if target lost. Near target preserve original LOS rejection.
        if blocked and not far:continue
        a=pose-target;b=p-target; angle=math.degrees(math.acos(float(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))
        gain=initial-float(rng[i,j]);score=angle+.8*baseline-.4*float(dist[i,j])+(3.*gain if far else 0.)-(4. if blocked else 0.)
        result.append(dict(x=float(p[0]),y=float(p[1]),yaw=math.atan2(target[1]-p[1],target[0]-p[0]),travel_yaw=math.atan2(p[1]-pose[1],p[0]-pose[0]),obstacle_clearance_m=float(oc[i,j]),clearance_threshold_m=1.,strict_known_route=True,max_route_length_m=2.5,backtrack=False,baseline_m=baseline,viewpoint_change_deg=angle,score=score,range_gain_m=gain,ray_blocked_proxy=blocked,stage=d['mode']))
    out=[]
    for v in sorted(result,key=lambda v:-v['score']):
        if any(distance((v['x'],v['y']),(a['x'],a['y']))<.4 for a in out):continue
        out.append(v)
        if len(out)>=8:break
    d.update(candidate_count=len(result),selected_count=len(out),reason='OK' if out else 'NO_SAFE_STOP_CANDIDATE')
    return out
