"""Propose alternative known-SLAM staging points, not motion authorization."""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt,uniform_filter
from scipy.sparse.csgraph import dijkstra
from rescue_mission_plan import clearance,graph
from rescue_heading_audit import lattice
from rescue_global_exploration import build,STEP
from scipy.spatial.transform import Rotation
from rescue_local_policy import MapGuard
from stop_region_policy import point_report, STOP_MARGIN_M


def rank_known(grid,res,org,rot,pose,targets,visited_map,lo,step,costs,start_cost,limit=12):
    g=np.asarray(grid); org=np.asarray(org); rot=np.asarray(rot); p=np.asarray(pose[:2]); t=np.asarray(targets); h,w=g.shape
    yy,xx=np.indices(g.shape); xy=(np.stack((xx,yy),axis=-1)+.5)*res@rot.T+org
    kc=clearance(g==0,res); oc=clearance(g<=0,res)
    mask=(g==0)&(kc>=.85)&(oc>=1.)&(np.min(np.linalg.norm(xy[:,:,None,:]-t[None,None,:,:],axis=-1),axis=-1)>=1.8)
    st=tuple(np.floor((p-org)@rot/res).astype(int)[::-1]); diag={'start_cell':list(map(int,st)), 'start_allowed':False,'reachable':0,'safe_stops':0,'history_rejected':0,'cost_unavailable':0,'gain_rejected':0,'forward_candidates':0,'frontier_candidates':0}
    if not(0<=st[0]<h and 0<=st[1]<w):return [],diag
    diag.update(start_known_clearance_m=float(kc[st]),start_obstacle_clearance_m=float(oc[st]),start_allowed=bool(mask[st]))
    if not mask[st]:return [],diag
    d=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape)).reshape(g.shape)
    diag['reachable']=int(np.isfinite(d).sum()); cells=np.argwhere(np.isfinite(d)&(d>=.55)&(d<=5.5)&(oc>=1.38));diag['safe_stops']=len(cells)
    # Unknown is never part of a candidate path. This is merely an exploration score.
    unknown=(g==-1); ud=distance_transform_edt(np.pad(~unknown,1,constant_values=False))[1:-1,1:-1]*res
    info=uniform_filter(unknown.astype(float),size=max(3,int(4/res)|1),mode='constant',cval=1.)
    guard=MapGuard(g,res,org,math.atan2(rot[1,0],rot[0,0]));diag['stop_region_rejected']=0
    out=[]; pvis=[np.asarray(v[:2]) for v in visited_map]+[p]
    for i,j in cells:
        q=xy[i,j]
        if not point_report(guard,q,t,STOP_MARGIN_M)['verified']:
            diag['stop_region_rejected']+=1;continue
        if any(np.linalg.norm(q-v)<.45 for v in pvis):diag['history_rejected']+=1;continue
        iy,ix=np.rint((q-np.asarray(lo))/step).astype(int)[::-1]
        if not(0<=iy<costs.shape[1] and 0<=ix<costs.shape[2]) or not np.isfinite(costs[:,iy,ix]).any():diag['cost_unavailable']+=1;continue
        k=int(np.argmin(costs[:,iy,ix])); rem=float(costs[k,iy,ix]); gain=float(start_cost-rem)
        # Allow a bounded, novel staging detour only near unobserved cells.
        # All real route checks and history gates remain in the executor.
        frontier=bool(ud[i,j]<=2. and info[i,j]>=.08 and gain>=-12.)
        if gain<.35 and not frontier:diag['gain_rejected']+=1;continue
        mode='ALTERNATIVE_COST_PROGRESS' if gain>=.35 else 'FRONTIER_DETOUR'
        diag['forward_candidates' if gain>=.35 else 'frontier_candidates']+=1
        score=gain-.25*float(d[i,j])+4.*float(info[i,j])
        out.append(dict(x=float(q[0]),y=float(q[1]),yaw=float(math.atan2(math.sin(k*math.pi/4),math.cos(k*math.pi/4))),score=score,global_cost_gain=gain,remaining_hypothesis_cost=rem,unknown_fraction_proxy=float(info[i,j]),known_path_length_m=float(d[i,j]),obstacle_clearance_m=float(oc[i,j]),selection_mode=mode,strict_known_route=True,max_route_length_m=6.,clearance_threshold_m=1.,backtrack=False))
    chosen=[]
    for c in sorted(out,key=lambda c:(c['selection_mode']!='ALTERNATIVE_COST_PROGRESS',-c['score'])):
        if any(math.hypot(c['x']-v['x'],c['y']-v['y'])<.45 for v in chosen):continue
        chosen.append(c)
        if len(chosen)>=limit:break
    diag['selected']=len(chosen)
    return chosen,diag


def alternatives(snapshot,reg,grid,res,org,rot,pose,rows,target,visited_world):
    m=build(snapshot/'capture',reg); q=m['q']; ts=np.asarray([r['candidate_map_xy_m'] for r in rows]); tar=np.asarray(target['candidate_map_xy_m']); ranges=np.linalg.norm(q-tar,axis=2)
    allowed=np.logical_and.reduce([np.linalg.norm(q-t,axis=2)>=1.8 for t in ts]); free=m['hard_clear']>0
    start=tuple(np.rint((np.asarray(pose[:2])-m['lo'])/STEP).astype(int)[::-1])
    r=lattice(free,.58,.57,STEP,start,pose[2],allowed,m['risk'],return_graph=True)
    if r is None:return [],{'reason':'GLOBAL_START_UNSUPPORTED'}
    d,_,src,G=r; ends=np.isfinite(d)&(clearance(free,STEP)[None]>=1.30)&(ranges[None]<=2.)
    if not ends.any():return [],{'reason':'NO_GLOBAL_HYPOTHESIS_STOP'}
    cost=dijkstra(G.T.tocsr(),indices=np.flatnonzero(ends.ravel()),min_only=True).reshape(d.shape)
    start_cost=float(cost.ravel()[src]);
    if not np.isfinite(start_cost):return [],{'reason':'NO_GLOBAL_COST'}
    tr=reg['world_from_map']; theta=math.radians(tr['yaw_deg']); c,s=math.cos(theta),math.sin(theta); R=np.array([[c,-s],[s,c]])
    visited=[(np.asarray(v)-tr['xy_m'])@R for v in visited_world]
    goals,diag=rank_known(grid,res,org,rot,pose,ts,visited,m['lo'],STEP,cost,start_cost)
    diag.update(reason='OK' if goals else 'NO_KNOWN_ALTERNATIVE',start_hypothesis_cost=start_cost,target_id=target['frame_local_id'])
    return goals,diag
