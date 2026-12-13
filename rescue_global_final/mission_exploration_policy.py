"""Conservative global guides and visible-frontier proposals. Never authorizes motion."""
import math
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import distance_transform_edt
from rescue_mission_plan import clearance,graph
from rescue_heading_prefix_a6 import prefix
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M
from mission_progress_policy import dxy


def conservative_plans(g,res,org,rot,pose,report,candidate_ok=None):
    row=next(r for r in report['results'] if r['mode']=='AERIAL_FLOOR_OR_SLAM' and r['profile']=='CURRENT_PADDED_NAV2')
    targets=[x['xy_m'] for x in row['targets']];out=[]
    for t in row['targets']:
        if not t['near_with_stop_rule'] or not t['path_xy_heading']:continue
        goals=prefix(g,res,org,rot,pose,t['path_xy_heading'],targets,None if candidate_ok is None else lambda q: candidate_ok(t['id'],q))
        out.append(dict(id=t['id'],goals=goals,hypothesis_length_m=t['path_length_m'],guide_mode='CONSERVATIVE_AERIAL'))
    return sorted(out,key=lambda r:r['hypothesis_length_m'])


def visible_frontier(g,res,cell,max_range=4.5):
    """Count unique first unknown cells along 360 rays. No visibility behind unknown/occupied cells.
    Sensor origin approximation at chassis centre; prediction, not measured information gain.
    """
    g=np.asarray(g);y,x=cell
    if not (0<=y<g.shape[0] and 0<=x<g.shape[1] and g[y,x]==0):return set()
    th=np.arange(360)*math.pi/180
    ds=np.arange(res/2,max_range+1e-9,res/2)/res
    ix=np.floor(x+.5+np.cos(th)[:,None]*ds).astype(int);iy=np.floor(y+.5+np.sin(th)[:,None]*ds).astype(int)
    inside=(ix>=0)&(ix<g.shape[1])&(iy>=0)&(iy<g.shape[0]);v=np.full(ix.shape,100,dtype=np.int16);v[inside]=g[iy[inside],ix[inside]]
    stopped=v!=0;idx=stopped.argmax(axis=1);k=np.arange(len(th));ok=stopped.any(axis=1)&(v[k,idx]==-1)
    return set(zip(iy[k[ok],idx[ok]].tolist(),ix[k[ok],idx[ok]].tolist()))


def frontier_plans(g,res,org,rot,pose,rows,visited_map,scan_range=4.5,limit=12):
    g=np.asarray(g);org=np.asarray(org);rot=np.asarray(rot);p=np.asarray(pose[:2]);t=np.asarray([r['candidate_map_xy_m'] for r in rows]);h,w=g.shape
    max_range=min(4.5,float(scan_range))
    if not math.isfinite(max_range) or max_range<=0:return [],{'reason':'SCAN_RANGE_INVALID'}
    yy,xx=np.indices(g.shape);xy=(np.stack((xx,yy),axis=-1)+.5)*res@rot.T+org
    kc=clearance(g==0,res);oc=clearance(g<=0,res);mask=(g==0)&(kc>=.85)&(oc>=1.)&(np.min(np.linalg.norm(xy[:,:,None,:]-t[None,None,:,:],axis=-1),axis=-1)>=1.8)
    st=tuple(np.floor((p-org)@rot/res).astype(int)[::-1]);diag={'start_cell':list(map(int,st)),'mode':'VISIBLE_FRONTIER','selected':0,'range_m':max_range}
    if not (0<=st[0]<h and 0<=st[1]<w and mask[st]):return [],dict(diag,reason='START_UNSUPPORTED')
    dist=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape)).reshape(g.shape)
    guard=MapGuard(g,res,org,math.atan2(rot[1,0],rot[0,0]));base=visible_frontier(g,res,st,max_range)
    cells=np.argwhere(np.isfinite(dist)&(dist>=.55)&(dist<=5.5)&(oc>=1.55));stride=max(1,round(.24/res));cells=cells[(cells[:,0]%stride==0)&(cells[:,1]%stride==0)]
    out=[];diag.update(sampled_cells=len(cells),current_visible_unknown=len(base),safe_samples=0,positive_novelty=0)
    for i,j in cells:
        q=xy[i,j]
        if any(dxy(q,v)<.45 for v in [*visited_map,p]):continue
        if not point_report(guard,q,t,STOP_MARGIN_M)['verified']:continue
        diag['safe_samples']+=1
        new=visible_frontier(g,res,(i,j),max_range)-base
        if len(new)<5:continue
        diag['positive_novelty']+=1
        ranges=np.linalg.norm(t-q,axis=1);k=int(np.argmin(ranges));delta=q-p
        score=len(new)/(1+float(dist[i,j]))
        goal=dict(x=float(q[0]),y=float(q[1]),yaw=float(math.atan2(delta[1],delta[0])),score=float(score),predicted_new_frontier_cells=len(new),known_path_length_m=float(dist[i,j]),strict_known_route=True,max_route_length_m=6.,clearance_threshold_m=1.,backtrack=False,selection_mode='VISIBLE_FRONTIER')
        out.append((score,rows[k]['frame_local_id'],float(ranges[k]),goal))
    selected=[]
    for _,tid,rng,c in sorted(out,key=lambda z:-z[0]):
        if any(dxy([c['x'],c['y']],[v['goals'][0]['x'],v['goals'][0]['y']])<.45 for v in selected):continue
        selected.append(dict(id=tid,goals=[c],hypothesis_length_m=None,frontier_target_range_m=rng,guide_mode='VISIBLE_FRONTIER'))
        if len(selected)>=limit:break
    diag.update(selected=len(selected),reason='OK' if selected else 'NO_VISIBLE_FRONTIER')
    return selected,diag
