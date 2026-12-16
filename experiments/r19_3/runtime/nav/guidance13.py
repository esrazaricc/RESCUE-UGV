"""R13. Advisory reachable-view graph. Never sends navigation commands."""
import math,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import dijkstra
from mission_exploration_policy import visible_frontier
from rescue_mission_plan import graph
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M

def inventory():
    f=Path(__import__('os').environ['R19_QUEUE'])
    rows=json.loads(f.read_text())['candidates']
    if not rows or len(set(t['id'] for t in rows))!=len(rows):raise ValueError('INVALID_QUEUE')
    for t in rows:
        if len(t['map_hint'])!=2 or not np.isfinite([*t['map_hint'],t['radius_m']]).all() or t['radius_m']<=0:raise ValueError('INVALID_HINT')
    return rows

def buffer(t):
    return 1.8+t['radius_m']+STOP_MARGIN_M

def outside(path,targets):
    pts=np.asarray(path,float)
    if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<2 or not np.isfinite(pts).all():return False
    v=np.diff(pts,axis=0)
    for t in targets:
        a=pts[:-1]-t['map_hint']
        u=np.clip(-np.sum(a*v,axis=1)/np.maximum(1e-14,np.sum(v*v,axis=1)),0,1)
        if np.min(np.linalg.norm(a+v*u[:,None],axis=1))<buffer(t):return False
    return True

def rank(a,m,targets,visited,cost,stats):
    g=a['grid']
    r=float(a['resolution'])
    if m['frame_id']!='map' or g.size>250000:raise ValueError('MAP_UNSUPPORTED')
    p=np.array(m['map_chassis_xyz'][:2])
    guard=MapGuard(g,r,a['origin_xyz'][:2],Rotation.from_quat(a['origin_quaternion']).as_euler('xyz')[2])
    y,x=np.indices(g.shape)
    xy=(np.stack([x,y],axis=-1)+.5)*r@guard.rot.T+guard.origin
    ij=tuple(np.floor((p-guard.origin)@guard.rot/r).astype(int)[::-1])
    clear=guard.known-r*math.sqrt(2)
    mask=(g==0)&(clear>=1.)
    for t in targets:mask &= np.linalg.norm(xy-t['map_hint'],axis=2)>=buffer(t)+r
    if not all(0<=i<n for i,n in zip(ij,g.shape)) or not mask[ij]:
        stats['hold']='START_OR_UNCERTAINTY'
        return []
    net=graph(mask,1+.12/np.maximum(clear,.1),r)
    def distances(cell):
        return dijkstra(net,indices=np.ravel_multi_index(cell,g.shape)).reshape(g.shape)
    dist=distances(ij)
    supported=np.isfinite(dist)&(clear>=1.55)
    base=visible_frontier(g,r,ij)
    near=np.linalg.norm(xy-p,axis=2)
    local=[]
    for i,j in np.argwhere(supported&(near>=.7)&(near<=1.4)):
        b=xy[i,j]
        if any(math.dist(b,h[:2])<.52 for h in visited):continue
        if cost is not None and cost.clearance(b)<1.30:continue
        if not guard.check([p,b]) or not outside([p,b],targets):continue
        if not point_report(guard,b,[],STOP_MARGIN_M)['verified']:continue
        local.append((i,j))
    stats.update(local=len(local),queue=[],mode='GLOBAL_VIEW_LOCAL_STAGE')
    if not local:return []
    stride=max(1,round(.4/r))
    pool=supported&(dist>.75)
    sampled=pool&(x%stride==0)&(y%stride==0)
    if not sampled.any():sampled=pool
    if not sampled.any():return []
    from ray19 import visibility
    gain={}
    shortlist=[]
    for t in sorted(targets,key=lambda z:math.dist(z['map_hint'],p)):
        q=np.asarray(t['map_hint'])
        gap=np.linalg.norm(xy-q,axis=2)
        score=gap+.19*dist
        ids=np.flatnonzero(sampled)
        top=ids[np.argsort(score.ravel()[ids])[:60]]
        best=None
        for k in top:
            cell=np.unravel_index(k,g.shape)
            if any(math.dist(xy[cell],v[:2])<.55 for v in visited):continue
            if cell not in gain:gain[cell]=len(visible_frontier(g,r,cell)-base)
            if gap[cell]>=math.dist(p,q)-.2 and gain[cell]<5:continue
            value=score[cell]-.012*min(gain[cell],100)
            sight=visibility(g,r,guard.rot,guard.origin,xy[cell],t)
            value+=.85*sight['blocked']+1.2*sight['unknown_fraction']
            if sight["blocked"]==3 and gain[cell]<5:continue
            key=(sight["blocked"]==3,value)
            if best is None or key<best[3]:best=(value,cell,sight,key)
        if best is None:
            stats['queue'].append(dict(id=t['id'],state='DEFERRED'))
            continue
        cell=best[1]
        stats['queue'].append(dict(id=t['id'],view=xy[cell].tolist(),gain=gain[cell],score=float(best[0]),sight=best[2]))
        shortlist.append((float(best[0]),t,cell,best[2]))
    for _,t,cell,sight in sorted(shortlist,key=lambda item:item[0]):
        q=np.asarray(t['map_hint'])
        if 'selected' in stats:continue
        back=distances(cell)
        choices=[]
        for i,j in local:
            if back[i,j]>back[ij]-.20:continue
            b=xy[i,j]
            choices.append((float(back[i,j]+.12*dist[i,j]-.08*min(2,clear[i,j])),
                            [*b.tolist(),math.atan2(*(b-p)[::-1])]))
        goals=[]
        for _,b in sorted(choices):
            if all(math.dist(b[:2],h[:2])>.32 for h in goals):goals.append(b)
            if len(goals)==4:break
        if goals:
            stats.update(purpose="FRONTIER_ONLY" if sight["state"]!="CLEAR_2D" else "VIEW_PROPOSAL",view_sight=sight,selected=t['id'],range_m=round(math.dist(q,p),3))
            result=goals
    return result if 'selected' in stats else []
