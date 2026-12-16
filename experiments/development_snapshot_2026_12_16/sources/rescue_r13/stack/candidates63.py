import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
from rescue_local_policy import MapGuard
from staging_heading_policy import arrival_heading
from stop_region_policy import point_report,STOP_MARGIN_M
from mission_exploration_policy import visible_frontier

class Cost:
    def __init__(self,g,res,origin):
        self.g,self.res,self.origin=g,res,np.array(origin)
        if g.ndim!=2 or not g.size or not np.isfinite(res) or res<=0:raise ValueError('INVALID_COSTMAP')
        self.dist=(distance_transform_edt(g!=254)-math.sqrt(2))*res if np.any(g==254) else np.full(g.shape,np.inf)
    def clearance(self,p):
        x,y=np.floor((np.array(p[:2])-self.origin)/self.res).astype(int)
        if not (0<=y<len(self.g) and 0<=x<self.g.shape[1]) or self.g[y,x]>=253:return 0.
        return max(0.,float(self.dist[y,x]))

def proposals(a,m,visited,cost,stats):
    if m['frame_id']!='map':raise ValueError('MAP_FRAME')
    yaw=float(Rotation.from_quat(a['origin_quaternion']).as_euler('xyz')[2])
    pose=[*m['map_chassis_xyz'][:2],float(Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2])]
    grid=a['grid']; res=float(a['resolution'])
    guard=MapGuard(grid,res,a['origin_xyz'][:2],yaw)
    def cell(p):
        x,y=np.floor((np.asarray(p[:2])-guard.origin)@guard.rot/res).astype(int)
        return (y,x)
    current=visible_frontier(grid,res,cell(pose))
    stats.update(known_m2=round(float((grid>=0).sum()*res**2),3),free_m2=round(float((grid==0).sum()*res**2),3),rejections={})
    def reject(s):
        d=stats['rejections'];d[s]=d.get(s,0)+1
    pool=[]
    seen=set()
    for radius in (1.48,1.26,1.04,.82,.66):
        for th in np.arange(48)*math.tau/48:
            p=[pose[0]+radius*math.cos(th),pose[1]+radius*math.sin(th)]
            ij=cell(p)
            if ij in seen:continue
            seen.add(ij)
            if any(math.dist(p,v)<.65 for v in visited):reject('visited');continue
            clear=cost.clearance(p) if cost else 2.
            if clear<1.30:reject('costmap');continue
            if not point_report(guard,p,[],STOP_MARGIN_M)['verified'] or not guard.check([pose[:2],p]):
                reject('slam');continue
            gain=len(visible_frontier(grid,res,ij)-current)
            if not gain:reject('no_gain');continue
            turn=abs(math.remainder(th-pose[2],math.tau))
            score=gain*min(1.,clear/1.55)/(1+.25*radius+.33*turn)
            pool.append((score,[*p,arrival_heading([pose[:2],p])]))
    goals=[]
    for score,g in sorted(pool,reverse=True):
        if not any(math.dist(h[:2],g[:2])<.35 for h in goals):goals.append(g)
        if len(goals)>=8:break
    stats.update(sampled=len(seen),eligible=len(pool),selected=len(goals))
    return pose,goals

def corrected(result,goal,previous):
    if previous or result.get('status')!='BLOCKED' or result.get('reason')!='RuntimeError: REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE':return
    theta=result.get('nav_tangent_rad')
    if theta is not None and math.isfinite(theta):return [*goal[:2],theta]

def transit(a,m,visited,failed,cost,stats):
    """Rank short staging points by remaining grid distance to a frontier view.
    The distance field is only a heuristic. Every motion needs live Supervisor acceptance."""
    from frontier_selector import mission_report
    from rescue_mission_plan import graph
    from scipy.sparse.csgraph import dijkstra
    g=a['grid'];res=float(a['resolution']);org=np.asarray(a['origin_xyz'][:2])
    yaw=float(Rotation.from_quat(a['origin_quaternion']).as_euler('xyz')[2])
    guard=MapGuard(g,res,org,yaw)
    pose=[*m['map_chassis_xyz'][:2],float(Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2])]
    if m['frame_id']!='map':raise ValueError('MAP_FRAME')
    def cell(p):
        x,y=np.floor((np.asarray(p[:2])-org)@guard.rot/res).astype(int)
        return y,x
    src=cell(pose)
    if not (0<=src[0]<len(g) and 0<=src[1]<g.shape[1]):return []
    remote=mission_report(g,res,org,guard.rot,pose,[])['alternatives']
    mask=(g==0)&(guard.obs>=1.)&(guard.known>=math.hypot(.58,.57)+res/4)
    views=[cell(o['pose']) for o in remote if mask[cell(o['pose'])]]
    stats.update(remote_views=len(views),transition_count=0)
    if not views or not mask[src]:return []
    G=graph(mask,np.ones(g.shape),res)
    idx=[int(y*g.shape[1]+x) for y,x in views]
    field=dijkstra(G,indices=idx,min_only=True).reshape(g.shape)
    if not np.isfinite(field[src]):return []
    stats['distance_to_view_m']=round(float(field[src]),3)
    yy,xx=np.nonzero(mask & (field<=field[src]-.20))
    pool=[]
    for y,x in zip(yy,xx):
        xy=(org+guard.rot@((np.array([x,y])+.5)*res)).tolist()
        d=math.dist(xy,pose[:2])
        if not .60<=d<=1.49 or any(math.dist(xy,v)<.35 for v in failed):continue
        if any(math.dist(xy,v)<.45 for v in visited):continue
        if cost and cost.clearance(xy)<1.30:continue
        if not point_report(guard,xy,[],STOP_MARGIN_M)['verified'] or not guard.check([pose[:2],xy]):continue
        if cost and any(cost.clearance(p)<1.0 for p in np.linspace(pose[:2],xy,1+math.ceil(d/.04))):continue
        th=arrival_heading([pose[:2],xy])
        penalty=.12*abs(math.remainder(th-pose[2],math.tau))
        pool.append((field[y,x]+penalty,[*xy,th]))
    goals=[]
    for _,goal in sorted(pool):
        if all(math.dist(goal[:2],v[:2])>=.24 for v in goals):goals.append(goal)
        if len(goals)>=6:break
    stats['transition_count']=len(goals)
    return goals
