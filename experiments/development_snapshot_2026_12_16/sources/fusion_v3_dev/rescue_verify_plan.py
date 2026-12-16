"""Conservative short observation viewpoints in measured SLAM space only."""
import math
import numpy as np
from scipy.sparse.csgraph import dijkstra
from rescue_mission_plan import graph, clearance


def distance(a,b):return float(np.linalg.norm(np.asarray(a[:2])-np.asarray(b[:2])))

def current_targets(feed):
    r=feed['result']; tr=r['tracking']
    if tr['pose_status']!='ok' or tr['pose_lookup'] not in ('exact','interpolated') or not all(r['sensor_status'].get(k)=='ok' for k in ('rgb','thermal','depth')):raise ValueError('TRACKER_INPUT_INVALID')
    out=[]
    for t in r['targets']:
        duplicate=tr['duplicate_frame'] and feed.get('same_as_last_unique') is True
        # Identical current images can establish visibility, never a new observation.
        if not t.get('observed_this_frame') and not duplicate:continue
        if t.get('state') not in ('RGB_THERMAL','MULTI_OBSERVATION_CONFIRMED') and not (duplicate and t.get('state')=='LOST_TEMPORARY'):continue
        p=t['position']['estimated_center']['odom']; image=t.get('image') or {}
        if p['frame_id']!='rescue_ugv/odom' or not {'rgb','thermal','depth'}<=set(image.get('sensors',[])) or image.get('range_m') is None:continue
        if not np.isfinite(p['xyz_m']).all() or not np.isfinite(image['range_m']) or not 0.1<=image['range_m']<=30:continue
        if t.get('motion_authorized') is not False:raise ValueError('TRACKER_FLAGS_INVALID')
        # Check raw inference in the current frame; a retained historical track alone is insufficient.
        box=image.get('bbox_uv'); raw=[c for c in r.get('candidates',[]) if c.get('thermal_support') is True and c.get('bbox_xyxy')]
        def iou(b):
            x0,y0,x1,y1=box;u0,v0,u1,v1=b; inter=max(0,min(x1,u1)-max(x0,u0))*max(0,min(y1,v1)-max(y0,v0));return inter/max(1e-9,(x1-x0)*(y1-y0)+(u1-u0)*(v1-v0)-inter)
        if not box or not any(iou(c['bbox_xyxy'])>=.45 for c in raw):continue
        if len(raw)>1:raise ValueError('MULTIPLE_RGB_THERMAL_CANDIDATES')
        out.append(t)
    return out

def confirmed(t,feed):
    o=t['observations']; v=t['verification']; c=v['criteria']
    return (not feed['result']['tracking']['duplicate_frame'] and t['state']=='MULTI_OBSERVATION_CONFIRMED' and v['confirmed'] is True and all(c.get(k) is True for k in ('min_observations','min_rgb_thermal_observations','min_time_span_s','viewpoint_change')) and o['valid_observation_count']>=3 and o['rgb_thermal_observation_count']>=2 and o['valid_time_span_s']>=1.5 and ((o['camera_baseline_m'] or 0)>=.5 or (o['viewpoint_spread_deg'] or 0)>=5))

def route_standoff(points,target,minimum):
    p=np.asarray(points,float); t=np.asarray(target[:2],float)
    if len(p)<2 or not np.isfinite(p).all():return False
    a=p[:-1,:2]; b=p[1:,:2]; d=b-a; u=np.clip(np.sum((t-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
    return bool(np.all(np.linalg.norm(a+u[:,None]*d-t,axis=1)>=minimum))

def viewpoints(g,res,origin,rot,pose,target,visited=()):
    g=np.asarray(g); origin=np.asarray(origin); rot=np.asarray(rot); pose=np.asarray(pose[:2]); target=np.asarray(target[:2]); initial=distance(pose,target)
    if initial<1.8:return []
    kc=clearance(g==0,res); oc=clearance((g==0)|(g==-1),res)
    y,x=np.indices(g.shape); xy=(np.stack((x,y),axis=-1)+.5)*res@rot.T+origin
    rng=np.linalg.norm(xy-target,axis=-1); minimum=max(1.8,initial-.15)
    mask=(g==0)&(kc>=.85)&(oc>=1.0)&(rng>=minimum)
    st=tuple(np.floor(((pose-origin)@rot)/res).astype(int)[::-1]);
    if not (0<=st[0]<g.shape[0] and 0<=st[1]<g.shape[1] and mask[st]):return []
    dist=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape)).reshape(g.shape)
    possible=np.argwhere(np.isfinite(dist)&(dist>=.65)&(dist<=2.5)&(oc>=1.38))
    result=[]; stride=max(1,round(.16/res))
    for i,j in possible:
        if i%stride or j%stride:continue
        p=xy[i,j]; baseline=distance(p,pose)
        if not .65<=baseline<=1.8 or rng[i,j]>initial+1.0 or any(distance(p,v)<.55 for v in visited):continue
        # Known occupied wall along proposed camera view is a rejection, not a visibility claim.
        n=max(2,int(rng[i,j]/res)); ray=p+(target-p)*np.linspace(0,max(0,1-.6/rng[i,j]),n)[:,None]
        cells=np.floor(((ray-origin)@rot)/res).astype(int); inside=(cells[:,0]>=0)&(cells[:,0]<g.shape[1])&(cells[:,1]>=0)&(cells[:,1]<g.shape[0]); cells=cells[inside]
        if not len(cells) or np.any(g[cells[:,1],cells[:,0]]>0):continue
        a=pose-target;b=p-target; angle=math.degrees(math.acos(float(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1))))
        result.append(dict(x=float(p[0]),y=float(p[1]),yaw=math.atan2(target[1]-p[1],target[0]-p[0]),travel_yaw=math.atan2(p[1]-pose[1],p[0]-pose[0]),obstacle_clearance_m=float(oc[i,j]),clearance_threshold_m=1.,strict_known_route=True,max_route_length_m=2.5,backtrack=False,baseline_m=baseline,viewpoint_change_deg=angle,score=angle+.8*baseline-.4*float(dist[i,j])))
    out=[]
    for v in sorted(result,key=lambda v:-v['score']):
        if any(distance((v['x'],v['y']),(a['x'],a['y']))<.4 for a in out):continue
        out.append(v)
        if len(out)>=8:break
    return out
