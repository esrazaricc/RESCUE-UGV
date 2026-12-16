"""Known-free route guidance and arrival criteria. Simulation only, no motor API."""
import math
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import uniform_filter
from scipy.spatial.transform import Rotation
from rescue_mission_plan import graph, clearance
import rescue_verify_plan as vp
import rescue_frame_policy as fp

MIN_RANGE=1.8
MAX_RANGE=2.0

def minimum(initial):
    if initial>4: return max(3.5,initial-2.)
    return max(MIN_RANGE,initial-.75)

def near(t, pose, target):
    if t is None or target is None:return False
    r=t.get('image',{}).get('range_m')
    d=vp.distance(pose,target)
    return bool(r is not None and np.isfinite(r) and 0.1<=r<=MAX_RANGE and MIN_RANGE<=d<=MAX_RANGE)

def resume_confirmed(report,feed,poses):
    if report.get('status')!='SENSOR_MULTI_VIEW_CONFIRMED' or report.get('sensor_confirmed_count')!=1 or report.get('final_idle_verified') is not True or report.get('error') or report.get('stop_error'):raise ValueError('PREVIOUS_CONFIRMATION_OR_IDLE_NOT_VERIFIED')
    if any(v.get('odometry_stopped_verified') is not True or v.get('action_status') not in (4,5,6) for v in report['views']):raise ValueError('UNRESOLVED_VIEW')
    t=report['confirmed_track'];pos=t['position']['estimated_center']['odom'];c=fp.vec(pos['xyz_m'],3)
    if pos['frame_id']!='rescue_ugv/odom' or not poses:raise ValueError('ODOM_REFERENCE_MISSING')
    p=poses[-1];stamp=int(p['stamp_ns']);fs=int(feed['stamp_ns'])
    if not 0<fs<=stamp<=fs+2_500_000_000 or int(feed['result']['stamp_ns'])!=fs:raise ValueError('STALE_REFERENCE')
    return dict(stamp_ns=stamp,odom_pose=fp.vec(p['xyz'],3).tolist(),yaw=float(Rotation.from_quat(fp.vec(p['quat_xyzw'],4)).as_euler('xyz')[2]),hint_odom=c.tolist())

def plan(g,res,origin,rot,pose,target,visited,diag):
    g=np.asarray(g); origin=np.asarray(origin);rot=np.asarray(rot);p=np.asarray(pose[:2]);t=np.asarray(target[:2]);initial=vp.distance(p,t)
    m=minimum(initial);diag.update(range_m=initial,minimum_m=m,arrival_band_m=[MIN_RANGE,MAX_RANGE])
    kc=clearance(g==0,res);oc=clearance((g==0)|(g==-1),res)
    y,x=np.indices(g.shape);xy=(np.stack((x,y),axis=-1)+.5)*res@rot.T+origin;rng=np.linalg.norm(xy-t,axis=-1)
    st=tuple(np.floor((p-origin)@rot/res).astype(int)[::-1]);mask=(g==0)&(kc>=.85)&(oc>=1.)&(rng>=MIN_RANGE)
    if not(0<=st[0]<g.shape[0] and 0<=st[1]<g.shape[1] and mask[st]):diag['reason']='START_NOT_SAFE';return []
    G=graph(mask,np.ones(g.shape),res);sid=np.ravel_multi_index(st,g.shape);dist=dijkstra(G,indices=sid).reshape(g.shape)
    reachable=np.isfinite(dist);stops=reachable&(oc>=1.38)
    ends=stops&(rng<=MAX_RANGE)
    # For incomplete maps choose informative known-free staging locations, not an unknown path.
    # Unknown fraction in a square of radius 2m is a proxy, never motion permission.
    unknown=uniform_filter((g==-1).astype(float),size=max(3,int(4/res)|1),mode='constant',cval=1.)
    novelty=np.ones(g.shape,bool)
    for v in visited:novelty &= np.linalg.norm(xy-np.asarray(v[:2]),axis=-1)>=.55
    if ends.any():
        seeds=np.flatnonzero(ends.ravel());mode='KNOWN_ROUTE_TO_ARRIVAL'
    else:
        frontier=stops&novelty&(unknown>=.035)&(dist>=.65)
        # Cost of travel + distance to target, with information bonus. Allows detours.
        if frontier.any():
            objective=np.where(frontier,dist+1.5*rng-8.*unknown,np.inf)
            ix=int(np.argmin(objective));seeds=np.array([ix]);mode='FRONTIER_STAGING'
        else:
            closer=stops&novelty&(rng<initial-.25)
            if not closer.any():diag.update(reason='NO_SAFE_NEW_STAGING',nearest_known_stop_m=float(rng[stops].min()) if stops.any() else None);return []
            objective=np.where(closer,rng+.15*dist,np.inf);seeds=np.array([int(np.argmin(objective))]);mode='KNOWN_CLOSER_STAGING'
    costs=dijkstra(G,indices=seeds,min_only=True).reshape(g.shape);remaining=float(costs[st]);diag.update(mode=mode,known_arrival_exists=bool(ends.any()),nearest_known_stop_m=float(rng[stops].min()) if stops.any() else None,remaining_known_cost_m=remaining if np.isfinite(remaining) else None)
    # Locally enforce staged standoff along entire path, not just endpoint.
    local=mask&(rng>=m);local[st]=mask[st]
    ld=dijkstra(graph(local,np.ones(g.shape),res),indices=sid).reshape(g.shape)
    candidates=np.argwhere(stops&novelty&np.isfinite(ld)&(ld>=.45)&(ld<=2.5)&(rng>=m)&np.isfinite(costs)&(costs<remaining-.12))
    result=[];stride=max(1,round(.16/res))
    for i,j in candidates:
        # Preserve narrow arrival annulus at native resolution.
        if not ends[i,j] and (i%stride or j%stride):continue
        q=xy[i,j];b=vp.distance(p,q)
        if b<.35:continue
        gain=remaining-float(costs[i,j]);score=gain-.1*float(ld[i,j])+.4*float(unknown[i,j]);
        result.append(dict(x=float(q[0]),y=float(q[1]),yaw=math.atan2(t[1]-q[1],t[0]-q[0]),travel_yaw=math.atan2(q[1]-p[1],q[0]-p[0]),obstacle_clearance_m=float(oc[i,j]),clearance_threshold_m=1.,strict_known_route=True,max_route_length_m=2.5,backtrack=False,score=score,range_gain_m=initial-float(rng[i,j]),stage=mode))
    out=[]
    for v in sorted(result,key=lambda v:-v['score']):
        if any(vp.distance((v['x'],v['y']),(w['x'],w['y']))<.4 for w in out):continue
        out.append(v)
        if len(out)>=10:break
    diag.update(candidate_count=len(result),selected_count=len(out),reason='OK' if out else 'NO_SAFE_SEGMENT_TO_STAGING');return out
