#!/usr/bin/env python3
"""Sensor-only global cost guidance; no motion. Unknown cells are hypothesis only."""
import json, math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import registration_geometry_v1 as geo

RADIUS=1.0
STOP=1.30
KNOWN=.85
STEP=.08

def require(ok,why):
    if not ok: raise RuntimeError(why)

def read(p): return json.loads(Path(p).read_text())
def write(p,r): Path(p).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def dist(a,b):return float(np.linalg.norm(np.asarray(a[:2])-np.asarray(b[:2])))
def clearance(mask,step):return distance_transform_edt(np.pad(mask,1,constant_values=False))[1:-1,1:-1]*step-step/math.sqrt(2)

def graph(mask,weight,step):
    """8-connected graph with no diagonal corner cutting, weighted by cell traversal cost."""
    h,w=mask.shape; ids=np.arange(h*w).reshape(h,w); src=[]; dst=[]; costs=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        y,x=np.indices((h,w)); yy=y+dy;xx=x+dx
        valid=(yy>=0)&(yy<h)&(xx>=0)&(xx<w); y=y[valid];x=x[valid];yy=yy[valid];xx=xx[valid]
        valid=mask[y,x]&mask[yy,xx]
        if dx and dy:valid &= mask[y,xx]&mask[yy,x]
        y,x,yy,xx=(v[valid] for v in (y,x,yy,xx))
        a,b=ids[y,x],ids[yy,xx]; c=step*math.hypot(dx,dy)*(weight[y,x]+weight[yy,xx])/2
        src.extend((a,b));dst.extend((b,a));costs.extend((c,c))
    return coo_matrix((np.concatenate(costs),(np.concatenate(src),np.concatenate(dst))),shape=(h*w,h*w)).tocsr()

def supported(e):
    require(e.get('status')=='AERIAL_EVIDENCE_JOIN_COMPLETE','AERIAL_EVIDENCE_INCOMPLETE')
    require(all(e.get(k) is False for k in ('registration_validated','localization_validated','motion_authorized')),'EVIDENCE_FLAGS')
    result=[]
    for c in e['candidates']:
        if c.get('status')!='RGB_THERMAL_DEPTH_SUPPORTED' or not all(c.get(k) is True for k in ('rgb_support','thermal_support','depth_valid')):continue
        if not all(c.get(k) is False for k in ('registration_validated','localization_validated','motion_authorized')):continue
        if not (.5<=float(c['thermal_bbox_iou'])<=1 and 0<=float(c['confidence'])<=1):continue
        require(len(c['world_xy_m'])==len(c['candidate_map_xy_m'])==2 and np.isfinite(c['world_xy_m']+c['candidate_map_xy_m']).all(),'INVALID_TARGET')
        result.append(c)
    require(len({c['frame_local_id'] for c in result})==len(result),'DUPLICATE_ID')
    return result

def plan(cap,reg,targets,visited=(),preferred=None):
    row,depth,g,res,org,rot=geo.load_capture(cap); r=read(reg)
    require(r['status']=='GEOMETRY_CANDIDATE' and r['ground_truth_used'] is False and r['aerial_stamp_ns']==row['stamps_ns']['rgb'],'GEOMETRY_OR_STAMP_INVALID')
    pose=np.array(read(cap/'MAP_REPORT.json')['map_chassis_xyz'][:2]); shift=np.array(r['world_from_map']['xy_m']);theta=math.radians(r['world_from_map']['yaw_deg'])
    cam=row['cameras']['depth'];fx,fy,cx,cy=cam['intrinsics'];v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60));z=depth[v,u];pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m'];p=geo.rotate(pts[:,:2]-shift,-theta)
    floor=p[np.abs(pts[:,2])<=.20];obs=p[pts[:,2]>.35];require(min(len(floor),len(obs))>=100,'INSUFFICIENT_DEPTH')
    lo=np.floor(p.min(0)/STEP)*STEP;hi=np.ceil(p.max(0)/STEP)*STEP;nx,ny=np.rint((hi-lo)/STEP).astype(int)+1;require(2<=min(nx,ny) and max(nx,ny)<=500,'GRID_BOUNDS')
    yy,xx=np.indices((ny,nx));q=np.c_[xx.ravel(),yy.ravel()]*STEP+lo
    fd=cKDTree(floor).query(q)[0].reshape(ny,nx);od=cKDTree(obs).query(q)[0].reshape(ny,nx);coverage=cKDTree(p).query(q)[0].reshape(ny,nx)
    lc=np.floor(((q-org)@rot)/res).astype(int);inside=(lc[:,0]>=0)&(lc[:,0]<g.shape[1])&(lc[:,1]>=0)&(lc[:,1]<g.shape[0]);vals=np.full(len(q),-1);vals[inside]=g[lc[inside,1],lc[inside,0]];vals=vals.reshape(ny,nx)
    # Ground free may contradict an overhead return; use it for guidance only.
    blocked=((od<=.15)&(vals!=0))|((vals!=0)&(vals!=-1))
    free=((fd<=.20)|(vals==0))&~blocked
    # Limit uncertain guidance to aerial coverage envelope, never drive into unknown.
    hypoth=(~blocked)&((coverage<=.50)|(vals==0))
    gc=clearance(hypoth,STEP);gm=gc>=RADIUS
    weight=np.where(free,1.,4.)
    def global_cell(xy):return np.rint((np.asarray(xy)-lo)/STEP).astype(int)[...,::-1]
    start=tuple(global_cell(pose));require(0<=start[0]<ny and 0<=start[1]<nx,'POSE_OUTSIDE_AERIAL')
    # Local movement has stricter known-free footprint plus separate occupied clearance.
    kc=clearance(g==0,res);oc=clearance((g==0)|(g==-1),res);lm=(g==0)&(kc>=KNOWN)&(oc>=RADIUS)
    lstart=tuple(np.floor(((pose-org)@rot)/res).astype(int)[::-1]);require(0<=lstart[0]<g.shape[0] and 0<=lstart[1]<g.shape[1],'POSE_OUTSIDE_SLAM')
    L=graph(lm,np.ones(g.shape),res);ld=dijkstra(L,indices=np.ravel_multi_index(lstart,g.shape)).reshape(g.shape) if lm[lstart] else np.full(g.shape,np.inf)
    cells=np.argwhere(np.isfinite(ld)&(ld>=.45)&(ld<=5.5)&(oc>=STOP+.08)); stride=max(1,round(.24/res));cells=cells[(cells[:,0]%stride==0)&(cells[:,1]%stride==0)]
    coords=((cells[:,::-1]+.5)*res)@rot.T+org;ci=global_cell(coords);ok=(ci[:,0]>=0)&(ci[:,0]<ny)&(ci[:,1]>=0)&(ci[:,1]<nx);cells,coords,ci=cells[ok],coords[ok],ci[ok]
    plans=[]
    for c in targets:
        target=np.asarray(c['candidate_map_xy_m']);rr=np.linalg.norm(q-target,axis=1).reshape(ny,nx)
        # Exclude the target vicinity from the global hypothesis path.
        mask=gm&(rr>=1.5);Gtarget=graph(mask,weight,STEP)
        seeds=np.flatnonzero((mask&(gc>=STOP)&(rr<=3.5)).ravel());
        base=dict(id=c['frame_local_id'],world_xy_m=c['world_xy_m'],xy_m=target.tolist(),confidence=c['confidence'],status='NO_GLOBAL_HYPOTHESIS',remaining_cost=None,goals=[],guide_xy_m=[])
        if not mask[start]:plans.append(base);continue
        # Reachable component from start: only this component can supply hypothesis destinations.
        reachable=np.isfinite(dijkstra(Gtarget,indices=np.ravel_multi_index(start,(ny,nx))).reshape(ny,nx))
        ends=reachable&mask&(gc>=STOP)&(rr<=3.5)
        full=bool(ends.any())
        if not full:
            stops=reachable&mask&(gc>=STOP)
            if not stops.any():plans.append(base);continue
            closest=float(rr[stops].min())
            if float(rr[start])-closest<.35:plans.append(base);continue
            ends=stops&(rr<=closest+.20)
        seeds=np.flatnonzero(ends.ravel())
        d,pr,_=dijkstra(Gtarget,indices=seeds,min_only=True,return_predecessors=True);d=d.reshape(ny,nx);initial=float(d[start]);
        if not np.isfinite(initial):plans.append(base);continue
        base['full_hypothesis']=full
        base['nearest_hypothesis_stop_m']=float(rr[ends].min())
        ix=np.ravel_multi_index(start,(ny,nx));path=[]
        for _ in range(ny*nx):
            path.append((lo+np.array(np.unravel_index(ix,(ny,nx))[::-1])*STEP).tolist());n=int(pr[ix]);
            if n<0:break
            ix=n
        base.update(status='NO_VERIFIABLE_SEGMENT',remaining_cost=initial,guide_xy_m=path)
        patharr=np.asarray(path); nearpath,nearestidx=cKDTree(patharr).query(coords)
        for lc0,xy,gi,pdist,pidx in zip(cells,coords,ci,nearpath,nearestidx):
            rem=float(d[tuple(gi)]);gain=initial-rem; length=float(ld[tuple(lc0)])
            if not np.isfinite(rem) or gain<.35 or dist(xy,target)<1.5 or dist(xy,pose)<.4 or any(dist(xy,v)<.6 for v in visited):continue
            # Prefer progress along global remaining weighted cost; no Euclidean progress requirement.
            # Keep candidate near selected route rather than switching corridors every segment.
            if pdist>.65:continue
            ahead=patharr[min(len(path)-1,int(pidx)+8)]
            yaw=math.atan2(target[1]-xy[1],target[0]-xy[0]) if rem<2 else math.atan2(ahead[1]-xy[1],ahead[0]-xy[0])
            base['goals'].append(dict(x=float(xy[0]),y=float(xy[1]),yaw=yaw,travel_yaw=math.atan2(xy[1]-pose[1],xy[0]-pose[0]),euclidean_m=dist(xy,pose),obstacle_clearance_m=float(oc[tuple(lc0)]),clearance_threshold_m=RADIUS,backtrack=False,is_frontier_cell=False,goal_yaw_selects_camera_view=True,score=gain-.15*length,view_score=0.,unknown_gain=0.,visual_gain=0.,aerial_hint_id=c['frame_local_id'],aerial_hint_distance_m=dist(xy,target),aerial_hint_progress_m=dist(pose,target)-dist(xy,target),aerial_hint_view_error_deg=0.,aerial_selection_mode='GLOBAL_COST_GUIDE',strict_known_route=True,max_route_length_m=6.,global_cost_gain=gain,local_length_m=length))
        goals=[]
        for v in sorted(base['goals'],key=lambda x:-x['score']):
            if any(dist((v['x'],v['y']),(t['x'],t['y']))<.5 for t in goals):continue
            goals.append(v)
            if len(goals)>=12:break
        base['goals']=goals
        if goals:base['status']='SEGMENT_CANDIDATES'
        plans.append(base)
    eligible=[p for p in plans if p['goals']];eligible.sort(key=lambda p:(not p['full_hypothesis'],0 if preferred is not None and dist(p['world_xy_m'],preferred)<=.5 else 1,p['remaining_cost']+p['nearest_hypothesis_stop_m'],p['nearest_hypothesis_stop_m'],-p['confidence']))
    return dict(status='PLAN_READY' if eligible else 'NO_GLOBAL_SEGMENT',pose_xy_m=pose.tolist(),targets=plans,order=[p['id'] for p in eligible],local_start_clearance_m=float(oc[lstart]),local_start_known_clearance_m=float(kc[lstart]),global_start_clearance_m=float(gc[start]),registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['Global unknown is a cost hypothesis, never a motion permission','Local grid candidates require live Nav2 safety preflight','No simulator geometry used','Aerial calibration and association provisional','First detection is not confirmed rescue'])
