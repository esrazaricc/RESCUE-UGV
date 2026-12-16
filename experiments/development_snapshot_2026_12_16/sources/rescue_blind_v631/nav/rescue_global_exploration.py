"""Sensor-only global exploration proposal. No ROS actions or motor commands.
Aerial obscured cells are hypotheses, not collision-free cells. A local proposal
must still pass live Nav2 + watchdog checks. Designed for offline replay.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import dijkstra
from rescue_mission_plan import graph, clearance
import registration_geometry_v1 as geo

STEP=.08
RADIUS=1.
KNOWN=.85
STOP=1.38


def build(cap,reg):
    row,depth,g,res,org,rot=geo.load_capture(cap)
    if reg['status']!='GEOMETRY_CANDIDATE' or reg['ground_truth_used'] is not False or reg['aerial_stamp_ns']!=row['stamps_ns']['depth']:raise ValueError('REGISTRATION_INVALID')
    cam=row['cameras']['depth'];fx,fy,cx,cy=cam['intrinsics'];v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60));z=depth[v,u]
    pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m']
    p=geo.rotate(pts[:,:2]-reg['world_from_map']['xy_m'],-math.radians(reg['world_from_map']['yaw_deg']))
    floor=p[np.abs(pts[:,2])<=.20]; obs=p[pts[:,2]>.35]
    if min(len(floor),len(obs))<100:raise ValueError('INSUFFICIENT_DEPTH')
    lo=np.floor(p.min(0)/STEP)*STEP;hi=np.ceil(p.max(0)/STEP)*STEP;nx,ny=np.rint((hi-lo)/STEP).astype(int)+1
    if max(nx,ny)>500:raise ValueError('GRID_LIMIT')
    yy,xx=np.indices((ny,nx));q=np.c_[xx.ravel(),yy.ravel()]*STEP+lo
    fd=cKDTree(floor).query(q)[0].reshape(ny,nx);od=cKDTree(obs).query(q)[0].reshape(ny,nx);cov=cKDTree(p).query(q)[0].reshape(ny,nx)
    ij=np.floor((q-org)@rot/res).astype(int);inside=(ij[:,0]>=0)&(ij[:,0]<g.shape[1])&(ij[:,1]>=0)&(ij[:,1]<g.shape[0]);vals=np.full(len(q),-1);vals[inside]=g[ij[inside,1],ij[inside,0]];vals=vals.reshape(ny,nx)
    # Measured ground occupancy is a hard constraint. Unknown under an aerial
    # surface is not assumed free: high penalty, and never in executable prefix.
    potential=((cov<=.25)|(vals==0))&(vals<=0)
    free=(vals==0)|((fd<=.16)&(od>.15)&(vals==-1))
    risk=np.where(vals==0,1.,np.where(free,2.5,12.))
    hard_clear=clearance(potential,STEP)
    conservative_clear=clearance(potential&((od>.15)|(vals==0)),STEP)
    return dict(g=g,res=res,org=org,rot=rot,lo=lo,q=q.reshape(ny,nx,2),vals=vals,risk=risk,hard_clear=hard_clear,conservative_clear=conservative_clear,free=free)


def solve(m,pose,target,visited=(),strict=True):
    g,res,org,rot,lo,q,vals=(m[k] for k in ('g','res','org','rot','lo','q','vals'))
    p=np.asarray(pose[:2]);t=np.asarray(target[:2]);h,w=vals.shape
    gc=m['conservative_clear' if strict else 'hard_clear'];r=np.linalg.norm(q-t,axis=2)
    mask=(gc>=RADIUS)&(r>=1.8); start=tuple(np.rint((p-lo)/STEP).astype(int)[::-1]); report={'mode':'CONSERVATIVE_AERIAL' if strict else 'OCCLUSION_HYPOTHESIS','full_hypothesis':False,'motion_authorized':False,'goals':[],'guide_xy_m':[]}
    if not(0<=start[0]<h and 0<=start[1]<w and mask[start]):return report|{'status':'GLOBAL_START_NOT_SAFE'}
    G=graph(mask,m['risk'],STEP);sid=np.ravel_multi_index(start,(h,w));reach=np.isfinite(dijkstra(G,indices=sid).reshape(h,w));ends=reach&mask&(gc>=STOP)&(r<=2.)
    report['full_hypothesis']=bool(ends.any());stops=reach&mask&(gc>=STOP)
    report['nearest_hypothesis_stop_m']=float(r[stops].min()) if stops.any() else None
    if not ends.any():return report|{'status':'NO_COMPLETE_GLOBAL_HYPOTHESIS'}
    costs,pr,_=dijkstra(G,indices=np.flatnonzero(ends.ravel()),min_only=True,return_predecessors=True);costs=costs.reshape(h,w)
    ix=sid;path=[]
    for _ in range(h*w):
        iy,ij=np.unravel_index(ix,(h,w));path.append(q[iy,ij]);n=int(pr[ix]);
        if n<0:break
        ix=n
    path=np.asarray(path);report.update(guide_xy_m=path.tolist(),weighted_cost=float(costs[start]),path_length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),uncertain_path_fraction=float(np.mean([not m['free'][tuple(np.rint((x-lo)/STEP).astype(int)[::-1])] for x in path])))
    # Local prefixes are computed on the unresampled SLAM map. No unknown or aerial-only cells.
    kc=clearance(g==0,res);oc=clearance(g<=0,res); yy,xx=np.indices(g.shape);xy=(np.stack((xx,yy),axis=-1)+.5)*res@rot.T+org; rng=np.linalg.norm(xy-t,axis=2)
    lm=(g==0)&(kc>=KNOWN)&(oc>=RADIUS)&(rng>=1.8);ls=tuple(np.floor((p-org)@rot/res).astype(int)[::-1]);
    if not(0<=ls[0]<g.shape[0] and 0<=ls[1]<g.shape[1] and lm[ls]):return report|{'status':'LOCAL_START_NOT_SAFE'}
    ld=dijkstra(graph(lm,np.ones(g.shape),res),indices=np.ravel_multi_index(ls,g.shape)).reshape(g.shape)
    unknown=uniform_filter((g==-1).astype(float),size=max(3,int(4/res)|1),mode='constant',cval=1.)
    cells=np.argwhere(np.isfinite(ld)&(ld>=.55)&(ld<=5.5)&(oc>=STOP));stride=max(1,round(.24/res));cells=cells[(cells[:,0]%stride==0)&(cells[:,1]%stride==0)]
    out=[]
    for i,j in cells:
        x=xy[i,j];gi=tuple(np.rint((x-lo)/STEP).astype(int)[::-1]);
        if not(0<=gi[0]<h and 0<=gi[1]<w and np.isfinite(costs[gi])):continue
        if any(np.linalg.norm(x-np.asarray(v[:2]))<.65 for v in visited):continue
        gain=float(costs[start]-costs[gi]);
        if gain<.45:continue
        # Prefer progress toward a complete hypothesis, with visible unknown exploration gain.
        info=float(unknown[i,j]);score=gain-.25*float(ld[i,j])+2.*info
        out.append(dict(x=float(x[0]),y=float(x[1]),yaw=math.atan2(t[1]-x[1],t[0]-x[0]),global_cost_gain=gain,unknown_fraction_proxy=info,known_path_length_m=float(ld[i,j]),obstacle_clearance_m=float(oc[i,j]),score=score,strict_known_route=True,max_route_length_m=6.,backtrack=False,clearance_threshold_m=1.))
    selected=[]
    for v in sorted(out,key=lambda z:-z['score']):
        if any(math.hypot(v['x']-u['x'],v['y']-u['y'])<.55 for u in selected):continue
        selected.append(v)
        if len(selected)>=8:break
    report.update(goals=selected,status='KNOWN_PREFIX_PROPOSALS' if selected else 'NO_KNOWN_PREFIX')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--registration',type=Path,required=True);ap.add_argument('--target',nargs=2,type=float,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    reg=json.loads(args.registration.read_text());p=json.loads((args.capture/'MAP_REPORT.json').read_text())['map_chassis_xyz'];m=build(args.capture,reg)
    r=dict(pose_xy_m=p[:2],target_xy_m=args.target,results=[solve(m,p,args.target,strict=s) for s in (True,False)],motion_authorized=False,registration_validated=False,ground_truth_used=False)
    args.out.write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps([{k:v for k,v in z.items() if k!='guide_xy_m'} for z in r['results']],indent=2))
if __name__=='__main__':main()
