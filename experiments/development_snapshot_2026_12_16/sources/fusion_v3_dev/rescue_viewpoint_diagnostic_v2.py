#!/usr/bin/env python3
"""Simulation-only aerial detour guidance. Only local known-free waypoints; Nav2 checks still mandatory."""
import argparse, heapq, json, math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
import registration_geometry_v1 as geo
from rescue_viewpoint_diagnostic_v1 import graph

def multi_distance(mask, seeds, res):
    h,w=mask.shape; d=np.full(mask.shape,np.inf); q=[]
    for y,x in seeds:
        d[y,x]=0.; q.append((0.,int(y),int(x)))
    heapq.heapify(q)
    while q:
        a,y,x=heapq.heappop(q)
        if a>d[y,x]+1e-9:continue
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            yy,xx=y+dy,x+dx
            if not (0<=yy<h and 0<=xx<w and mask[yy,xx]):continue
            if dy and dx and not(mask[y,xx] and mask[yy,x]):continue
            b=a+res*math.hypot(dx,dy)
            if b+1e-9<d[yy,xx]:d[yy,xx]=b;heapq.heappush(q,(b,yy,xx))
    return d

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--geometry',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--target-id',default='A03');ap.add_argument('--pose',nargs=2,type=float);a=ap.parse_args()
    row,depth,g,res,org,rot=geo.load_capture(a.capture);r=json.loads(a.geometry.read_text())
    if r['status']!='GEOMETRY_CANDIDATE' or r['ground_truth_used'] is not False:raise RuntimeError('GEOMETRY_INVALID')
    pose=np.asarray(a.pose if a.pose is not None else json.loads((a.capture/'MAP_REPORT.json').read_text())['map_chassis_xyz'][:2],float)
    i=int(a.target_id.removeprefix('A'))-1
    if not 0<=i<len(row['candidates']):raise ValueError('target invalid')
    shift=np.asarray(r['world_from_map']['xy_m']);theta=math.radians(r['world_from_map']['yaw_deg']);target=geo.rotate(np.asarray(row['candidates'][i]['visible_surface_world_m'][:2])-shift,-theta)
    def lxy(c):return ((np.asarray(c)[...,::-1]+.5)*res)@rot.T+org
    def lcell(p):return np.floor(((np.asarray(p)-org)@rot)/res).astype(int)[::-1]
    clear=distance_transform_edt(np.pad(g==0,1,constant_values=False))[1:-1,1:-1]*res-res/math.sqrt(2)
    start=tuple(lcell(pose));local,par=graph((g==0)&(clear>=.85),start,res)
    cam=row['cameras']['depth'];fx,fy,cx,cy=cam['intrinsics'];v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60));z=depth[v,u]
    pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m']
    p=geo.rotate(pts[:,:2]-shift,-theta); floor=p[np.abs(pts[:,2])<=.20];obs=p[pts[:,2]>.35]
    if min(len(floor),len(obs))<100:raise RuntimeError('AERIAL_EVIDENCE_TOO_SMALL')
    step=.16;lo=np.floor(p.min(0)/step)*step; hi=np.ceil(p.max(0)/step)*step
    nx,ny=(np.ceil((hi-lo)/step).astype(int)+1)
    if max(nx,ny)>500:raise RuntimeError('AERIAL_GRID_TOO_LARGE')
    yy,xx=np.indices((ny,nx));q=np.c_[xx.ravel(),yy.ravel()]*step+lo
    fdist=cKDTree(floor).query(q)[0].reshape(ny,nx); odist=cKDTree(obs).query(q)[0].reshape(ny,nx)
    aerial_free=(fdist<=.20)&(odist>.15)
    # Known SLAM obstacles are also exclusion evidence in the guidance map.
    lc=np.floor(((q-org)@rot)/res).astype(int); inside=(lc[:,0]>=0)&(lc[:,0]<g.shape[1])&(lc[:,1]>=0)&(lc[:,1]<g.shape[0]); slamocc=np.zeros(len(q),bool);slamocc[inside]=g[lc[inside,1],lc[inside,0]]==100
    # The aerial camera can see the UGV itself. Local SLAM known-free evidence
    # may override aerial occlusion only near the verified robot pose, for guidance.
    localclear=np.zeros(len(q));localclear[inside]=clear[lc[inside,1],lc[inside,0]]
    robot_patch=(np.linalg.norm(q-pose,axis=1)<=1.25)&(localclear>=.85)
    aerial_free |= robot_patch.reshape(ny,nx)
    aerial_free &= ~slamocc.reshape(ny,nx)
    aclear=distance_transform_edt(np.pad(aerial_free,1,constant_values=False))[1:-1,1:-1]*step-step/math.sqrt(2)
    guide=aclear>=.45  # heuristic only; local clearance remains .85
    def axy(c):return np.asarray(c)[...,::-1]*step+lo
    def acell(p):return np.rint((np.asarray(p)-lo)/step).astype(int)[...,::-1]
    def inside_a(c):return 0<=c[0]<ny and 0<=c[1]<nx
    # Conservative 2D ray to target, ignoring the final victim-sized region.
    def ray(p, details=False):
        rr=float(np.linalg.norm(target-p)); ts=np.linspace(.36,max(.36,rr-.65),max(2,int(rr/.08)));cells=acell(p+(target-p)*ts[:,None]/max(rr,1e-9)); ok=(cells[:,0]>=0)&(cells[:,0]<ny)&(cells[:,1]>=0)&(cells[:,1]<nx)
        valid=np.zeros(len(cells),bool);valid[ok]=aerial_free[cells[ok,0],cells[ok,1]]
        blocked=float(1-valid.mean())
        if not details:return blocked
        observed=np.zeros(len(cells),bool); observed[ok]=np.minimum(fdist[cells[ok,0],cells[ok,1]],odist[cells[ok,0],cells[ok,1]])<=.20
        return blocked,float(1-observed.mean())
    gc=np.argwhere(guide);gp=axy(gc);rr=np.linalg.norm(gp-target,axis=1); seeds=[c for c,p in zip(gc[(rr>=1.5)&(rr<=4.5)],gp[(rr>=1.5)&(rr<=4.5)]) if ray(p)==0.]
    gd=multi_distance(guide,seeds,step);sc=acell(pose); initial=float(gd[tuple(sc)]) if inside_a(sc) else math.inf
    # No fabricated detour if aerial guidance cannot establish connectivity.
    choices=[];stride=max(1,round(.24/res));cells=np.argwhere(np.isfinite(local));coords=lxy(cells)
    if math.isfinite(initial):
        for c,p in zip(cells,coords):
            length=float(local[tuple(c)]); travel=float(np.linalg.norm(p-pose));rr=float(np.linalg.norm(p-target))
            if c[0]%stride or c[1]%stride or not(.4<=length<=5.5 and .35<=travel<=6 and 1.5<=rr<=8):continue
            k=acell(p)
            if not inside_a(k):continue
            remaining=float(gd[tuple(k)]);gain=initial-remaining
            if not math.isfinite(remaining) or gain<.35:continue
            block,unseen=ray(p,True);score=remaining+.15*length+.15*block
            choices.append(dict(cell_yx=c.tolist(),xy_m=p.tolist(),yaw_rad=float(math.atan2(target[1]-p[1],target[0]-p[0])),range_m=rr,grid_path_length_m=length,clearance_m=float(clear[tuple(c)]),aerial_ray_blocked_fraction=block,aerial_ray_unobserved_fraction=unseen,score=score,guide_remaining_m=remaining,guide_progress_m=gain))
    top=[]
    for c in sorted(choices,key=lambda v:v['score']):
        if any(np.linalg.norm(np.asarray(c['xy_m'])-v['xy_m'])<.65 for v in top):continue
        c['rank']=len(top)+1;top.append(c)
        if len(top)>=12:break
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(status='OFFLINE_VIEWPOINT_CANDIDATES' if top else 'NO_REACHABLE_VIEWPOINT',pose_xy_m=pose.tolist(),target_xy_m=target.tolist(),target_id=a.target_id,reachable_cells=int(np.isfinite(local).sum()),candidate_count=len(choices),guide_viewpoints=len(seeds),guide_start_remaining_m=initial if math.isfinite(initial) else None,viewpoints=top,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['aerial surface grid is heuristic only; .45 m guide radius versus .85 m local clearance; not a navigation costmap','local known-free evidence overrides possible robot self-occlusion within 1.25 m of pose','occlusion or overhead geometry can invalidate guidance','blocked fraction includes unobserved ray; no independent LOS confirmation','local SLAM and Nav2 must validate every motion','simulation only'])
    (a.out/'VIEWPOINT_REPORT.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('DETOUR_GUIDE',json.dumps(result,allow_nan=False),flush=True)
    # Show the heuristic global guidance, not an authorized path.
    img=np.full((ny,nx,3),[120,120,120],np.uint8);img[aerial_free]=[235,235,235];img[guide]=[190,220,240];img[np.isfinite(gd)]=[150,210,180]
    im=Image.fromarray(img[::-1]).resize((nx*3,ny*3),Image.Resampling.NEAREST);dr=ImageDraw.Draw(im)
    def mark(p,color,label):
        y,x=acell(p);u,v=int(x*3+1),int((ny-1-y)*3+1);dr.ellipse((u-5,v-5,u+5,v+5),fill=color);dr.text((u+7,v-5),label,fill=color)
    mark(target,'red','A03' if a.target_id=='A03' else a.target_id);mark(pose,'blue','robot')
    for c in top:mark(c['xy_m'],'purple',str(c['rank']))
    im.save(a.out/'VIEWPOINT_MAP.png')
if __name__=='__main__':main()
