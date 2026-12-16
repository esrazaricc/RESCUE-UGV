#!/usr/bin/env python3
"""Simulation-only local known-free exploration toward an aerial hint.
Unknown cells are observation targets, never traversable cells. No ROS action here.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
import registration_geometry_v1 as geo
from rescue_viewpoint_diagnostic_v1 import graph

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--geometry',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--target-id',default='A03');a=ap.parse_args()
    row,depth,g,res,org,rot=geo.load_capture(a.capture);r=json.loads(a.geometry.read_text());meta=json.loads((a.capture/'MAP_REPORT.json').read_text())
    if r['status']!='GEOMETRY_CANDIDATE' or r['ground_truth_used'] is not False or r['aerial_stamp_ns']!=row['stamps_ns']['rgb']:raise RuntimeError('GEOMETRY_INVALID_OR_STALE')
    pose=np.array(meta['map_chassis_xyz'][:2],float);idx=int(a.target_id.removeprefix('A'))-1
    if not 0<=idx<len(row['candidates']):raise RuntimeError('TARGET_INVALID')
    shift=np.array(r['world_from_map']['xy_m']);theta=math.radians(r['world_from_map']['yaw_deg']);target=geo.rotate(np.array(row['candidates'][idx]['visible_surface_world_m'][:2])-shift,-theta)
    if not np.isfinite(np.r_[pose,target,res]).all() or res<=0:raise RuntimeError('NONFINITE_INPUT')
    h,w=g.shape
    def xy(c):return ((np.asarray(c)[...,::-1]+.5)*res)@rot.T+org
    def cell(p):return np.floor(((np.asarray(p)-org)@rot)/res).astype(int)[...,::-1]
    clear=distance_transform_edt(np.pad(g==0,1,constant_values=False))[1:-1,1:-1]*res-res/math.sqrt(2)
    start=tuple(cell(pose));local,parents=graph((g==0)&(clear>=.85),start,res)
    initial=float(np.linalg.norm(pose-target));cells=np.argwhere(np.isfinite(local));coords=xy(cells);stride=max(1,round(.24/res))
    cam=row['cameras']['depth'];fx,fy,cx,cy=cam['intrinsics'];v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60));z=depth[v,u];pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m'];obs=geo.rotate(pts[pts[:,2]>.35,:2]-shift,-theta);allpts=geo.rotate(pts[:,:2]-shift,-theta);ot=cKDTree(obs);at=cKDTree(allpts)
    # Ray fan: unknown cells can be observed only when reached before any known obstacle.
    offsets=np.deg2rad(np.linspace(-35,35,29));rays=np.arange(.36,4.51,res/2)
    choices=[]
    for c,p in zip(cells,coords):
        length=float(local[tuple(c)]);travel=float(np.linalg.norm(p-pose));rr=float(np.linalg.norm(p-target));gain=initial-rr
        if c[0]%stride or c[1]%stride or not(.4<=length<=5.5 and .35<=travel<=6 and 1.5<=rr<=8 and gain>=.25):continue
        yaw=math.atan2(target[1]-p[1],target[0]-p[0]);aangles=yaw+offsets; directions=np.c_[np.cos(aangles),np.sin(aangles)];rc=cell(p+directions[:,None,:]*rays[None,:,None]);valid=(rc[...,0]>=0)&(rc[...,0]<h)&(rc[...,1]>=0)&(rc[...,1]<w);vals=np.full(valid.shape,100);vals[valid]=g[rc[...,0][valid],rc[...,1][valid]];first=vals!=0;hits=set()
        for i in np.flatnonzero(first.any(axis=1)):
            j=int(np.argmax(first[i])); k=tuple(rc[i,j]);
            if vals[i,j]==-1 and np.linalg.norm(xy(k)-target)<rr:hits.add(k)
        ray=np.linspace(.36,max(.36,rr-.65),max(2,int(rr/.1)));q=p+(target-p)*ray[:,None]/rr;block=float(np.mean(ot.query(q)[0]<.15));unseen=float(np.mean(at.query(q)[0]>.20))
        # Prefer closer positions with reachable, target-facing frontier exposure.
        score=rr+.22*length+.75*block+.35*unseen-.055*min(len(hits),20)
        choices.append(dict(cell_yx=c.tolist(),xy_m=p.tolist(),yaw_rad=yaw,range_m=rr,grid_path_length_m=length,clearance_m=float(clear[tuple(c)]),aerial_ray_blocked_fraction=block,aerial_ray_unobserved_fraction=unseen,score=score,target_progress_m=gain,frontier_ray_hits=len(hits)))
    top=[]
    for c in sorted(choices,key=lambda v:(v['frontier_ray_hits']==0,v['score'])):
        if any(np.linalg.norm(np.array(c['xy_m'])-v['xy_m'])<.55 for v in top):continue
        c['rank']=len(top)+1;path=[];y,x=c['cell_yx'];
        while y>=0 and x>=0:
            path.append([int(y),int(x)])
            if (y,x)==start:break
            y,x=parents[y,x]
        c['grid_path_cells_yx']=path[::-1];top.append(c)
        if len(top)>=12:break
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(status='OFFLINE_VIEWPOINT_CANDIDATES' if top else 'NO_REACHABLE_VIEWPOINT',pose_xy_m=pose.tolist(),target_xy_m=target.tolist(),target_id=a.target_id,reachable_cells=len(cells),candidate_count=len(choices),frontier_exposing_candidates=sum(c['frontier_ray_hits']>0 for c in choices),viewpoints=top,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['local grid graph only; no unknown traversal; .85m clearance unchanged','frontier ray count is an observation proxy, not confirmed visibility','aerial surface obstacle fraction is advisory, not a collision map','target coordinates provisional; live Nav2 checks mandatory','simulation only'])
    (a.out/'VIEWPOINT_REPORT.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('TARGET_FRONTIER',json.dumps({**result,'viewpoints':[{k:v for k,v in c.items() if k!='grid_path_cells_yx'} for c in top]},allow_nan=False),flush=True)
    img=np.full((h,w,3),[155,155,155],np.uint8);img[g==0]=[245,245,245];img[g==100]=[40,40,40];img[np.isfinite(local)]=[190,220,240];s=3;im=Image.fromarray(img[::-1]).resize((w*s,h*s),Image.Resampling.NEAREST);dr=ImageDraw.Draw(im)
    def pix(c):return (float(c[1]*s+s/2),float((h-1-c[0])*s+s/2))
    if top:dr.line([pix(c) for c in top[0]['grid_path_cells_yx']],fill='blue',width=3)
    for c in top:
        x,y=pix(c['cell_yx']);dr.ellipse((x-4,y-4,x+4,y+4),fill='green');dr.text((x+5,y-5),str(c['rank']),fill='black',stroke_width=1,stroke_fill='white')
    for p,name,col in [(pose,'ROBOT','blue'),(target,a.target_id,'red')]:
        x,y=pix(cell(p));dr.ellipse((x-6,y-6,x+6,y+6),fill=col);dr.text((x+7,y-5),name,fill=col,stroke_width=1,stroke_fill='white')
    im.save(a.out/'VIEWPOINT_MAP.png')
if __name__=='__main__':main()
