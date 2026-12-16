#!/usr/bin/env python3
"""Offline global route feasibility from recorded aerial depth + SLAM. No ROS, no motors."""
import argparse, math, json, heapq
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw
import registration_geometry_v1 as geo

NEIGH=[(dy,dx,math.hypot(dx,dy)) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx]
def solve(mask,start,step):
    h,w=mask.shape; d=np.full(mask.shape,np.inf); prev=np.full((h,w,2),-1,np.int32)
    if not(0<=start[0]<h and 0<=start[1]<w and mask[start]):return d,prev
    d[start]=0; todo=[(0.,*start)]
    while todo:
        a,y,x=heapq.heappop(todo)
        if a>d[y,x]+1e-9:continue
        for dy,dx,c in NEIGH:
            yy,xx=y+dy,x+dx
            if not(0<=yy<h and 0<=xx<w and mask[yy,xx]):continue
            if dy and dx and not(mask[y,xx] and mask[yy,x]):continue
            b=a+step*c
            if b+1e-9<d[yy,xx]:d[yy,xx]=b;prev[yy,xx]=(y,x);heapq.heappush(todo,(b,yy,xx))
    return d,prev

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--capture',type=Path,required=True);a.add_argument('--geometry',type=Path,required=True);a.add_argument('--target-id',default='A03');a.add_argument('--out',type=Path,required=True);a=a.parse_args()
    row,depth,g,res,org,rot=geo.load_capture(a.capture);r=json.loads(a.geometry.read_text());report=json.loads((a.capture/'MAP_REPORT.json').read_text())
    if r['status']!='GEOMETRY_CANDIDATE' or r['ground_truth_used'] is not False or r['aerial_stamp_ns']!=row['stamps_ns']['rgb']:raise ValueError('GEOMETRY_OR_STAMP_INVALID')
    pose=np.array(report['map_chassis_xyz'][:2],float);shift=np.array(r['world_from_map']['xy_m']);theta=math.radians(r['world_from_map']['yaw_deg']);idx=int(a.target_id.removeprefix('A'))-1
    if not 0<=idx<len(row['candidates']):raise ValueError('INVALID_TARGET')
    target=geo.rotate(np.array(row['candidates'][idx]['visible_surface_world_m'][:2])-shift,-theta)
    cam=row['cameras']['depth'];fx,fy,cx,cy=cam['intrinsics'];v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60));z=depth[v,u];pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m'];p=geo.rotate(pts[:,:2]-shift,-theta)
    step=.16;lo=np.floor(p.min(0)/step)*step;hi=np.ceil(p.max(0)/step)*step;nx,ny=np.rint((hi-lo)/step).astype(int)+1
    if min(nx,ny)<2 or max(nx,ny)>500:raise ValueError('GRID_BOUNDS')
    yy,xx=np.indices((ny,nx));q=np.c_[xx.ravel(),yy.ravel()]*step+lo
    floor=p[np.abs(pts[:,2])<=.2];obs=p[pts[:,2]>.35]
    if min(len(floor),len(obs))<100:raise ValueError('INSUFFICIENT_DEPTH')
    fd=cKDTree(floor).query(q)[0].reshape(ny,nx);od=cKDTree(obs).query(q)[0].reshape(ny,nx)
    lc=np.floor(((q-org)@rot)/res).astype(int);ins=(lc[:,0]>=0)&(lc[:,0]<g.shape[1])&(lc[:,1]>=0)&(lc[:,1]<g.shape[0]);vals=np.full(len(q),-1);vals[ins]=g[lc[ins,1],lc[ins,0]];vals=vals.reshape(ny,nx)
    free=((fd<=.2)|(vals==0))&(od>.15)&(vals!=100)
    # Aerial depth can see the robot itself: only near the measured pose may local known free override it.
    free|=(vals==0)&(np.linalg.norm(q-pose,axis=1).reshape(ny,nx)<=1.25)
    clear=distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*step-step/math.sqrt(2)
    rr=np.linalg.norm(q-target,axis=1).reshape(ny,nx);start=tuple(np.rint((pose-lo)/step).astype(int)[::-1]);tc=tuple(np.rint((target-lo)/step).astype(int)[::-1]); results=[]
    # Existing 0.85 m route and 1.30 m stop-zone requirements; smaller radii only diagnostics.
    for radius in (.85,.65,.55,.45):
        mask=(clear>=radius)&(rr>=1.5);d,prev=solve(mask,start,step)
        stop=np.isfinite(d)&(clear>=1.30)&(rr>=1.5);ends=stop&(rr<=3.5)
        result=dict(radius_m=radius,diagnostic_only=radius!=.85,start_cell_clearance_m=float(clear[start]) if 0<=start[0]<ny and 0<=start[1]<nx else None,closest_reachable_stop_m=float(rr[stop].min()) if stop.any() else None,goal_region_m=[1.5,3.5],goal_stop_clearance_m=1.30,path_found=bool(ends.any()),path_length_m=None,path_xy_m=[],minimum_grid_clearance_m=None)
        if ends.any():
            y,x=np.unravel_index(np.argmin(np.where(ends,d,np.inf)),d.shape); end=(int(y),int(x)); path=[end]
            while path[-1]!=start:
                pred=tuple(map(int,prev[path[-1]]))
                if min(pred)<0:raise RuntimeError('PATH_BACKTRACE')
                path.append(pred)
            path=path[::-1]; cells=np.asarray(path);result.update(path_length_m=float(d[end]),endpoint_target_distance_m=float(rr[end]),minimum_grid_clearance_m=float(clear[cells[:,0],cells[:,1]].min()),path_xy_m=(cells[:,::-1]*step+lo).tolist());
        results.append(result)
    a.out.mkdir(parents=True,exist_ok=False)
    out=dict(status='GLOBAL_GUIDE_FOUND' if results[0]['path_found'] else 'NO_GLOBAL_GUIDE_AT_REQUIRED_CLEARANCE',target_id=a.target_id,pose_xy_m=pose.tolist(),target_xy_m=target.tolist(),grid_step_m=step,results=results,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['Recorded snapshot only; no live position or safety claim','Floor near z=0, surface obstacles z>0.35; overhead occlusion and low obstacles may invalidate grid','1.5-3.5 m approach region is a heuristic, not confirmed visibility or victim localization','Aerial guide must not replace live known-free footprint, Nav2, or watchdog checks','Smaller clearance paths are diagnostic only, never execution routes'])
    (a.out/'GLOBAL_ROUTE_REPORT.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    img=np.full((ny,nx,3),[137,145,156],np.uint8);img[free]=[236,240,244];img[(od<=.15)|(vals==100)]=[57,62,72];img[clear>=.85]=[193,221,225];img[(rr>=1.5)&(rr<=3.5)&(clear>=1.3)]=[214,229,172]
    k=4;im=Image.fromarray(img[::-1]).resize((nx*k,ny*k),Image.Resampling.NEAREST);dr=ImageDraw.Draw(im)
    def pix(xy):
        x,y=(np.asarray(xy)-lo)/step;return (round(x*k+k/2),round((ny-1-y)*k+k/2))
    colors=['#087f5b','#e18b22','#e18b22','#d73027'];chosen=next((i for i,t in enumerate(results) if t['path_found']),None)
    if chosen is not None:
        path=[pix(p) for p in results[chosen]['path_xy_m']];dr.line(path,fill=colors[chosen],width=4)
        end=path[-1];dr.ellipse((end[0]-5,end[1]-5,end[0]+5,end[1]+5),fill=colors[chosen])
    for p,color,name in [(pose,'#145bb3','ROBOT'),(target,'#bd1850',a.target_id)]:
        x,y=pix(p);dr.ellipse((x-6,y-6,x+6,y+6),fill=color,outline='white',width=1);dr.text((x+9,y-7),name,fill=color,stroke_width=1,stroke_fill='white')
    canvas=Image.new('RGB',(im.width,im.height+76),'white');canvas.paste(im,(0,0));d=ImageDraw.Draw(canvas);d.text((8,im.height+6),'Global route feasibility - recorded data, NO MOTION AUTHORIZATION',fill='black');d.text((8,im.height+22),'Blue-gray: clearance >= 0.85 m | Dark: obstacles | Gray: uncertain',fill='black');d.text((8,im.height+38),'Green zone: candidate approach stops (1.5-3.5 m from target)',fill='black');d.text((8,im.height+54),('Route shown: '+str(results[chosen]['radius_m'])+' m radius; '+('guide only' if chosen==0 else 'DIAGNOSTIC ONLY')) if chosen is not None else 'No route in tested radius range',fill='black');canvas.save(a.out/'GLOBAL_ROUTE_MAP.png')
    print('GLOBAL_ROUTE',json.dumps({**out,'results':[{k:v for k,v in t.items() if k!='path_xy_m'} for t in results]},allow_nan=False),flush=True)
if __name__=='__main__':main()
