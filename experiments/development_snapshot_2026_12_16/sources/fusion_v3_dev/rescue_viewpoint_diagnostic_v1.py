#!/usr/bin/env python3
"""Offline diagnostic: reachable viewing positions, not Nav2 authorization."""
import argparse, heapq, json, math
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw
import registration_geometry_v1 as geo


def graph(mask, start, res):
    h,w=mask.shape; d=np.full((h,w),np.inf); par=np.full((h,w,2),-1,dtype=np.int32)
    y,x=start
    if not (0<=y<h and 0<=x<w and mask[y,x]): return d,par
    d[y,x]=0; q=[(0.,y,x)]
    while q:
        a,y,x=heapq.heappop(q)
        if a>d[y,x]+1e-9: continue
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            yy,xx=y+dy,x+dx
            if not (0<=yy<h and 0<=xx<w and mask[yy,xx]): continue
            if dy and dx and not (mask[y,xx] and mask[yy,x]): continue
            b=a+res*math.hypot(dx,dy)
            if b+1e-9<d[yy,xx]:
                d[yy,xx]=b; par[yy,xx]=[y,x]; heapq.heappush(q,(b,yy,xx))
    return d,par


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--geometry',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--target-id',default='A03');ap.add_argument('--pose',nargs=2,type=float);a=ap.parse_args()
    row,depth,g,res,org,rot=geo.load_capture(a.capture)
    r=json.loads(a.geometry.read_text()); assert r['status']=='GEOMETRY_CANDIDATE' and r['ground_truth_used'] is False
    if a.pose is None:
        if not a.capture.is_dir():ap.error('--pose required for historical ZIP')
        pose=np.asarray(json.loads((a.capture/'MAP_REPORT.json').read_text())['map_chassis_xyz'][:2],float)
    else:pose=np.asarray(a.pose,float)
    i=int(a.target_id.removeprefix('A'))-1
    if not 0<=i<len(row['candidates']):raise ValueError('unknown frame-local target')
    t=r['world_from_map']; shift=np.asarray(t['xy_m']); theta=math.radians(t['yaw_deg'])
    target=geo.rotate(np.asarray(row['candidates'][i]['visible_surface_world_m'][:2])-shift,-theta)
    def xy(c):return ((np.asarray(c)[...,::-1]+.5)*res)@rot.T+org
    def cell(p):return np.floor(((np.asarray(p)-org)@rot)/res).astype(int)[::-1]
    clear=distance_transform_edt(np.pad(g==0,1,constant_values=False))[1:-1,1:-1]*res-res/math.sqrt(2)
    mask=(g==0)&(clear>=.85); start=tuple(cell(pose)); d,par=graph(mask,start,res)
    cam=row['cameras']['depth'];fx,fy,cx,cy=cam['intrinsics'];v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60));z=depth[v,u]
    pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m']
    obs=geo.rotate(pts[pts[:,2]>.35,:2]-shift,-theta);tree=cKDTree(obs);coverage=cKDTree(geo.rotate(pts[:,:2]-shift,-theta))
    cells=np.argwhere(np.isfinite(d));coords=xy(cells); ranges=np.linalg.norm(coords-target,axis=1); stride=max(1,round(.24/res))
    keep=(ranges>=1.5)&(ranges<=8)&(d[cells[:,0],cells[:,1]]>=.4)&(cells[:,0]%stride==0)&(cells[:,1]%stride==0)
    choices=[]
    for c,p,rr in zip(cells[keep],coords[keep],ranges[keep]):
        ray=np.linspace(.45,max(.45,rr-.65),max(2,int(rr/.1))); q=p+(target-p)*ray[:,None]/rr
        block=float(np.mean(tree.query(q)[0]<.15));unseen=float(np.mean(coverage.query(q)[0]>.2)); length=float(d[tuple(c)])
        score=6*block+4*unseen+abs(rr-2.5)/3+length/8
        choices.append(dict(cell_yx=c.tolist(),xy_m=p.tolist(),yaw_rad=float(math.atan2(target[1]-p[1],target[0]-p[0])),range_m=float(rr),grid_path_length_m=length,clearance_m=float(clear[tuple(c)]),aerial_ray_blocked_fraction=block,aerial_ray_unobserved_fraction=unseen,score=float(score)))
    top=[]
    for c in sorted(choices,key=lambda c:c['score']):
        if any(np.linalg.norm(np.array(c['xy_m'])-v['xy_m'])<.65 for v in top):continue
        top.append(c)
        if len(top)>=8:break
    for j,c in enumerate(top,1):
        path=[];y,x=c['cell_yx']
        while y>=0 and x>=0:
            path.append([int(y),int(x)])
            if (y,x)==start:break
            y,x=par[y,x]
        c['rank']=j;c['grid_path_cells_yx']=path[::-1]
    a.out.mkdir(parents=True,exist_ok=False)
    h,w=g.shape; rgb=np.full((h,w,3),155,np.uint8);rgb[g==0]=[240,240,240];rgb[g==100]=[36,39,44];rgb[np.isfinite(d)]=[191,224,244]
    s=max(2,min(4,1100//max(h,w)));im=Image.fromarray(rgb[::-1]).resize((w*s,h*s),Image.Resampling.NEAREST);draw=ImageDraw.Draw(im)
    def pix(c):return ((float(c[1])+.5)*s,(h-float(c[0])-.5)*s)
    if top:
        pp=[pix(c) for c in top[0]['grid_path_cells_yx']]
        if len(pp)>1:draw.line(pp,fill='#1565c0',width=3)
    for c in top:
        x,y=pix(c['cell_yx']);draw.ellipse((x-5,y-5,x+5,y+5),fill='#008060');draw.text((x+6,y-7),str(c['rank']),fill='#004d35',stroke_width=1,stroke_fill='white')
    for p,n,col in [(pose,'ROBOT','#1565c0'),(target,a.target_id,'#d12d26')]:
        x,y=pix(cell(p));draw.ellipse((x-6,y-6,x+6,y+6),fill=col);draw.text((x+8,y-8),n,fill=col,stroke_width=1,stroke_fill='white')
    im.save(a.out/'VIEWPOINT_MAP.png')
    result=dict(status='OFFLINE_VIEWPOINT_CANDIDATES' if top else 'NO_REACHABLE_VIEWPOINT',pose_xy_m=pose.tolist(),target_xy_m=target.tolist(),target_id=a.target_id,reachable_cells=int(np.isfinite(d).sum()),start_clearance_m=float(clear[start]) if all(0<=start[k]<g.shape[k] for k in (0,1)) else None,candidate_count=len(choices),viewpoints=top,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['offline diagnostic; registration from supplied earlier capture; not fresh or validated','aerial top-surface visibility heuristic, not actual ground camera line of sight','grid disk reachability not Nav2 footprint or dynamic obstacle verification','target ID frame-local; no ground confirmation'])
    (a.out/'VIEWPOINT_REPORT.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('VIEWPOINT_RESULT',json.dumps({**result,'viewpoints':[{k:v for k,v in c.items() if k!='grid_path_cells_yx'} for c in top]},allow_nan=False));print('REPORT_DIR',a.out)

if __name__=='__main__':main()
