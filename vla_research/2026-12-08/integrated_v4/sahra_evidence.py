"""Sahra's thermal surface technique, as an independent candidate measurement only.
Pinhole approximation matches submitted calibration, not validated stereographic projection.
No motion or privileged simulator state. RGB support is same-frame box overlap only.
"""
import math
import numpy as np
import cv2
from mission_core import iou
def thermal_surface_evidence(raw,depth,boxes,pose):
    out={'status':'NO_RGB_THERMAL_MATCH','motion_authorized':False,'projection':'Sahra pinhole approximation; not calibrated for current stereographic world','lidar_verified':False,'locations':[]}
    if raw.shape!=(240,320) or depth.shape!=raw.shape or raw.dtype.kind!='u' or raw.dtype.itemsize!=2:
        out['status']='INVALID_THERMAL_DEPTH_SHAPE';return out
    kelvin=raw.astype(np.float32)*.01
    mask=cv2.morphologyEx(((kelvin>=300)&(kelvin<=318)).astype(np.uint8)*255,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    out['temperature_range_k']=[float(kelvin.min()),float(kelvin.max())]
    out['thermal_components']=int(n-1)
    fx=fy=190.68057512399065;cx=159.5;cy=119.5
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        if area<12:continue
        box=[x,y,x+w,y+h]
        matches=[b for b in boxes if float(b['conf'])>=.65 and iou(box,b['xyxy'])>=.30]
        if not matches:continue
        valid=(labels==i)&np.isfinite(depth)&(depth>.1)&(depth<30)
        rows,cols=np.where(valid)
        rec={'bbox':box,'rgb_overlap':max(float(iou(box,b['xyxy'])) for b in matches),'valid_fraction':len(rows)/area}
        out['locations'].append(rec)
        if len(rows)<12 or len(rows)/area<.5:
            rec['status']='INSUFFICIENT_DEPTH';continue
        d=depth[valid].astype(np.float64)
        spread=float(np.percentile(d,90)-np.percentile(d,10));rec['depth_spread_m']=spread
        if spread>.5:
            rec['status']='DEPTH_SPREAD_REJECT';continue
        xyz=np.median(np.column_stack([d,-(cols-cx)*d/fx,-(rows-cy)*d/fy]),axis=0)+[.36,0,.12]
        x,y,yaw=pose;xx,yy,zz=map(float,xyz)
        rec.update(status='RGB_SUPPORTED_SURFACE_CANDIDATE',chassis_xyz_m=list(map(float,xyz)),planar_distance_m=math.hypot(xx,yy),map_xy_estimate=[x+math.cos(yaw)*xx-math.sin(yaw)*yy,y+math.sin(yaw)*xx+math.cos(yaw)*yy],depth_median_m=float(np.median(d)))
        out['status']='RGB_THERMAL_DEPTH_CANDIDATE'
    return out
