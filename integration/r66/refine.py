"""Offline only. Estimate small yaw residuals from half of each scan, test on other sectors."""
import json,math,sys,zipfile,io
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt,map_coordinates
from scipy.spatial import cKDTree
from check import B,require,lidar_score
def refine(d):
    grid=np.array(Image.open(B/'section.pgm'))[::-1]==0
    edges=grid
    field=distance_transform_edt(~edges)*.05
    tree=cKDTree(np.argwhere(edges)[:,::-1]*.05-15.975)
    fs=d['frames'];ts=[f['stamp_ns'] for f in fs]
    scans=[s for s in d['scan_audit'] if ts[0]<=s['t']<=ts[-1]]
    angles=np.deg2rad(np.arange(-40,41)/10)
    hold=[];changes=[]
    for s in scans:
        x,y,h=s['map_pose'];r=np.array(s['ranges'],float)
        k=np.arange(len(r));q=d['angle_min']+k*d['angle_increment']+h
        ok=np.isfinite(r)&(r>=.12)&(r<=45)
        fit=ok&((k//60)%2==0);test=ok&~fit
        require(fit.sum()>300 and test.sum()>300,'BEAMS')
        a=q[fit]+angles[:,None]
        e=map_coordinates(field,[(y+r[fit]*np.sin(a)+15.975)/.05,(x+r[fit]*np.cos(a)+15.975)/.05],order=1,mode='constant',cval=2.)
        loss=np.mean(np.minimum(e,.40)**2,axis=1)
        best=loss.argmin()
        require(0<best<len(angles)-1,'YAW_BOUND')
        delta=float(angles[best]);changes.append(delta)
        a=q[test]+delta
        hold.append(np.c_[x+r[test]*np.cos(a),y+r[test]*np.sin(a)])
        s['map_pose'][2]+=delta
    stamps=[s['t'] for s in scans]
    for f,v in zip(fs,np.interp(ts,stamps,changes)):
        f['map_pose'][2]+=float(v)
    scores=[lidar_score(tree,np.vstack([hold[i] for i in group])) for group in np.array_split(np.arange(len(scans)),2)]
    return dict(heldout=scores,delta_deg=np.rad2deg(changes).tolist(),scan_ns=stamps)
