"""Incremental first-observation voxel map, read-only experimental tracker."""
import numpy as np
VOXEL=.025
GATE=2.5
MAX_TRACKS=16
MAX_VOXELS=50000

def unique_points(p):
    keys=np.floor(p/VOXEL).astype(np.int64)
    _,idx=np.unique(keys,axis=0,return_index=True)
    return p[idx]

def stats(p):
    lo,hi=np.percentile(p,[2,98],axis=0)
    return (lo+hi)/2,lo,hi,len(p)

def associate(tracks,points,stamp,source):
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all(): raise ValueError('invalid cloud')
    c=np.median(p,axis=0)
    close=[t for t in tracks if np.linalg.norm(c[:2]-t['stats'][0][:2])<=GATE]
    if len(close)>1:return None,'AMBIGUOUS_ASSOCIATION'
    t=close[0] if close else None
    if t is not None and stamp<=t['last_stamp']:return None,'NON_MONOTONIC'
    if t is None and len(tracks)>=MAX_TRACKS:return None,'TRACK_CAPACITY_REACHED'
    current=unique_points(p)
    updated=unique_points(np.concatenate((t['points'],current))) if t is not None else current
    if len(updated)>MAX_VOXELS:return None,'VOXEL_CAPACITY_REACHED'
    s=stats(updated)
    if t is None:
        t={'id':len(tracks)+1,'frames':0}; tracks.append(t)
    t.update(points=updated,stats=s,last_stamp=stamp,frames=t['frames']+1)
    return t['id'],'ACCUMULATED'
