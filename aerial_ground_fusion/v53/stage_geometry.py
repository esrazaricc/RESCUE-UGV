"""Simulation-only staging navigation. No victim model coordinates, no direct motor publisher."""
import sys,os,math,time,json,threading,hashlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent; ROOT=Path(os.environ.get('RESCUE_ROOT', str(BASE.parent.parent))).expanduser().resolve()
SPAWN=np.array([-12.77,-1.19]); RES=.08
report=json.loads((BASE/'global_report.json').read_text())
with np.load(BASE/'global_grid.npz',allow_pickle=False) as z: grid=z['grid']; clear=z['clearance']
# Conservative initial stage selection, not a confirmed observation point.
assert report['victim_ground_truth_used'] is False and report['route_radius_m']>=.96
candidate=min((c for c in report['candidates'] if c.get('path_world_xy')),key=lambda c:c['endpoint_target_distance_m'])
route=np.array(candidate['path_world_xy'],float)

def clearance(p):
    r,c=np.floor((np.asarray(p)[::-1]+15)/RES).astype(int)
    return float(clear[r,c]) if 0<=r<375 and 0<=c<375 and grid[r,c]==0 else 0.
def check_path(points,minimum=1.11):
    pts=np.asarray(points,float)
    if not np.isfinite(pts).all():return False
    for a,b in zip(pts,pts[1:]):
        for p in np.linspace(a,b,max(2,math.ceil(np.linalg.norm(b-a)/.025)+1)):
            if clearance(p)<minimum:return False
    return len(pts)>1

def rot(y):return np.array([[math.cos(y),-math.sin(y)],[math.sin(y),math.cos(y)]])
def json_default(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f'Unsupported JSON type: {type(value).__name__}')

def emit(tag,**kw): print(tag,json.dumps(kw,ensure_ascii=False,default=json_default,allow_nan=False),flush=True)

