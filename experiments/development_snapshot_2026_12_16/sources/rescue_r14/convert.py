"""Approximate projected collision geometry for the team's 30 m world.
Only the simulator and the final evaluator receive the victim models."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import xml.etree.ElementTree as ET
from pathlib import Path
from itertools import product
from worlds import generate
def transform(e):
    T=np.eye(4)
    if e.find('pose') is not None and e.find('pose').get('relative_to'):raise ValueError('unsupported relative_to')
    xyzrpy=list(map(float,e.findtext('pose','0 0 0 0 0 0').split()))
    T[:3,3]=xyzrpy[:3]
    T[:3,:3]=Rotation.from_euler('xyz',xyzrpy[3:]).as_matrix()
    return T
def convert(path,dst):
    world=ET.parse(path).getroot().find('world')
    if world.findall('include'):raise ValueError('Resolve world includes first')
    robot=world.find("model[@name='rescue_ugv']")
    if robot is None:raise ValueError('No rescue_ugv')
    start=transform(robot)[:2,3]
    people=[]
    y,x=np.mgrid[-14.875:15:.25,-14.875:15:.25]
    grid=np.zeros_like(y,dtype=bool)
    for m in world.findall('model'):
        n=m.get('name')
        if n in ('ground','ground_plane','rescue_ugv','aerial_recon') or n.startswith('mission_boundary'):continue
        if n.startswith('victim_'):
            people.append(tuple(transform(m)[:2,3]-start))
            continue
        for link in m.findall('link'):
            for col in link.findall('collision'):
                T=transform(m)@transform(link)@transform(col)
                geo=col.find('geometry')
                if geo.find('box') is not None:
                    sizes=np.fromstring(geo.findtext('box/size'),sep=' ')
                    pts=np.array(list(product([-.5,.5],repeat=3)))*sizes
                elif geo.find('mesh') is not None:
                    name=geo.findtext('mesh/uri').replace('file://','')
                    file=(path.parent/name).resolve()
                    if file.suffix.lower()!='.obj' or not file.is_file():raise ValueError('Missing collision OBJ '+str(file))
                    with file.open(errors='ignore') as f:pts=np.array([list(map(float,l.split()[1:4])) for l in f if l.startswith('v ')])
                    pts*=np.fromstring(geo.findtext('mesh/scale','1 1 1'),sep=' ')
                elif geo.find('plane') is not None:continue
                else:raise ValueError('Unsupported collision '+n)
                pts=pts@T[:3,:3].T+T[:3,3]
                if pts[:,2].max()<.02:continue
                lo,hi=pts[:,:2].min(0),pts[:,:2].max(0)
                region=(x>=lo[0]-.18)&(x<=hi[0]+.18)&(y>=lo[1]-.18)&(y<=hi[1]+.18)
                if not region.any():continue
                if np.linalg.matrix_rank(pts[:,:2]-lo)==2:
                    eq=ConvexHull(pts[:,:2]).equations
                    X,Y=x[region],y[region]
                    covered=np.ones_like(X,bool)
                    for a,b,c in eq:covered&=(X*a+Y*b+c<=.18)
                    grid[region]|=covered
                else:grid|=region
    boxes=[]
    for i,row in enumerate(grid):
        for l,r in np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2):
            boxes.append(((l+r)*.125-15-start[0],y[i,0]-start[1],(r-l)*.25,.25))
    if not boxes:raise ValueError('Empty collision map')
    generate(dst,boxes,people,tuple(-start),32)
    return start.tolist()
