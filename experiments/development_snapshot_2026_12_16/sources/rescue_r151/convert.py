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
    if e.find('pose') is not None and (e.find('pose').get('relative_to') or e.find('pose').get('degrees','false')!='false' or e.find('pose').get('rotation_format','euler_rpy')!='euler_rpy'):raise ValueError('unsupported relative_to')
    xyzrpy=list(map(float,e.findtext('pose','0 0 0 0 0 0').split()))
    T[:3,3]=xyzrpy[:3]
    T[:3,:3]=Rotation.from_euler('xyz',xyzrpy[3:]).as_matrix()
    return T
import json
# Project face intersections with the lab vehicle height band.
step=.25
def triangles(file,T,scale):
    vertices=[]; faces=[]
    with file.open(errors='replace') as src:
        for raw in src:
            p=raw.partition('#')[0].split()
            if not p:continue
            if p[0]=='v':vertices.append([float(a) for a in p[1:4]])
            if p[0]=='f':
                ids=[int(v.split('/')[0]) for v in p[1:]]
                if 0 in ids or len(ids)<3:raise ValueError('OBJ index')
                ids=[i-1 if i>0 else len(vertices)+i for i in ids]
                for k in range(1,len(ids)-1):faces.append([ids[0],ids[k],ids[k+1]])
    if not faces:raise ValueError('Missing faces '+file.name)
    v=(np.asarray(vertices)*scale)@T[:3,:3].T+T[:3,3]
    if not np.isfinite(v).all() or np.min(faces)<0:raise ValueError('Invalid mesh')
    for k in range(0,len(faces),8192):yield v[np.array(faces[k:k+8192])]
def raster(grid,tri):
    # Triangle versus axis-aligned cell prism, with separating axes.
    lo=tri.min(1);hi=tri.max(1)
    keep=(hi[:,2]>=.02)&(lo[:,2]<=.65)&(hi[:,:2]>=-15).all(1)&(lo[:,:2]<=15).all(1)
    if not keep.any():return
    tri=tri[keep]
    a=np.floor((lo[keep,:2]+15-1e-8)/step).astype(int).clip(0,119)
    b=np.floor((hi[keep,:2]+15+1e-8)/step).astype(int).clip(0,119)
    width=b-a+1
    counts=width.prod(1)
    ends=np.cumsum(counts)
    for base in range(0,int(ends[-1]),32000):
        z=np.arange(base,min(base+32000,ends[-1]))
        ix=np.searchsorted(ends,z,side='right')
        off=z-ends[ix]+counts[ix]
        x=a[ix,0]+off%width[ix,0];y=a[ix,1]+off//width[ix,0]
        mask=~grid[y,x]
        if not mask.any():continue
        x=x[mask];y=y[mask]
        t=tri[ix[mask]]-np.stack((x*step-14.875,y*step-14.875,np.full(len(x),.335)),axis=1)[:,None,:]
        edges=t-np.roll(t,1,axis=1)
        valid=np.ones(len(x),bool)
        def test(axis):
            val=np.einsum('ijk,ik->ij',t,axis)
            r=(np.abs(axis)*[.125,.125,.315]).sum(1)+1e-9
            valid[:]&=(val.min(1)<=r)&(val.max(1)>=-r)
        test(np.cross(edges[:,0],edges[:,1]))
        for edge in edges.transpose(1,0,2):
            for unit in np.eye(3):test(np.cross(edge,unit))
        grid[y[valid],x[valid]]=True
def convert(path,dst):
    world=ET.parse(path).getroot().find('world')
    if world.findall('include'):raise ValueError('Resolve world includes first')
    robot=world.find("model[@name='rescue_ugv']")
    if robot is None:raise ValueError('No rescue_ugv')
    start=transform(robot)[:2,3]
    people=[]; refs=[]
    y,x=np.mgrid[-14.875:15:.25,-14.875:15:.25]
    grid=np.zeros_like(y,dtype=bool)
    audit=[]; near=(abs(x-start[0])<=.97500001)&(abs(y-start[1])<=.97500001)
    for m in world.findall('model'):
        n=m.get('name')
        if n in ('ground','ground_plane','rescue_ugv','aerial_recon') or n.startswith('mission_boundary'):continue
        if n.startswith('victim_'):
            from center import center
            record=center(m,path,transform)
            refs.append(record)
            people.append(tuple(np.asarray(record['center_world'])-start))
            continue
        local=np.zeros_like(grid)
        for link in m.findall('link'):
            for col in link.findall('collision'):
                T=transform(m)@transform(link)@transform(col)
                geo=col.find('geometry')
                if geo.find('box') is not None:
                    sizes=np.fromstring(geo.findtext('box/size'),sep=' ')
                    pts=np.array(list(product([-.5,.5],repeat=3)))*sizes
                    pts=pts@T[:3,:3].T+T[:3,3]
                    if pts[:,2].max()<.02 or pts[:,2].min()>.65:continue
                    covered=np.ones_like(grid)
                    for a,b,c in ConvexHull(pts[:,:2]).equations:
                        covered&=(a*x+b*y+c<=.125*(abs(a)+abs(b))+1e-9)
                    local|=covered
                elif geo.find('mesh') is not None:
                    file=(path.parent/geo.findtext('mesh/uri').replace('file://','')).resolve()
                    if file.suffix.lower()!='.obj' or not file.is_file():raise ValueError('Missing collision OBJ '+str(file))
                    scale=np.fromstring(geo.findtext('mesh/scale','1 1 1'),sep=' ')
                    for batch in triangles(file,T,scale):raster(local,batch)
                elif geo.find('plane') is not None:raise ValueError('Unclassified plane '+n)
                else:raise ValueError('Unsupported collision '+n)
        if local.any():
            audit.append(dict(model=n,cells=int(local.sum()),start_overlap=int((local&near).sum())))
            grid|=local
    blockers=[r['model'] for r in audit if r['start_overlap']]
    (dst.parent/'audit.json').write_text(json.dumps(dict(start_xy=start.tolist(),blockers=blockers,models=audit,band_m=[.02,.65],margin_m=.85),indent=2))
    print('START_XY',start.tolist(),'BLOCKERS',blockers,flush=True)
    # Occupancy image in portable graymap format. Robot origin is gray.
    pic=np.where(grid,0,255).astype('uint8')
    pic[np.unravel_index(np.argmin((x-start[0])**2+(y-start[1])**2),x.shape)]=128
    (dst.parent/'map.pgm').write_bytes(b'P5\n120 120\n255\n'+pic[::-1].tobytes())
    boxes=[]
    for i,row in enumerate(grid):
        for l,r in np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2):
            boxes.append(((l+r)*.125-15-start[0],y[i,0]-start[1],(r-l)*.25,.25))
    if not boxes:raise ValueError('Empty collision map')
    import hashlib
    (dst.parent/'centers.json').write_text(json.dumps(dict(world_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),targets=refs),indent=2))
    for a in refs:print(a['model'],'ORIGIN_TO_CENTER_M',round(a['delta_m'],4))
    generate(dst,boxes,people,tuple(-start),32)
    return start.tolist()
