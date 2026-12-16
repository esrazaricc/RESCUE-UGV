"""Generate a simulation-only prior from this world's static collision geometry."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import numpy as np
import xml.etree.ElementTree as ET
import sys,math
from enkaz import pose,center
from go import area,goals

R=.05
O=-16.
N=640

def transform(m):
    x,y,z,r,p,a=pose(m)
    c,s=math.cos,math.sin
    t=np.eye(4)
    t[:3,:3]=np.array([[c(a),-s(a),0],[s(a),c(a),0],[0,0,1]]) @ np.array([[c(p),0,s(p)],[0,1,0],[-s(p),0,c(p)]]) @ np.array([[1,0,0],[0,c(r),-s(r)],[0,s(r),c(r)]])
    t[:3,3]=x,y,z
    return t

@lru_cache(maxsize=3)
def obj(path):
    vertices=[]; faces=[]
    with path.open(errors='replace') as f:
        for line in f:
            a=line.split('#',1)[0].split()
            if not a:continue
            if a[0]=='v': vertices.append(list(map(float,a[1:4])))
            if a[0]=='f':
                ids=[int(v.split('/')[0]) for v in a[1:]]
                ids=[i-1 if i>0 else len(vertices)+i for i in ids]
                for j in range(1,len(ids)-1):faces.append((ids[0],ids[j],ids[j+1]))
    v=np.asarray(vertices); f=np.asarray(faces)
    if not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise ValueError(path)
    return v,f

def geometry(g,src):
    if g.find('mesh') is not None:
        m=g.find('mesh')
        if m.find('submesh') is not None:raise ValueError('submesh')
        path=(src.parent/m.findtext('uri').strip().removeprefix('file://')).resolve()
        v,f=obj(path)
        return v*np.fromstring(m.findtext('scale','1 1 1'),sep=' '),f
    if g.find('box') is not None:
        v=np.array(list(product([-.5,.5],repeat=3)))*np.fromstring(g.findtext('box/size'),sep=' ')
        f=[]
        for i in range(3):
            for a in (0,1):
                j,k,l,m=[b for b in range(8) if (b>>i)&1==a]
                f.extend([(j,k,l),(k,m,l)])
        return v,np.array(f)
    raise ValueError('Unsupported geometry '+g[0].tag)

def raster(grid,tri):
    # For each row intersecting a triangle, take its horizontal extent in the full cell strip.
    t=(tri[:,:,:2]-O)/R
    low=t[:,:,1].min(1); high=t[:,:,1].max(1)
    for row in range(max(0,math.floor(low.min())),min(N,math.floor(high.max())+1)):
        a=t[(low<row+1)&(high>=row)]
        if not len(a):continue
        x,y=a[:,:,0],a[:,:,1]
        xx,yy=np.roll(x,1,1),np.roll(y,1,1)
        valid=(np.maximum(yy,y)>=row)&(np.minimum(yy,y)<row+1)
        points=[]
        for h in (row,row+1):
            u=np.divide(h-y,yy-y,out=np.zeros_like(y),where=yy!=y).clip(0,1)
            points.append(np.where(valid,x+u*(xx-x),np.nan))
        points=np.hstack(points)
        left=np.floor(np.nanmin(points,axis=1)).astype(int).clip(0,N)
        right=(np.floor(np.nanmax(points,axis=1)).astype(int)+1).clip(0,N)
        grid[row,np.cumsum(np.bincount(left,minlength=N+1)-np.bincount(right,minlength=N+1))[:N]>0]=100

def build(src,d):
    w=ET.parse(src).find('world')
    if w.findall('.//include') or w.findall('model/model'):raise ValueError('Unsupported external/nested models')
    robot=pose(w.find("model[@name='rescue_ugv']"))
    grid=np.zeros((N,N),np.int8)
    coords=O+(np.arange(N)+.5)*R
    grid[(abs(coords[:,None])>=15)|(abs(coords[None,:])>=15)]=100
    count=0;targets={}
    for m in w.findall('model'):
        name=m.get('name')
        if name=='rescue_ugv':continue
        victim=name.startswith('victim_')
        if victim:targets[name]=center(m,src)
        for link in m.findall('link'):
            for c in link.findall('collision')+(link.findall('visual') if victim else []):
                g=c.find('geometry')
                if name=='ground' and g.find('plane') is not None:continue
                if m.findtext('static') not in ('true','1'):raise ValueError('Dynamic: '+name)
                t=transform(m)@transform(link)@transform(c)
                v,f=geometry(g,src)
                xyz=v@t[:3,:3].T+t[:3,3]
                tri=xyz[f]
                tri=tri[tri[:,:,2].max(1)>=-.001]
                if len(tri):raster(grid,tri)
                count+=1
    if count<4 or (not targets and src.name!='site.sdf'):raise ValueError('Missing geometry')
    print('STATIC_MAP',count,'objects, occupied cells',np.count_nonzero(grid))
    print('START_CELL',area(grid,(O,O),R,robot))
    for label,t in targets.items():
        print('MAP_CANDIDATES',label,[area(grid,(O,O),R,p) for p in goals(robot,t)])
    d.mkdir(parents=True,exist_ok=True)
    (d/'enkaz.pgm').write_bytes(b'P5\n640 640\n255\n'+np.where(grid[::-1]>0,0,254).astype('u1').tobytes())
    (d/'enkaz.yaml').write_text('image: enkaz.pgm\nmode: trinary\nresolution: 0.05\norigin: [-16.0, -16.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    (d/'origin.txt').write_text(f'{robot[0]} {robot[1]} {robot[5]}\n')
    return grid
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))
