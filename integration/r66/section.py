"""Generate a simulation-only prior from this world's static visual mesh cross sections."""
from pathlib import Path
from itertools import product
from functools import lru_cache
import numpy as np
import xml.etree.ElementTree as ET
import sys,math
"""No world edits. Test-only position prior from the initial stationary robot."""
import json, math, subprocess, sys, time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

def pose(m):
    p=m.find('pose')
    if p is None: return [0.]*6
    if p.get('relative_to','') not in ('','world','__world__') or p.get('degrees')=='true':
        raise ValueError('Unsupported pose '+str(p.attrib))
    v=list(map(float,p.text.split()))
    if len(v)!=6 or not all(map(math.isfinite,v)): raise ValueError('pose')
    return v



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

from PIL import Image
def build(src):
    w=ET.parse(src).find('world')
    robot=w.find("model[@name='rescue_ugv']")
    link=robot.find("link[@name='chassis']")
    z=(transform(robot)@transform(link)@transform(link.find("sensor[@name='lidar']")))[2,3]
    mask=np.zeros((N,N),bool)
    for m in w.findall('model'):
        name=m.get('name')
        if name=='rescue_ugv' or name.startswith('victim_'):continue
        for l in m.findall('link'):
            for vis in l.findall('visual'):
                g=vis.find('geometry')
                if g.find('plane') is not None:continue
                t=transform(m)@transform(l)@transform(vis)
                v,f=geometry(g,src)
                tri=(v@t[:3,:3].T+t[:3,3])[f]
                cut=tri[(tri[:,:,2].min(1)<=z)&(tri[:,:,2].max(1)>z)]
                if not len(cut):continue
                b=np.roll(cut,-1,axis=1)
                which=(cut[:,:,2]>z)!=(b[:,:,2]>z)
                a,b=cut[which],b[which]
                seg=(a[:,:2]+(b[:,:2]-a[:,:2])*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]).reshape(-1,2,2)
                lengths=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)
                steps=np.maximum(1,np.ceil(lengths/(R/4)).astype(int))
                ids=np.repeat(np.arange(len(seg)),steps+1)
                u=(np.arange(len(ids))-np.repeat(np.cumsum(steps+1)-steps-1,steps+1))/steps[ids]
                xy=seg[ids,0,:]+u[:,None]*(seg[ids,1,:]-seg[ids,0,:])
                x,y=np.floor((xy-O)/R).astype(int).T
                ok=(x>=0)&(y>=0)&(x<N)&(y<N)
                mask[y[ok],x[ok]]=True
    print('section height',z,'cells',mask.sum())
    Image.fromarray(np.where(mask[::-1],0,254).astype('uint8')).save(Path(__file__).with_name('section.pgm'))
if __name__=='__main__':build(Path(sys.argv[1]))
