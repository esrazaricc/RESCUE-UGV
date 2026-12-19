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
