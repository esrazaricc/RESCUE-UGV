"""Privileged geometry for isolated simulation teacher only. Not policy input."""
import heapq, math, pathlib, xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
P=pathlib.Path
RES=.10
X0=-15.; Y0=-15.230887994170189
N=301
MARGIN=1.15
# Include wheel/chassis and low obstacles; ground plane is explicitly excluded.
ZLO=.025; ZHI=.70

def pose(e):
    s=e.find('pose')
    if s is not None and s.attrib: raise ValueError('unsupported pose frame')
    a=list(map(float,('0 0 0 0 0 0' if s is None else s.text).split()))
    if len(a)!=6 or not np.isfinite(a).all():raise ValueError('invalid pose')
    x,y,z,r,p,w=a
    cr,sr,cp,sp,cw,sw=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(w),math.sin(w)
    R=np.array([[cw*cp,cw*sp*sr-sw*cr,cw*sp*cr+sw*sr],[sw*cp,sw*sp*sr+cw*cr,sw*sp*cr-cw*sr],[-sp,cp*sr,cp*cr]])
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=[x,y,z];return T

def transform(v,T):return v@T[:3,:3].T+T[:3,3]
def ij(xy):return tuple(np.rint((np.asarray(xy[:2])-[X0,Y0])/RES).astype(int))
def xy(c):return [X0+c[0]*RES,Y0+c[1]*RES]
def clip(poly,z,lower):
    out=[]
    if len(poly)==0:return out
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        aa=a[2]>=z if lower else a[2]<=z;bb=b[2]>=z if lower else b[2]<=z
        if aa:out.append(a)
        if aa!=bb:out.append(a+(b-a)*((z-a[2])/(b[2]-a[2])))
    return out

def obj(path):
    v=[];faces=[]
    with P(path).open(errors='strict') as f:
        for line in f:
            s=line.split()
            if not s:continue
            if s[0]=='v':v.append([float(x) for x in s[1:4]])
            elif s[0]=='f':
                ids=[int(x.split('/')[0]) for x in s[1:] if not x.startswith('#')]
                ids=[i-1 if i>0 else len(v)+i for i in ids]
                if len(ids)<3 or min(ids)<0 or max(ids)>=len(v):raise ValueError('invalid face '+str(path))
                faces.append(ids)
    a=np.asarray(v,float)
    if a.ndim!=2 or a.shape[1]!=3 or not np.isfinite(a).all() or not faces:raise ValueError('invalid OBJ '+str(path))
    return a,faces

def raster(source):
    source=P(source);w=ET.parse(source).getroot().find('world')
    if w.get('name')!='rescue_disaster_30x30_v4' or w.findall('include'):raise ValueError('unexpected world')
    image=Image.new('L',(N,N));draw=ImageDraw.Draw(image);meshcache={};counts={};victims={}
    def paint(poly):
        if len(poly)==0:return
        q=[((float(a[0])-X0)/RES,(float(a[1])-Y0)/RES) for a in poly]
        if len(q)>=3:draw.polygon(q,fill=1)
        elif len(q)==2:draw.line(q,fill=1,width=1)
        else:draw.point(q[0],fill=1)
    for m in w.findall('model'):
        name=m.get('name');M=pose(m)
        if name=='rescue_ugv':start=M[:3,3].tolist();start_yaw=math.atan2(M[1,0],M[0,0]);continue
        if name.startswith('victim_'):
            victims[name]=M[:2,3].tolist();continue
        for l in m.findall('link'):
            for c in l.findall('collision'):
                T=M@pose(l)@pose(c);g=c.find('geometry');kind=list(g)[0].tag;counts[kind]=counts.get(kind,0)+1
                if kind=='plane' and name=='ground':continue
                if kind=='box':
                    s=np.array(list(map(float,g.findtext('box/size').split())))/2
                    if np.any(s<=0):raise ValueError('box size')
                    pts=transform(np.array([[x,y,z] for x in [-s[0],s[0]] for y in [-s[1],s[1]] for z in [-s[2],s[2]]]),T)
                    if pts[:,2].max()>=ZLO and pts[:,2].min()<=ZHI:
                        # Conservative axis-aligned bounding box of transformed solid.
                        a=pts.min(0);b=pts.max(0);paint([[a[0],a[1]],[a[0],b[1]],[b[0],b[1]],[b[0],a[1]]])
                elif kind=='mesh':
                    uri=g.findtext('mesh/uri');path=(source.parent/uri).resolve()
                    if not path.is_file() or path.suffix.lower()!='.obj':raise ValueError('missing/unsupported collision mesh '+str(path))
                    if g.find('mesh/submesh') is not None:raise ValueError('unsupported submesh')
                    if path not in meshcache:meshcache[path]=obj(path)
                    v,faces=meshcache[path];scale=np.array(list(map(float,g.findtext('mesh/scale','1 1 1').split())))
                    if scale.shape!=(3,) or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('invalid mesh scale')
                    v=transform(v*scale,T)
                    if v[:,2].max()<ZLO or v[:,2].min()>ZHI:continue
                    for f in faces:
                        poly=v[f]
                        if poly[:,2].max()<ZLO or poly[:,2].min()>ZHI:continue
                        # Project entire face if its height overlaps the slab, conservative for slanted faces.
                        # OBJ polygons are rasterized directly; no unsupported physics claims.
                        # Diagnostic alternative only: clip faces to the height slab before projection.
                        poly=clip(poly,ZLO,True)
                        poly=clip(poly,ZHI,False)
                        paint(poly)
                else:raise ValueError('unsupported collision geometry '+kind)
    if len(victims)!=3:raise ValueError('expected three victims')
    # Victims have visual-only bodies: reserve a conservative disk around their origins.
    for v in victims.values():
        x,y=ij(v);r=8;draw.ellipse((x-r,y-r,x+r,y+r),fill=1)
    a=np.array(image,dtype=bool);a[[0,-1],:]=True;a[:,[0,-1]]=True
    clearance=distance_transform_edt(~a)*RES
    return clearance,{'start_world_pose':[start[0],start[1],start_yaw,start[2]],'victims':victims,'collision_counts':counts,'unique_meshes':len(meshcache),'grid_resolution_m':RES,'margin_m':MARGIN,'height_slab_m':[ZLO,ZHI]}

def clear_at(grid,p):
    x,y=ij(p)
    return float(grid[y,x]) if 0<=x<grid.shape[1] and 0<=y<grid.shape[0] else 0.
def line_clear(grid,a,b,margin=MARGIN):
    n=max(2,int(math.ceil(math.dist(a[:2],b[:2])/(RES/3)))+1)
    return all(clear_at(grid,p)>=margin for p in np.linspace(a[:2],b[:2],n))
def plan(grid,start,victims):
    start=tuple(ij(start));h,w=grid.shape
    def valid(c):x,y=c;return 0<=x<w and 0<=y<h and grid[y,x]>=MARGIN
    if not valid(start):raise ValueError('initial pose has insufficient conservative collision clearance')
    goals={}
    for name,v in victims.items():
        for y in range(h):
            for x in range(w):
                if not valid((x,y)):continue
                q=xy((x,y));d=math.dist(q,v)
                if 2.55<=d<=2.95:
                    # Check line toward victim until 1.0 m from model origin (victim exclusion disk).
                    end=np.asarray(v)+(np.asarray(q)-v)/d*1.0
                    approach=np.asarray(v)+(np.asarray(q)-v)/d*2.15
                    if line_clear(grid,q,end,.15) and line_clear(grid,q,approach):goals.setdefault((x,y),name)
    if not goals:raise ValueError('no candidate observation cells')
    pq=[(0.,start)];cost={start:0.};parent={};end=None
    while pq:
        d,c=heapq.heappop(pq)
        if d!=cost[c]:continue
        if c in goals:end=c;break
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]:
            n=(c[0]+dx,c[1]+dy)
            if not valid(n) or (dx and dy and (not valid((c[0]+dx,c[1])) or not valid((c[0],c[1]+dy)))):continue
            nd=d+math.hypot(dx,dy)*RES
            if nd<cost.get(n,float('inf')):cost[n]=nd;parent[n]=c;heapq.heappush(pq,(nd,n))
    if end is None:raise ValueError('no route under conservative clearance; no movement authorized')
    cells=[end]
    while cells[-1]!=start:cells.append(parent[cells[-1]])
    cells.reverse();points=[xy(c) for c in cells];simple=[points[0]];i=0
    while i<len(points)-1:
        j=len(points)-1
        while j>i+1 and not line_clear(grid,points[i],points[j]):j-=1
        if not line_clear(grid,points[i],points[j]):raise ValueError('route segment clearance')
        simple.append(points[j]);i=j
    return goals[end],simple,cost[end]
