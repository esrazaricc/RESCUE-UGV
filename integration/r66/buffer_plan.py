"""Offline open tour of fixed observation poses. No publishers."""
from pathlib import Path
import math,json,itertools
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from geometry import inspect_path,read
B=Path(__file__).resolve().parent
data=json.loads((B/'targets.json').read_text())
goals=data['goals'];start=data['start'][:2]
free=np.frombuffer(read('test.pgm'),np.uint8).reshape(640,640)[::-1].copy()==254
from scipy.ndimage import distance_transform_edt
free=distance_transform_edt(free)>2.8
yy,xx=np.indices(free.shape)*.05-15.975
for x,y in data['aerial'].values():free &= (xx-x)**2+(yy-y)**2>1.30**2
grid=np.where(free[::-1],254,0).astype('uint8').tobytes()
def clear(a,b):return inspect_path([a,b],a,b,grid)['passed']
def idx(p):
    x,y=(int((v+16)*20) for v in p)
    if not free[y,x]:raise ValueError(p)
    return y*640+x
def pos(i):return [float(xx.flat[i]),float(yy.flat[i])]
def length(p):return sum(math.dist(a,b) for a,b in zip(p,p[1:]))
entrance={}
for k,(x,y,h) in goals.items():
    for r in [1.5,1.25,1.,.75,.5]:
        p=[x-r*math.cos(h),y-r*math.sin(h)]
        if clear(p,[x,y]):
            entrance[k]=p;break
    if k not in entrance:raise ValueError('Approach blocked '+k)
u=[];v=[];w=[]
for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
    mask=free&np.roll(free,(-dy,-dx),(0,1))&np.roll(free,-dy,0)&np.roll(free,-dx,1)
    mask[[0,-1],:]=False;mask[:,[0,-1]]=False
    i=np.flatnonzero(mask)
    u.extend(i);v.extend(i+dy*640+dx);w.extend([math.hypot(dx,dy)]*len(i))
graph=coo_matrix((w,(u,v)),shape=(free.size,free.size)).tocsr()
legs={}
for source,a in dict(START=start,**goals).items():
    a=a[:2];root=idx(a)
    dist,prev=dijkstra(graph,directed=False,indices=root,return_predecessors=True)
    for k,b in entrance.items():
        if source==k:continue
        j=idx(b);route=[b]
        if not math.isfinite(dist[j]):raise ValueError((source,k))
        while j!=root:
            route.append(pos(j));j=prev[j]
        route+=[pos(root),a];route.reverse()
        path=[a];i=0
        while i<len(route)-1:
            j=i+1
            while j+1<len(route) and clear(route[i],route[j+1]):j+=1
            if not clear(route[i],route[j]):raise ValueError('segment')
            path.append(route[j]);i=j
        path.append(goals[k][:2])
        if not all(inspect_path(path,a,goals[k],g)['passed'] for g in (grid,read('reference.pgm'))):raise ValueError('path')
        legs[source,k]=dict(source=source,target=k,length_m=length(path),points=path)
def tour(order):return [legs[i,j] for i,j in zip(('START',)+order,order)]
rank=sorted((sum(l['length_m'] for l in tour(o)),o) for o in itertools.permutations(goals))
out=dict(simulation_only=True,motion_authorized=False,registration_validated=False,ranking=rank,legs=tour(rank[0][1]),approach=entrance)
(B/'plan.json').write_text(json.dumps(out,indent=2))
print('R64_PLAN_OK',len(rank),rank[:2],[(l['target'],round(l['length_m'],2)) for l in out['legs']])
