"""Static route proposal. Nav2 plans and checks each section again at run time."""
import math,heapq
import numpy as np
from reach import idx,O,R
from go import path_ok,area

def clearance(grid):
    x=np.arange(grid.shape[1])
    l=x-np.maximum.accumulate(np.where(grid!=0,x,-10000),axis=1)
    r=np.minimum.accumulate(np.where(grid!=0,x,10000)[:,::-1],axis=1)[:,::-1]-x
    dx=np.minimum(l,r)**2
    sq=dx.copy()
    for k in range(1,45):
        np.minimum(sq[k:],dx[:-k]+k*k,out=sq[k:])
        np.minimum(sq[:-k],dx[k:]+k*k,out=sq[:-k])
    return np.sqrt(sq)*R-R/math.sqrt(2)

def corridor(grid,start,end):
    m=(grid,(O,O),R)
    start,end=start[:2],end[:2]
    if any(area(*m,x)!='FREE' for x in (start,end)):raise ValueError('ENDPOINT_CLEARANCE')
    d=clearance(grid)
    s=idx(*start);e=idx(*end)
    dist={s:0.};prev={};heap=[(0.,s)]
    while heap:
        cost,u=heapq.heappop(heap)
        if cost!=dist[u]:continue
        if u==e:break
        i,j=u
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
            v=(i+di,j+dj)
            if not(0<=v[0]<len(d) and 0<=v[1]<d.shape[1]) or d[v]<1.20:continue
            c=cost+math.hypot(di,dj)*(1+12*max(1.78-d[v],0)**2)
            if c<dist.get(v,math.inf):
                dist[v]=c;prev[v]=u;heapq.heappush(heap,(c,v))
    if e not in dist:raise ValueError('SOUTH_DISCONNECTED')
    p=[end];u=e
    while u!=s:
        u=prev[u]
        if u!=s and d[u]>=1.525:p.append([O+(u[1]+.5)*R,O+(u[0]+.5)*R])
    p.append(start);p.reverse()
    points=[start];i=0
    while i<len(p)-1:
        for k in range(len(p)-1,i,-1):
            q=p[k];length=math.dist(p[i],q)
            if length>6.5 or (k<len(p)-1 and math.dist(q,end)<1.15):continue
            a=np.floor((np.linspace(p[i],q,math.ceil(length/.025)+1)-O)/R).astype(int)
            if d[a[:,1],a[:,0]].min()<1.19:continue
            if path_ok(m,[p[i],q],q)!='FREE':continue
            points.append(q);i=k;break
        else:raise ValueError('NO_SAFE_STOP')
    return [[*q,math.atan2(r[1]-q[1],r[0]-q[0])] for q,r in zip(points[1:],points[2:])]
