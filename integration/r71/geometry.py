"""Closed cell vs line segment test, in grid coordinates. No ROS needed."""
from pathlib import Path
import math
B=Path(__file__).resolve().parent
def read(name):
    head,w,m,raw=(B/name).read_bytes().split(b'\n',3)
    if (head,w,m)!=(b'P5',b'640 640',b'255') or len(raw)!=640**2 or set(raw)!={0,254}:raise ValueError('PGM')
    return raw
ref=read('reference.pgm')
def hit(x,y,u,v,i,j):
    lo,hi=0.,1.
    for p,d,c in ((x,u-x,i),(y,v-y,j)):
        if d==0:
            if p<c or p>c+1:return False
        else:
            a,b=(c-p)/d,(c+1-p)/d
            lo=max(lo,min(a,b));hi=min(hi,max(a,b))
            if lo>hi:return False
    return True
def inspect_path(points,start,goal,grid=ref):
    if len(points)<2 or any(len(p)!=2 or not all(math.isfinite(z) and -16<z<16 for z in p) for p in points):
        return dict(passed=False,error='INVALID_PATH')
    first=math.dist(points[0],start[:2]);last=math.dist(points[-1],goal[:2])
    coords=[((x+16)*20,(y+16)*20) for x,y in points]
    cells=set()
    for (x,y),(u,v) in zip(coords,coords[1:]):
        for i in range(math.ceil(min(x,u))-1,math.floor(max(x,u))+1):
            for j in range(math.ceil(min(y,v))-1,math.floor(max(y,v))+1):
                if (not (0<=i<640 and 0<=j<640) or grid[(639-j)*640+i]!=254) and hit(x,y,u,v,i,j):cells.add((i,j))
    return dict(passed=first<=.15 and last<=.15 and not cells,start_error_m=first,end_error_m=last,
                excluded_cells_xy_m=[[round(i*.05-15.975,3),round(j*.05-15.975,3)] for i,j in sorted(cells)])
