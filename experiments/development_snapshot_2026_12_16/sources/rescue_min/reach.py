import sys,json,math,struct,zlib
from collections import deque
from pathlib import Path
import numpy as np
from build_map import build,pose,center,ET,O,R,N
from go import area,goals

def masks(g,robot):
    # Capped Euclidean distance transform, in cells
    x=np.arange(g.shape[1])
    left=x-np.maximum.accumulate(np.where(g>0,x,-10000),axis=1)
    right=np.minimum.accumulate(np.where(g>0,x,10000)[:,::-1],axis=1)[:,::-1]-x
    dx2=np.minimum(left,right)**2
    d2=dx2.copy()
    for dy in range(1,math.ceil(1.45/R)+1):
        np.minimum(d2[dy:],dx2[:-dy]+dy*dy,out=d2[dy:])
        np.minimum(d2[:-dy],dx2[dy:]+dy*dy,out=d2[:-dy])
    lower=np.sqrt(d2)*R-R/math.sqrt(2)
    # Also allow for snapping an arbitrary pose to the cell centre.
    route=lower>=1.+R/math.sqrt(2)
    stop=lower>=1.35+R/math.sqrt(2)
    seen=np.zeros_like(route)
    j,i=idx(*robot[:2])
    if not (0<=j<N and 0<=i<N and route[j,i]):raise ValueError('START_ROUTE_CLEARANCE')
    todo=deque([(j,i)]);seen[j,i]=True
    while todo:
        j,i=todo.popleft()
        for y,x in ((j+1,i),(j-1,i),(j,i-1),(j,i+1)):
            if 0<=y<N and 0<=x<N and route[y,x] and not seen[y,x]:
                seen[y,x]=True;todo.append((y,x))
    return seen,stop

def idx(x,y):return math.floor((y-O)/R),math.floor((x-O)/R)

def choices(grid,robot,t,seen,stop):
    j,i=np.nonzero(seen&stop)
    x,y=O+(i+.5)*R,O+(j+.5)*R
    rng=np.hypot(x-t[0],y-t[1])
    nearest=None
    if len(rng):
        k=np.argmin(rng); nearest=[round(float(rng[k]),3),round(float(x[k]),3),round(float(y[k]),3)]
    original=[area(grid,(O,O),R,p) for p in goals(robot,t)]
    a=math.atan2(robot[1]-t[1],robot[0]-t[0])
    valid=[]
    for deg in range(-180,180):
        b=a+math.radians(deg)
        u,v=t[0]+2*math.cos(b),t[1]+2*math.sin(b)
        j,i=idx(u,v)
        if 0<=j<N and 0<=i<N and seen[j,i] and area(grid,(O,O),R,(u,v))=='FREE':
            valid.append((deg,[u,v,math.atan2(t[1]-v,t[0]-u)]))
    selected=[]
    for preferred in [0,45,-45]:
        avail=[(deg,p) for deg,p in valid if all(math.dist(p[:2],q[:2])>.25 for q in selected)]
        if avail:selected.append(min(avail,key=lambda z:abs(math.remainder(z[0]-preferred,360)))[1])
    return dict(original=original,reachable_samples=len(valid),nearest_m_xy=nearest,goals=selected,target=t)

def png(p,img):
    def chunk(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
    data=b''.join(b'\0'+row.tobytes() for row in img[::-1])
    p.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',N,N,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(data))+chunk(b'IEND',b''))

def audit(src,d):
    grid=build(src,d)
    w=ET.parse(src).find('world')
    robot=pose(w.find("model[@name='rescue_ugv']"))
    seen,stop=masks(grid,robot)
    img=np.full((N,N,3),[234,238,244],dtype='uint8')
    img[grid>0]=[35,45,65];img[seen]=[167,212,246];img[seen&stop]=[90,195,170]
    yy,xx=np.ogrid[:N,:N]
    def ring(pos,radius,color):
        j,i=idx(*pos[:2]);ds=np.hypot(xx-i,yy-j)
        img[abs(ds-radius/R)<1.3 if radius else ds<=6]=color
    ring(robot,0,[25,70,255])
    result={}
    for m in w.findall('model'):
        name=m.get('name','')
        if not name.startswith('victim_'):continue
        t=center(m,src)
        row=choices(grid,robot,t,seen,stop)
        print('REACH',name,'2m/360',row['reachable_samples'],'nearest_m_xy',row['nearest_m_xy'])
        ring(t,2,[255,151,39]);ring(t,0,[232,45,63])
        for goal in row['goals']:ring(goal,0,[0,100,60])
        result[name]=row
    png(d/'reach.png',img)
    (d/'reach.json').write_text(json.dumps(result,indent=2))
    print('MAP_REPORT',d/'reach.png')
    return result

if __name__=='__main__':
    data=audit(Path(sys.argv[1]),Path(sys.argv[2]))
    if not any(r['goals'] for r in data.values()):
        print('NO_REACHABLE_2M_SAMPLE - no motion')
        (Path(sys.argv[2])/'result.json').write_text('{"result":"NO_REACHABLE_2M_SAMPLE","sent":0}')
        sys.exit(3)
