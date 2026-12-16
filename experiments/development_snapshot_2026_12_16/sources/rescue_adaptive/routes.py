import math
import numpy as np
from reach import idx,masks,O,R
from go import area,path_ok

def select(grid,start,case):
    m=(grid,(O,O),R)
    seen,stop=masks(grid,start)
    t=case['target']
    base=case['goal'][2]
    candidates=[]
    for deg in range(-180,180):
        h=base+math.radians(deg)
        q=[t[0]-2*math.cos(h),t[1]-2*math.sin(h),math.remainder(h,2*math.pi)]
        if area(*m,q)!='FREE' or not seen[idx(*q[:2])]:continue
        if abs(deg)>16:continue
        candidates.append((abs(deg),q))
    selected=[]
    for _,q in sorted(candidates):
        if all(math.dist(q[:2],u[:2])>.16 for u in selected):selected.append(q)
        if len(selected)==3:break
    if not selected:raise ValueError('NO_VIEWPOINT '+case['id'])
    case['goal']=selected[0]
    case['alternatives']=selected[1:]
    g=case['goal'][:2]
    direct=path_ok(m,[start,g],g)
    case['direct']=direct
    if direct=='FREE':return
    if math.dist(start[:2],g)>12:
        from corridor import corridor
        case['via']=corridor(grid,start,g)
        print('SOUTH',case['via'])
        return
    # Prefer a wide safe stop before a bend. Nav2 must still validate both legs.
    yy,xx=np.nonzero(seen&stop)
    xy=np.column_stack((xx,yy))*R+O+R/2
    a=np.linalg.norm(xy-start,axis=1)
    b=np.linalg.norm(xy-g,axis=1)
    ok=(a>.95)&(b>1.)&(np.linalg.norm(xy-t,axis=1)>2.55)
    for k in np.argsort(np.where(ok,a+b+.2*abs(a-b),np.inf)):
        if not ok[k]:break
        q=xy[k].tolist()
        if not all(area(*m,[q[0]+dx,q[1]+dy])=='FREE' for dx,dy in [(-.15,0),(.15,0),(0,-.15),(0,.15)]):continue
        if path_ok(m,[start,q],q)!='FREE' or path_ok(m,[q,g],g)!='FREE':continue
        if not all(area(*m,p,False)=='FREE' for p in np.linspace(start,q,24) for p in ([p[0]-.13,p[1]],[p[0]+.13,p[1]])):continue
        case['bend']=[*q,math.atan2(g[1]-q[1],g[0]-q[0])]
        break
