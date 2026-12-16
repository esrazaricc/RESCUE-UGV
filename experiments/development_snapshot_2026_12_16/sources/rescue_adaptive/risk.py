"""Offline route screening for simulation only. Never relax a motion gate."""
import math
import numpy as np
from corridor import clearance
from reach import idx,R,O
from go import area,path_ok

LIMIT=5.0  # experimental upper bound, not a learned probability or safety rule

def screening(grid,start,c):
    m=(grid,(O,O),R)
    d=clearance(grid)
    via=[];records=[]
    old=[*c['via'],c['goal']]
    p=start[:2]
    for j,q in enumerate(old,1):
        finish=q[:2]
        length=math.dist(p,finish)
        if path_ok(m,[p,finish],finish)!='FREE':raise ValueError('BLOCKED_SECTION')
        a=np.floor((np.linspace(p,finish,math.ceil(length/.025)+1)-O)/R).astype(int)
        row=dict(section=j,from_xy=p,to_xy=finish,length_m=length,min_grid_clearance_m=float(d[a[:,1],a[:,0]].min()))
        if length>LIMIT:
            choices=[]
            for f in np.linspace(.30,.70,81):
                b=((1-f)*np.asarray(p)+f*np.asarray(finish)).tolist()
                longest=max(math.dist(p,b),math.dist(b,finish))
                free=float(d[idx(*b)])
                if longest>LIMIT or free<1.525 or math.dist(b,c['target'])<2.55:continue
                if area(*m,b)!='FREE':continue
                if any(path_ok(m,[x,y],y)!='FREE' for x,y in ((p,b),(b,finish))):continue
                choices.append((longest,-free,b))
            if not choices:raise ValueError('NO_SAFE_SPLIT '+str(j))
            longest,neg,b=min(choices)
            via.append([*b,math.atan2(finish[1]-b[1],finish[0]-b[0])])
            row.update(stop=b,stop_grid_clearance_m=-neg,max_leg_m=longest)
            print('EK DURUŞ',j,round(length,3),'m ->',b,'en uzun',round(longest,3),'m')
        else:row.update(max_leg_m=length)
        if j<len(old):via.append(q)
        records.append(row)
        p=finish
    c['via']=via
    return dict(experimental_limit_m=LIMIT,sections=records,priority_by_min_clearance=[z['section'] for z in sorted(records,key=lambda x:x['min_grid_clearance_m'])])
