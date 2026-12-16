import numpy as np,math
from scipy.spatial.transform import Rotation
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M
from guidance13 import outside,buffer
def error(p,yaw,q):
    return abs(math.remainder(math.atan2(q[1]-p[1],q[0]-p[0])-yaw,math.tau))
def options(a,m,visited,cost,stats,targets,first):
    q=np.array(next(t['map_hint'] for t in targets if t['id']=='A003'))
    p=np.array(m['map_chassis_xyz'][:2])
    g=a['grid'];r=float(a['resolution'])
    if m['frame_id']!='map' or g.size>250000:raise ValueError('MAP')
    yaw=Rotation.from_quat(a['origin_quaternion']).as_euler('xyz')[2]
    guard=MapGuard(g,r,a['origin_xyz'][:2],yaw)
    y,x=np.where((g==0)&(guard.known-r*math.sqrt(2)>=1.55))
    pts=(np.stack([x,y],axis=-1)+.5)*r@guard.rot.T+guard.origin
    d=np.linalg.norm(pts-p,axis=1)
    keep=(d>=.70)&(d<=1.4)
    for t in targets:keep&=np.linalg.norm(pts-t['map_hint'],axis=1)>=buffer(t)+r
    for h in visited:keep&=np.linalg.norm(pts-h[:2],axis=1)>.52
    local=[b for b in pts[keep] if (cost is None or cost.clearance(b)>=1.30) and guard.check([p,b]) and outside([p,b],targets) and point_report(guard,b,[],STOP_MARGIN_M)['verified']]
    stats.update(mode='SETUP' if first else 'FACE_A003',local=len(local))
    if not local:return []
    loc=np.array(local)
    def score(b):
        ray=np.linspace(b,q,100)[5:90]
        coords=np.floor((ray-guard.origin)@guard.rot/r).astype(int)
        if ((coords<0).any() or (coords[:,0]>=g.shape[1]).any() or (coords[:,1]>=g.shape[0]).any()):return 50.
        cells=g[coords[:,1],coords[:,0]]
        return math.dist(b,q)+.1*(cells==-1).sum()+2*(cells>0).sum()
    scores=np.array([score(b) for b in loc])
    order=[]
    for i,b in enumerate(loc):
        heading=math.atan2(*(b-p)[::-1])
        if first:
            u=loc-b;v=q-loc
            dist=np.linalg.norm(u,axis=1)
            ix=np.flatnonzero((dist>=.85)&(dist<=1.27)&((u*v).sum(1)>=.99*dist*np.linalg.norm(v,axis=1)))
            if not len(ix):continue
            for j in ix[np.argsort(scores[ix])[:3]]:
                c=loc[j]
                if guard.check([b,c]) and outside([b,c],targets):
                    order.append((scores[j]+.2*math.dist(b,p),i,heading,c.tolist()));break
        elif error(b,heading,q)<math.radians(14):
            order.append((scores[i]+error(b,heading,q),i,heading,None))
    choices=[];preview=[]
    for _,i,heading,end in sorted(order):
        b=loc[i]
        if all(math.dist(b,x[:2])>.24 for x in choices):
            choices.append([*b.tolist(),heading]);preview.append(end)
        if len(choices)>=6:break
    stats.update(preview=preview)
    return choices
