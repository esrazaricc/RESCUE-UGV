"""Controller. No scene file, person IDs, target list or target count as input."""
import math, json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
def detect(scan,p,z=0.):
    hits=[]
    for r,b,w in scan:
        arr=np.asarray(w)
        power=np.abs(np.fft.rfft((arr-arr.mean())*np.hanning(len(arr)),n=256))/20
        k=power.argmax()
        if .15<=k*5/256<=.45 and power[k]>.44:
            t=math.radians(3*b)
            if z and .1*r<=z+.1:continue
            horizontal=math.sqrt((.1*r)**2-z*z)
            hits.append((p[0]+horizontal*math.cos(t),p[1]+horizontal*math.sin(t)))
    return hits
def combine(scans):
    pts=[(x,y,i) for i,s in enumerate(scans) for x,y in s['hits']]
    candidates=[]
    for x,y,i in pts:
        match={}
        for u,v,k in pts:
            d=math.hypot(x-u,y-v)
            if d<.52 and (k not in match or d<match[k][0]):match[k]=(d,u,v)
        if len(match)<3:continue
        baseline=max(math.dist(scans[j]['p'],scans[k]['p']) for j in match for k in match)
        if baseline<1.4:continue
        xy=np.median([v[1:] for v in match.values()],axis=0)
        candidates.append((len(match),xy.tolist()))
    results=[]
    for count,xy in sorted(candidates,reverse=True):
        if all(math.dist(xy,r['xy'])>.75 for r in results):results.append(dict(xy=xy,views=count))
    return results
def network(blocks,L,R,B,T):
    y,x=np.mgrid[B:T+.1:.5,L:R+.1:.5]
    xy=np.stack((x,y),axis=-1).reshape(-1,2)
    free=np.ones(len(xy),bool)
    for u,v,w,h in blocks:
        free &= (abs(xy[:,0]-u)>w/2+.85)|(abs(xy[:,1]-v)>h/2+.85)
    ids=np.arange(len(xy)).reshape(x.shape)
    edges=[]
    for a,b in [(ids[:,1:],ids[:,:-1]),(ids[1:],ids[:-1])]:
        ok=free[a]&free[b];edges.extend(zip(a[ok],b[ok]))
    if not edges:raise RuntimeError('NO_FREE_ROUTE')
    i,j=zip(*edges)
    net=coo_matrix((np.full(len(i),.5),(i,j)),shape=(len(xy),)*2).tocsr()
    origin=np.argmin(np.linalg.norm(xy,axis=1))
    if not free[origin]:raise RuntimeError('BLOCKED_START')
    dist=dijkstra(net,directed=False,indices=origin)
    return net,xy,origin,np.flatnonzero(np.isfinite(dist))
def mission(blocks,read,drive,save,center,dims):
    cx,cy=center
    L,R=math.ceil(cx-dims[0]/2+1),math.floor(cx+dims[0]/2-1)
    B,T=math.ceil(cy-dims[1]/2+1),math.floor(cy+dims[1]/2-1)
    if not (L<=0<=R and B<=0<=T and max(dims)<=40):raise ValueError('Invalid bounds')
    net,xy,idx,reachable=network(blocks,L,R,B,T)
    region=np.mgrid[L:R+.1:1,B:T+.1:1].reshape(2,-1).T
    stations=reachable[::2]
    cov=np.linalg.norm(xy[stations,None]-region,axis=-1)<=5.5
    seen=np.zeros(len(region),int)
    result=dict(center=center,dims=dims,blocks=blocks,scans=[],tracks=[],route=[[0.,0.]],coverage=0.,status='SCANNING')
    used=[]
    def sample(point):
        hits=detect(read(point),point)
        seen[:]+=(np.linalg.norm(region-point,axis=1)<=5.5)
        used.append(point)
        result['scans'].append(dict(p=point,hits=hits,step=len(result['route'])-1))
        result['tracks']=combine(result['scans'])
        result['coverage']=round(float((seen>=3).mean()),4)
        print('SCAN',len(used),'TRACKS',len(result['tracks']),'GEOMETRIC_COVERAGE',result['coverage'],flush=True)
        save(result)
    sample([0.,0.])
    while len(used)<48 and np.any(seen<3):
        dist,pred=dijkstra(net,directed=False,indices=idx,return_predecessors=True)
        gain=cov@(seen<3).astype(float)
        value=gain/(1+dist[stations]/10)
        value[np.min(np.linalg.norm(xy[stations,None]-np.array(used),axis=2),axis=1)<1.55]=0
        if max(value)<=0:break
        target=stations[np.argmax(value)]
        path=[int(target)]
        while path[-1]!=idx:
            k=int(pred[path[-1]])
            if k<0:raise RuntimeError('NO_ROUTE')
            path.append(k)
        path=path[::-1]
        corners=[path[z] for z in range(1,len(path)-1) if path[z+1]-path[z]!=path[z]-path[z-1]]+[target]
        for c in corners:
            point=drive(xy[c].tolist())
            result['route'].append(point)
        idx=target
        sample(point)
    result['status']='SCAN_FINISHED' if np.all(seen>=3) else 'INCOMPLETE_COVERAGE'

    result.update(ground_status=result['status'],ground_coverage=result['coverage'],
                  ground_tracks=result['tracks'],ground_steps=len(result['route']),ground_scans=len(used))
    # Boustrophedon over the entire known map, regardless of target count.
    # Keep XY separate from ground waypoints; height belongs to the sensor model.
    stations=[]
    for k,y in enumerate(np.linspace(B,T,math.ceil((T-B)/2.5)+1)):
        row=np.linspace(L,R,math.ceil((R-L)/2.5)+1)
        stations.extend([[float(x),float(y)] for x in (row[::-1] if k%2 else row)])
    for p in stations:
        hits=detect(read(p+[3.]),p,3.)
        result['route'].append(p)
        result['scans'].append(dict(p=p,hits=hits,platform='air',step=len(result['route'])-1))
        seen[:]+=(np.linalg.norm(region-p,axis=1)<=5.5)
    result['coverage']=round(float((seen>=3).mean()),4)
    result['tracks']=combine(result['scans'])
    result['status']='SCAN_FINISHED' if np.all(seen>=3) else 'INCOMPLETE_COVERAGE'
    result['air_scans']=len(stations)
    result['motion_authorized']=False
    for t in result['tracks']:
        t['sources']={key:sum(any(math.dist(t['xy'],h)<.52 for h in s['hits']) for s in result['scans'] if s.get('platform','ground')==key) for key in ['ground','air']}
    save(result)
    return result
