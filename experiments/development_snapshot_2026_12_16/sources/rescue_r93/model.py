import numpy as np,json
from pathlib import Path

def read_pair(depth,scan,meta):
    if depth is None or scan is None or abs(meta['depth'][0]-meta['lidar'][0])>100_000_000:
        return None
    if depth.shape!=(240,320) or scan.ndim!=1:return None
    a,b,lo,hi=meta['geometry']
    ray=a+np.arange(scan.size)*b
    v=scan[np.isfinite(scan)&(abs(ray)<=np.deg2rad(10))&(scan>=lo)&(scan<=hi)]
    d=depth[90:150,120:200]
    d=d[np.isfinite(d)&(d>0)]
    if len(d)<10 or len(v)<10:return None
    return np.array([np.median(d),np.median(v)],dtype=float)

def change(start,end):
    if start is None or end is None:return None
    return np.log(start/end)

def data():
    obs=[];other=[]
    with np.load('samples.npz',allow_pickle=False) as z:
        for i,r in enumerate(json.loads(Path('index.json').read_text())):
            fs=r['frames']
            measures=[read_pair(z[f'{i}_{j}_depth'],z[f'{i}_{j}_lidar'],m) for j,m in enumerate(fs)]
            obstacle=r['category']=='UNEXPECTED_OBSTACLE'
            for j in range(1,len(fs)):
                assert all(fs[0][k][0]<fs[j][k][0] and fs[j][k][1]<=r['decision'] for k in ('depth','lidar'))
                if obstacle:
                    assert all((fs[j][k][1]<r['spawn'])==(j==1) for k in ('depth','lidar'))
                x=change(measures[0],measures[j])
                row=dict(id=r['id'],category=r['category'],x=x.tolist() if x is not None else None,
                         label=j-1 if obstacle else None)
                (obs if obstacle else other).append(row)
    return obs,other

def fit(X,y):
    # L2 logistic regression with an unpenalized intercept
    A=np.c_[X,np.ones(len(X))]
    w=np.zeros(A.shape[1])
    reg=np.eye(len(w));reg[-1,-1]=0
    for _ in range(50):
        p=1/(1+np.exp(-A@w))
        step=np.linalg.solve(A.T@(A*(p*(1-p))[:,None])+reg,A.T@(p-y)+reg@w)
        w-=step
        if np.linalg.norm(step)<1e-10:break
    return w
def score(w,x):
    return float(1/(1+np.exp(-(np.asarray(x)@w[:-1]+w[-1]))))
def diagnostic(weights,x):
    if x is None or not np.all(np.isfinite(x)):return 'UNKNOWN'
    d=score(weights['depth'],x[:1])>=.5
    l=score(weights['lidar'],x[1:])>=.5
    f=score(weights['joint'],x)>=.5
    if d!=l or d!=f:return 'DISAGREE'
    return 'CHANGE' if f else 'NO_CHANGE'
def models(X,y):
    return dict(joint=fit(X,y),depth=fit(X[:,:1],y),lidar=fit(X[:,1:],y))
