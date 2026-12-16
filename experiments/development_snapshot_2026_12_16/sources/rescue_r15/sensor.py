"""Synthetic sensor server. Only map rectangles and unlabelled scan bins leave this process."""
import sys, json, math
import xml.etree.ElementTree as ET
import numpy as np
def scene(path):
    w=ET.parse(path).getroot().find('world')
    blocks=[]; people=[]
    if w is None or w.get('name')!='rescue_lab' or w.findall('include'):raise ValueError('Unsupported world: R14 lab SDF required')
    for m in w.findall('model'):
        name=m.get('name')
        if name in ('floor','r14'):continue
        x,y,z,roll,pitch,yaw=map(float,m.findtext('pose').split())
        if name.startswith('victim_'):people.append((x,y))
        elif name.startswith('debris_'):
            if max(abs(roll),abs(pitch),abs(yaw))>1e-6:raise ValueError('Axis aligned boxes required')
            a,b,_=map(float,m.findtext('link/collision/geometry/box/size').split())
            if min(a,b)<=0:raise ValueError('Invalid box')
            blocks.append((x,y,a,b))
        else:raise ValueError('Unknown model '+name)
    return blocks,people
def thickness(p,q,blocks):
    delta=np.subtract(q,p)
    total=0
    for x,y,a,b in blocks:
        lo=0.;hi=1.
        for v,t,c,w in zip(p,delta,(x,y),(a,b)):
            if abs(t)<1.e-8:
                if abs(v-c)>w/2:hi=-1
                continue
            f,g=(c-w/2-v)/t,(c+w/2-v)/t
            lo=max(lo,min(f,g));hi=min(hi,max(f,g))
        total+=max(0.,hi-lo)*math.dist(p,q)
    return total
def scan(pos,blocks,people,rng,mode):
    # Sparse approximation of range/azimuth cells with clutter. 80 samples at 5 Hz.
    air=len(pos)==3
    z=pos[2] if air else 0.
    pos=pos[:2]
    bins={}
    def add(r,b,amp,hz):
        cell=(round(r/.1),round(b/math.radians(3))%120)
        if cell not in bins:bins[cell]=rng.normal(0,.19,80)
        bins[cell]+=amp*np.sin(2*math.pi*hz*np.arange(80)/5+rng.uniform(0,6.28))
    for _ in range(36):add(rng.uniform(1,7),rng.uniform(-math.pi,math.pi),rng.uniform(0,.47),rng.uniform(.04,1.3))
    for q in people:
        r=math.hypot(math.dist(q,pos),z)
        if mode=="silent":continue
        if not .2<r<7:continue
        if air:
            # In the flattened lab all obstacles are 1.5 m high.
            mid=[(a+b)/2 for a,b in zip(q,pos)]
            wall=thickness(mid,q,blocks)*r/max(math.dist(q,pos),1e-8)
            if math.dist(q,pos)<1e-8:wall=1.5 if any(abs(q[0]-x)<=w/2 and abs(q[1]-y)<=h/2 for x,y,w,h in blocks) else 0.
        else:wall=thickness(pos,q,blocks)
        if mode=='opaque' and wall>0:continue
        amp=1.7*math.exp(-.44*wall)/(1+.021*r*r)
        add(r+rng.normal(0,.045),math.atan2(q[1]-pos[1],q[0]-pos[0])+rng.normal(0,.012),amp,.285+.065*math.sin(q[0]*1.39+q[1]))
    return [[r,b,np.round(w,3).tolist()] for (r,b),w in bins.items()]
if __name__=='__main__':
    blocks,people=scene(sys.argv[1])
    rng=np.random.default_rng(int(sys.argv[2]))
    floor=ET.parse(sys.argv[1]).getroot().find("world/model[@name='floor']")
    center=list(map(float,floor.findtext('pose').split()[:2]))
    dims=list(map(float,floor.findtext('link/visual/geometry/box/size').split()[:2]))
    print(json.dumps([blocks,center,dims]),flush=True)
    for line in sys.stdin:print(json.dumps(scan(json.loads(line),blocks,people,rng,sys.argv[3])),flush=True)
