"""Pure geometry, visual evidence memory and bounded skill candidate generation."""
import math
from collections import deque
import numpy as np
import cv2

def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3]);i=max(0,x2-x1)*max(0,y2-y1)
    return i/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i,1e-9)

def observation(boxes,depth,pose):
    # Both camera definitions have equal pose and image dimensions. Actual registration and depth
    # convention remain unvalidated. These are candidate estimates, not certified victim positions.
    if depth.shape!=(240,320):raise ValueError('expected depth 240x320')
    valid=[]
    for b in boxes:
        x=np.asarray(b['xyxy'],float);c=float(b['conf'])
        if np.isfinite([*x,c]).all() and c>=.65 and x[2]-x[0]>=8 and x[3]-x[1]>=5:valid.append(b)
    if not valid:return None
    b=max(valid,key=lambda q:q['conf']);x1,y1,x2,y2=np.clip(b['xyxy'],[0,0,0,0],[319,239,320,240]);cx=(x1+x2)/2;cy=(y1+y2)/2
    # Stereographic bearing approximation, configured 80 degree HFOV. Never use hidden world pose.
    angle=-2*math.atan((cx-159.5)/160*math.tan(math.radians(20)))
    ix0=int(x1+.25*(x2-x1));ix1=max(ix0+1,int(x2-.25*(x2-x1)));iy0=int(y1+.25*(y2-y1));iy1=max(iy0+1,int(y2-.25*(y2-y1)))
    patch=depth[iy0:iy1,ix0:ix1];v=patch[np.isfinite(patch)&(patch>.15)&(patch<12)]
    d=None;xy=None;spread=None
    if len(v)>=12 and len(v)>=.70*patch.size:
        q=np.percentile(v,[20,50,80]);spread=float(q[2]-q[0]);
        if spread<=max(.35,.20*q[1]):
            d=float(q[0]);x,y,yaw=pose;xy=[x+.36*math.cos(yaw)+d*math.cos(yaw+angle),y+.36*math.sin(yaw)+d*math.sin(yaw+angle)]
    return dict(conf=float(b['conf']),box=list(map(float,b['xyxy'])),bearing=angle,distance=d,xy=xy,depth_spread=spread,pose=list(pose))

class Track:
    def __init__(self):self.rows=deque(maxlen=3);self.stamp=-1
    def update(self,o,stamp):
        if stamp<=self.stamp:raise ValueError('duplicate frame')
        self.stamp=stamp
        if o is None:self.rows.clear();return 0
        if self.rows:
            prev=self.rows[-1];same_pose=math.dist(prev['pose'][:2],o['pose'][:2])<.05 and abs(wrap(prev['pose'][2]-o['pose'][2]))<.05
            if not same_pose or iou(prev['box'],o['box'])<.45:self.rows.clear()
            elif prev['xy'] is not None and o['xy'] is not None and math.dist(prev['xy'],o['xy'])>.5:self.rows.clear()
        self.rows.append(o);return len(self.rows)
    def confirmed(self):
        return len(self.rows)==3 and all(o['xy'] is not None for o in self.rows) and max(math.dist(a['xy'],b['xy']) for a in self.rows for b in self.rows)<=.5
    def clear(self):self.rows.clear()

class Grid:
    def __init__(self,a,res,origin,slam=False):
        self.a=np.asarray(a);self.res=float(res);self.origin=np.array(origin,float);self.slam=slam
        if self.a.ndim!=2 or not .01<=self.res<=.25 or not np.isfinite(self.origin).all():raise ValueError('grid geometry')
        bad=(self.a!=0) if slam else ((self.a>=254)|(self.a<0));free=(~bad).astype('uint8');self.dist=cv2.distanceTransform(np.pad(free,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]*self.res
    def cell(self,p):
        c,r=np.floor((np.asarray(p)-self.origin)/self.res).astype(int);return (r,c) if 0<=r<self.a.shape[0] and 0<=c<self.a.shape[1] else None
    def clearance(self,p):
        c=self.cell(p);return float(self.dist[c]-math.sqrt(2)*self.res) if c is not None else -1.
    def safe(self,p,clear=1.15):
        c=self.cell(p);return c is not None and (self.a[c]==0 if self.slam else self.a[c]<253) and self.clearance(p)>=clear
    def unknown_fraction(self,p):
        c=self.cell(p)
        if c is None:return 0.
        r,k=c;n=round(2/self.res);a=self.a[max(0,r-n):r+n+1,max(0,k-n):k+n+1];return float(np.mean(a==-1)) if self.slam else 0.

def samples(points,spacing=.05):
    p=np.array(points,float)
    if len(p)<2:return p
    return np.concatenate([np.linspace(a,b,max(2,int(math.ceil(np.linalg.norm(b-a)/spacing))+1)) for a,b in zip(p[:-1],p[1:])])

def path_safe(points,g,s,limit=3.):
    p=np.asarray(points,float)
    if len(p)<2 or not np.isfinite(p).all() or np.linalg.norm(np.diff(p,axis=0),axis=1).sum()>limit:return False
    return all(g.safe(x,1.15) and s.safe(x,.88) for x in samples(p))

def candidates(pose,g,s,visited,spun,target=None):
    x,y,a=pose;out=[]
    headings=[a+math.radians(i) for i in (0,30,-30,60,-60,90,-90,135,-135,180)] if target is None else [math.atan2(target[1]-y,target[0]-x)+math.radians(i) for i in (0,20,-20)]
    for yaw in headings:
        for d in ([.75,1.25,1.75] if target is None else [.55,.8]):
            q=[x+d*math.cos(yaw),y+d*math.sin(yaw)];cl=g.clearance(q)
            if cl<1.15 or not s.safe(q,.88):continue
            if target is not None and (math.dist(q,target)<1.85 or math.dist(q,target)>=math.dist([x,y],target)-.25):continue
            nov=min([math.dist(q,v) for v in visited]+[4.])/4
            if nov<.15:continue
            feat=[d/2,min(nov,1),s.unknown_fraction(q),abs(wrap(yaw-a))/math.pi,min(cl/3,1),0]
            out.append(dict(kind='path',xy=q,yaw=wrap(yaw),features=feat))
    if target is None:
        for delta in [math.pi/4,-math.pi/4]:
            yaw=wrap(a+delta);nov=min([abs(wrap(yaw-v[2])) for v in spun if math.dist(v[:2],[x,y])<.5]+[math.pi])/math.pi
            if nov<.15:continue
            out.append(dict(kind='spin',xy=[x,y],yaw=yaw,delta=delta,features=[0,nov,s.unknown_fraction([x,y]),abs(delta)/math.pi,min(max(g.clearance([x,y]),0)/3,1),1]))
    return out


def match_stationary(buffers,now,after):
    # Source stamps only. Known previous live camera offset 100 ms. Accept nearest
    # within 120 ms only while the robot is measured stationary across that interval.
    for tr,r in reversed(buffers['rgb']):
        if tr<=after or not 0<=now-tr<=600_000_000:continue
        row={'rgb':(tr,r)}
        for k in ('depth','lidar','odom'):
            v=[(t,m) for t,m in buffers[k] if after<t<=now and now-t<=600_000_000]
            if not v:break
            row[k]=min(v,key=lambda e:abs(e[0]-tr))
        if len(row)!=4:continue
        ts=[t for t,m in row.values()]
        if max(ts)-min(ts)>120_000_000:continue
        od=[(t,m) for t,m in buffers['odom'] if min(ts)-100_000_000<=t<=max(ts)+100_000_000]
        if len(od)<3 or od[0][0]>min(ts) or od[-1][0]<max(ts):continue
        from record_utils import pose
        pp=[pose(m) for t,m in od]
        if any(abs(p[3])>.02 or abs(p[4])>.03 or math.dist(p[:2],pp[0][:2])>.02 or abs(wrap(p[2]-pp[0][2]))>.03 for p in pp):continue
        return row
    return None


def remember_terminal(visited,spun,before,after):
    """Only measured terminal states may change memory, not rejected targets."""
    if math.dist(after[:2],before[:2])>.05:visited.append(tuple(after[:2]))
    if abs(wrap(after[2]-before[2]))>.05:spun.append(tuple(after))
