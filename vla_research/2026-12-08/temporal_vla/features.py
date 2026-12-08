"""Frozen RGB encoder + measured sensor summaries + learned YOLO detector. No GT."""
from pathlib import Path
import hashlib, math
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from vision import VictimVision
from temporal import DIM
ROOT=Path(__file__).parent

def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rgb_file(path):
    return np.asarray(Image.open(path).convert('RGB')).copy()

class Encoder:
    def __init__(self,device='cpu',detector=True):
        self.device=torch.device(device)
        ck=torch.load(ROOT/'victim_vision.pt',map_location='cpu',weights_only=True)
        if ck['schema']!='RESCUE_VICTIM_VISION_V1':raise ValueError('vision schema')
        self.net=VictimVision().to(self.device).eval();self.net.load_state_dict(ck['model']);self.net.requires_grad_(False)
        self.yolo=None
        if detector:
            from ultralytics import YOLO
            self.yolo=YOLO(str(ROOT/'arzu_best.pt'))
            if self.yolo.names!={0:'victim'}:raise ValueError('unexpected detector classes')
    @torch.inference_mode()
    def image(self,rgb):
        x=torch.as_tensor(rgb.copy(),device=self.device).permute(2,0,1)[None].float()/127.5-1
        x=F.interpolate(x,size=(240,320),mode='bilinear',align_corners=False)
        c=self.net.enc3(self.net.enc2(self.net.enc1(x)))
        return F.adaptive_avg_pool2d(c,(3,5)).flatten().cpu().numpy()
    def boxes(self,rgb):
        if self.yolo is None:raise RuntimeError('YOLO not loaded')
        result=self.yolo.predict(source=np.ascontiguousarray(rgb[:,:,::-1]),conf=.05,classes=[0],imgsz=640,max_det=30,device=0 if self.device.type=='cuda' else 'cpu',verbose=False)[0]
        return [{'xyxy':b,'conf':float(c)} for b,c in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist())]

def depth_features(d):
    if d is None:return np.zeros(24,np.float32)
    if d.ndim!=2 or not d.size:raise ValueError('depth shape')
    vals=[]
    for row in np.array_split(d,2,axis=0):
        for a in np.array_split(row,6,axis=1):
            v=a[np.isfinite(a)&(a>0)];vals.extend([min(float(np.median(v)),30)/30 if len(v) else 0,len(v)/a.size])
    return np.array(vals,np.float32)

def scan_features(s):
    if s is None:return np.zeros(24,np.float32)
    r=np.asarray(s['ranges'],float);lo=float(s['range_min']);hi=float(s['range_max']);inc=float(s['angle_increment']);a=(np.degrees(float(s['angle_min'])+np.arange(r.size)*inc)+180)%360-180
    if r.ndim!=1 or not r.size or not np.isfinite([lo,hi,inc]).all() or hi<=lo or inc==0:raise ValueError('scan metadata')
    out=[]
    for angle in range(0,360,45):
        q=r[np.abs((a-angle+180)%360-180)<=22.5];v=q[np.isfinite(q)&(q>=lo)&(q<=hi)]
        out.extend([min(float(v.min()),30)/30 if len(v) else 0,len(v)/max(len(q),1),float(np.isposinf(q).sum())/max(len(q),1)])
    return np.array(out,np.float32)

def box_features(boxes,rgb,depth):
    h,w=rgb.shape[:2];boxes=[b for b in boxes if b['conf']>=.65]
    if not boxes:return np.zeros(8,np.float32)
    b=max(boxes,key=lambda b:b['conf']);x1,y1,x2,y2=map(float,b['xyxy']);x1,x2=np.clip([x1,x2],0,w);y1,y2=np.clip([y1,y2],0,h)
    if x2<=x1 or y2<=y1:raise ValueError('box geometry')
    med=valid=0.
    if depth is not None and depth.shape==(h,w):
        a=depth[int(y1):math.ceil(y2),int(x1):math.ceil(x2)];v=a[np.isfinite(a)&(a>0)]
        if len(v):med=min(float(np.median(v)),30)/30;valid=len(v)/a.size
    return np.array([b['conf'],(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h,med,valid,min(len(boxes),5)/5],np.float32)

def thermal_features(t):
    if t is None:return np.zeros(4,np.float32)
    v=t[np.isfinite(t)]
    if not len(v):return np.zeros(4,np.float32)
    # Relative distribution only: absolute thermal units are not yet validated.
    q=np.percentile(v,[10,50,90]);span=max(float(q[2]-q[0]),1.)
    return np.array([np.clip((q[1]-q[0])/span,0,1),np.clip((v.max()-q[2])/span,0,10)/10,len(v)/t.size,float(q[2]>q[0])],np.float32)

def encode(enc,rgb,depth=None,scan=None,odom=None,aerial=None,thermal=None,boxes=None):
    if depth is not None and depth.shape!=rgb.shape[:2]:raise ValueError('RGB/depth geometry mismatch')
    if odom is None:o=np.zeros(6,np.float32)
    else:
        # Relative episode displacement (meters), yaw change, measured velocities. No world/teacher pose.
        dx,dy,yaw,v,w=map(float,odom);o=np.array([np.clip(dx/30,-1,1),np.clip(dy/30,-1,1),math.sin(yaw),math.cos(yaw),np.clip(v,-1,1),np.clip(w,-2,2)/2],np.float32)
    obs=np.concatenate([enc.image(rgb),enc.image(aerial) if aerial is not None else np.zeros(720,np.float32),depth_features(depth),scan_features(scan),o,box_features(enc.boxes(rgb) if boxes is None else boxes,rgb,depth),thermal_features(thermal),np.array([aerial is not None,depth is not None,scan is not None,odom is not None,thermal is not None],np.float32)])
    if obs.shape!=(DIM,) or not np.isfinite(obs).all():raise ValueError('invalid features')
    return obs
