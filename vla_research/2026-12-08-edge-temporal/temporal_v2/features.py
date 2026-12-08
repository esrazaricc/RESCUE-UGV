from pathlib import Path
import hashlib,math
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from spatial import Spatial,encode
from temporal import DIM
ROOT=Path(__file__).parent

def file_sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb_file(p):return np.array(Image.open(p).convert('RGB'))
class Encoder:
    def __init__(self,device='cpu',detector=True):
        self.device=device;self.net=Spatial().to(device).eval();ck=torch.load(ROOT/'pretrained/rgbd.pt',map_location=device,weights_only=True)
        if ck['schema']!='SPATIAL_RGBD_V2' or ck['mode']!='rgbd':raise ValueError('wrong encoder')
        self.net.load_state_dict(ck['model']);self.net.requires_grad_(False)
    @torch.no_grad()
    def image(self,rgb,depth):return self.net.embedding(encode(rgb,depth)[None].to(self.device))[0].cpu().numpy()

def thermal_map(raw,unit):
    if raw is None:return np.zeros((2,60,80),np.float32)
    if raw.ndim!=2 or unit not in ('kelvin','centikelvin'):raise ValueError('thermal geometry/unit')
    k=raw.astype(np.float32)*(0.01 if unit=='centikelvin' else 1);v=np.isfinite(k)&(k>200)&(k<400);k=np.where(v,np.clip((k-273.15)/60,-1,1),0);q=torch.from_numpy(np.stack([k,v.astype(np.float32)]));return F.interpolate(q[None],(60,80),mode='nearest')[0].numpy()

def lidar_map(s):
    r=np.asarray(s['ranges'],float);lo=float(s['range_min']);hi=float(s['range_max']);inc=float(s['angle_increment']);start=float(s['angle_min'])
    if r.ndim!=1 or not len(r) or not np.isfinite([lo,hi,inc,start]).all() or hi<=lo or lo<0 or inc==0:raise ValueError('lidar metadata')
    # angular bins, nearest observed return; distinct invalid / no return channels
    idx=np.rint(np.degrees(start+np.arange(len(r))*inc)).astype(int)%360;out=np.zeros((3,360),np.float32)
    for i in np.unique(idx):
        q=r[idx==i];v=q[np.isfinite(q)&(q>=lo)&(q<=hi)]
        if len(v):out[0,i]=min(v.min(),30)/30;out[1,i]=1
        elif np.isposinf(q).any():out[2,i]=1
    return out

def observation(enc,rgb,depth,scan,odom,aerial=None,thermal=None,thermal_unit=None):
    dx,dy,yaw,v,w=map(float,odom);o=np.array([np.clip(dx/30,-1,1),np.clip(dy/30,-1,1),math.sin(yaw),math.cos(yaw),np.clip(v,-1,1),np.clip(w/2,-1,1)],np.float32)
    a=enc.image(aerial,np.full(aerial.shape[:2],np.nan,np.float32)) if aerial is not None else np.zeros(480,np.float32)
    out=np.concatenate((enc.image(rgb,depth),a,thermal_map(thermal,thermal_unit).ravel(),lidar_map(scan).ravel(),o,np.array([aerial is not None,thermal is not None],np.float32)))
    if out.shape!=(DIM,) or not np.isfinite(out).all():raise ValueError('feature geometry')
    return out
