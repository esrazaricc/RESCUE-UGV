import io,json,hashlib,zipfile
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

def block(a,b,s=1):return nn.Sequential(nn.Conv2d(a,b,3,s,1),nn.GroupNorm(4,b),nn.SiLU())
class Spatial(nn.Module):
    def __init__(self):
        super().__init__();self.rgb=nn.Sequential(block(3,12,2),block(12,24,2));self.depth=nn.Sequential(block(2,8,2),block(8,16,2));self.fuse=nn.Sequential(block(40,32),block(32,32));self.mask=nn.Conv2d(32,1,1);self.region=nn.Linear(480,4)
    def fmap(self,x):return self.fuse(torch.cat((self.rgb(x[:,:3]),self.depth(x[:,3:])),1))
    def embedding(self,x):return F.adaptive_avg_pool2d(self.fmap(x),(3,5)).flatten(1)
    def forward(self,x):
        f=self.fmap(x);return F.interpolate(self.mask(f),size=(120,160),mode='bilinear',align_corners=False),self.region(F.adaptive_avg_pool2d(f,(3,5)).flatten(1))
def encode(im,d):
    if im.ndim!=3 or im.shape[2]!=3 or d.shape!=im.shape[:2]:raise ValueError('geometry')
    a=torch.from_numpy(im.copy()).permute(2,0,1).float()/127.5-1;a=F.interpolate(a[None],(120,160),mode='bilinear',align_corners=False)[0]
    v=np.isfinite(d)&(d>0)&(d<=30);z=np.where(v,np.clip(d,0,30)/30,0).astype(np.float32);q=torch.from_numpy(np.stack([z,v.astype(np.float32)]));return torch.cat((a,F.interpolate(q[None],(120,160),mode='nearest')[0]),0)
def load_static(path):
    out={k:[] for k in ('train','val','test')};seen=set();families={};ids=set();skipped=[]
    with zipfile.ZipFile(path) as z:
        report=json.loads(z.read('report.json'));assert report['passed'] and not report['action_labels_generated']
        for r in json.loads(z.read('manifest.json')):
            s=r['split'];i=r['id'];fam=r['scene_family'];raw=z.read(r['rgb']);im=np.array(Image.open(io.BytesIO(raw)).convert('RGB'));d=np.load(io.BytesIO(z.read(r['depth'])),allow_pickle=False);mask=np.asarray(Image.open(io.BytesIO(z.read(r['mask']))).convert('L'))>0;labels=np.load(io.BytesIO(z.read(i+'/labels_rgb.npy')),allow_pickle=False);h=hashlib.sha256(im.tobytes()).hexdigest()
            if i in ids or h in seen or families.setdefault(fam,s)!=s or r['action_label'] is not None or hashlib.sha256(raw).hexdigest()!=r['rgb_sha256'] or not np.array_equal(mask,labels[:,:,2]==10) or int(mask.sum())!=r['visible_pixels']:raise ValueError('integrity '+i)
            ids.add(i);seen.add(h)
            if r['region']=='uncertain':skipped.append(i);continue
            c=('none','left','center','right').index(r['region']);y=F.max_pool2d(torch.from_numpy(mask.copy()).float()[None,None],2)[0];out[s].append((i,encode(im,d),y,c))
    return out,skipped
