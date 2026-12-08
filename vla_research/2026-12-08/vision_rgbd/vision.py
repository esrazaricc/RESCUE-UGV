#!/usr/bin/env python3
"""RESCUE visual pretraining: RGB only -> victim segmentation + image region.
No ROS, no motion, no teacher inputs at inference. Fixed scene split.
"""
import argparse, collections, hashlib, io, json, random, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ('none','left','center','right')
SCHEMA = 'RESCUE_VICTIM_VISION_V1'

def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)

def region(mask):
    yy,xx=np.where(mask)
    if not len(xx): return 'none'
    if len(xx)<20: raise ValueError('uncertain small mask')
    cx=float(xx.mean()); w=mask.shape[1]
    return 'left' if cx<w/3 else 'right' if cx>=2*w/3 else 'center'

def load_data(path):
    data={k:[] for k in ('train','val','test')}; groups={}; seen=set(); ids=set()
    with zipfile.ZipFile(path) as z:
        report=json.loads(z.read('report.json'))
        if not report['passed'] or report['action_labels_generated']: raise ValueError('UNEXPECTED_DATA_REPORT')
        rows=json.loads(z.read('manifest.json'))
        for r in rows:
            k=r['split']; fam=r['scene_family']; ident=r['id']
            if k not in data or ident in ids or (fam in groups and groups[fam]!=k): raise ValueError('SPLIT_OR_ID_LEAK')
            groups[fam]=k; ids.add(ident)
            b=z.read(r['rgb']); rgb=np.array(Image.open(io.BytesIO(b)).convert('RGB'))
            mask=np.array(Image.open(io.BytesIO(z.read(r['mask']))).convert('L'))>0
            raw=np.load(io.BytesIO(z.read(ident+'/labels_rgb.npy')),allow_pickle=False)
            h=hashlib.sha256(rgb.tobytes()).hexdigest()
            if (rgb.shape!=(240,320,3) or mask.shape!=(240,320) or raw.shape!=rgb.shape or h in seen or hashlib.sha256(b).hexdigest()!=r['rgb_sha256'] or not np.array_equal(mask,raw[:,:,2]==10) or int(mask.sum())!=r['visible_pixels'] or region(mask)!=r['region'] or r['action_label'] is not None): raise ValueError('PAIR_INTEGRITY '+ident)
            seen.add(h)
            data[k].append((ident,rgb,mask,CLASSES.index(r['region'])))
    if any(not v or set(x[3] for x in v)!=set(range(4)) for v in data.values()): raise ValueError('CLASS_COVERAGE')
    return data

class Block(nn.Sequential):
    def __init__(self,a,b,stride=1):
        super().__init__(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class VictimVision(nn.Module):
    def __init__(self):
        super().__init__(); self.enc1=Block(3,12,2);self.enc2=Block(12,24,2);self.enc3=Block(24,48,2)
        self.dec2=Block(48+24,24);self.dec1=Block(24+12,16);self.mask=nn.Conv2d(16,1,1)
        self.region=nn.Sequential(nn.AdaptiveAvgPool2d((3,5)),nn.Flatten(),nn.Linear(48*15,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,4))
    def forward(self,x):
        a=self.enc1(x);b=self.enc2(a);c=self.enc3(b)
        d=self.dec2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b),1))
        e=self.dec1(torch.cat((F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a),1))
        mask=F.interpolate(self.mask(e),size=x.shape[-2:],mode='bilinear',align_corners=False)
        return mask,self.region(c)

def batch(rows,device,augment=False,gray=False):
    xs=[];ys=[];cs=[]
    for _,rgb,mask,c in rows:
        a=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255
        b=torch.from_numpy(mask.copy()).float().unsqueeze(0)
        if augment:
            if random.random()<.5:
                a=a.flip(-1);b=b.flip(-1); c=CLASSES.index(region(b[0].numpy()>0))
            a=(a*random.uniform(.8,1.2)+random.uniform(-.08,.08)).clamp(0,1)
        if gray or (augment and random.random()<.3): a=(a[0]*.299+a[1]*.587+a[2]*.114).unsqueeze(0).repeat(3,1,1)
        xs.append((a-.5)/.5);ys.append(b);cs.append(c)
    return torch.stack(xs).to(device),torch.stack(ys).to(device),torch.tensor(cs,device=device)

def loss_fn(logits,cls,y,c,w):
    # Bounded positive-pixel weighting + positive-mask Dice; both negative and positive frames use BCE.
    bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor(20.,device=y.device))
    p=logits.sigmoid(); inter=(p*y).flatten(1).sum(1); den=(p+y).flatten(1).sum(1)
    pos=c.ne(0); dice=(1-(2*inter[pos]+1)/(den[pos]+1)).mean() if pos.any() else logits.sum()*0
    return bce+dice+.5*F.cross_entropy(cls,c,weight=w)

@torch.inference_mode()
def evaluate(model,rows,dev,gray=False,overlays=None):
    model.eval();cm=np.zeros((4,4),int);ious=[];records=[]; tp=fp=fn=0
    for start in range(0,len(rows),8):
        rr=rows[start:start+8];x,y,c=batch(rr,dev,gray=gray); logits,cls=model(x); masks=(logits.sigmoid()>=.5).cpu().numpy()[:,0];scores=cls.softmax(-1).cpu().numpy();pred=scores.argmax(1)
        for (ident,rgb,mask,target),p,s,q in zip(rr,pred,scores,masks):
            cm[target,p]+=1; i=int((mask&q).sum()); union=int((mask|q).sum());tp+=i;fp+=int((~mask&q).sum());fn+=int((mask&~q).sum())
            iou=i/union if union else 1.
            if target:ious.append(iou)
            records.append(dict(id=ident,target=CLASSES[target],pred=CLASSES[p],scores=dict(zip(CLASSES,map(float,s))),mask_iou=iou,mask_pixels=int(q.sum())))
            if overlays is not None:
                d=overlays/(ident.replace('/','_')+'.png'); img=rgb.copy(); img[q]=(.5*img[q]+.5*np.array([0,255,0])).astype(np.uint8); actual=rgb.copy();actual[mask]=(.5*actual[mask]+.5*np.array([255,0,0])).astype(np.uint8)
                canvas=Image.new('RGB',(640,265),'white');canvas.paste(Image.fromarray(actual),(0,0));canvas.paste(Image.fromarray(img),(320,0));draw=ImageDraw.Draw(canvas);draw.text((4,244),'GT '+CLASSES[target]+' | red',fill='black');draw.text((324,244),'Pred '+CLASSES[p]+' | green',fill='black');canvas.save(d)
    recall=np.diag(cm)/cm.sum(1).clip(1); precision=np.diag(cm)/cm.sum(0).clip(1); f1=2*precision*recall/(precision+recall).clip(1e-12)
    vp=int(cm[1:,1:].sum());vn=int(cm[0,0]);vf=int(cm[0,1:].sum());vm=int(cm[1:,0].sum())
    return dict(n=len(rows),accuracy=float(np.trace(cm)/cm.sum()),balanced_accuracy=float(recall.mean()),macro_f1=float(f1.mean()),confusion=cm.tolist(),class_recall=dict(zip(CLASSES,map(float,recall))),visibility=dict(tp=vp,tn=vn,fp=vf,fn=vm,precision=vp/max(1,vp+vf),recall=vp/max(1,vp+vm),specificity=vn/max(1,vn+vf)),positive_mask_mean_iou=float(np.mean(ious)) if ious else None,pixel_precision=tp/max(1,tp+fp),pixel_recall=tp/max(1,tp+fn),predictions=records)

def atomic_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=40);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--smoke',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if not 1<=a.epochs<=200:raise ValueError('epochs')
    torch.set_num_threads(a.threads);seed(20261208);dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    data=load_data(a.data); print('DATASET_PASS', {k:dict(collections.Counter(CLASSES[r[3]] for r in v)) for k,v in data.items()},flush=True)
    m=VictimVision().to(dev);params=sum(x.numel() for x in m.parameters()); print('DEVICE',dev,'PARAMETERS',params,flush=True)
    counts=torch.tensor([sum(r[3]==i for r in data['train']) for i in range(4)],device=dev,dtype=torch.float32);w=counts.sum()/(4*counts)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    if a.smoke:
        m.train(); x,y,c=batch(data['train'][:4],dev,True);lm,lc=m(x);loss=loss_fn(lm,lc,y,c,w);loss.backward();opt.step(); assert lm.shape==y.shape and lc.shape==(4,4) and torch.isfinite(loss); print('SMOKE_PASS real train batch only; test untouched');return
    a.out.mkdir(parents=True,exist_ok=False);history=[];best=-1;best_epoch=None;t0=time.perf_counter();
    for epoch in range(1,a.epochs+1):
        m.train();order=list(data['train']);random.shuffle(order);losses=[]
        for start in range(0,len(order),8):
            x,y,c=batch(order[start:start+8],dev,True);opt.zero_grad(set_to_none=True);lm,lc=m(x);loss=loss_fn(lm,lc,y,c,w)
            if not torch.isfinite(loss):raise RuntimeError('NONFINITE_LOSS')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()))
        v=evaluate(m,data['val'],dev);score=(v['balanced_accuracy']+v['positive_mask_mean_iou'])/2
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),val_balanced_accuracy=v['balanced_accuracy'],val_mask_iou=v['positive_mask_mean_iou'],selection_score=score))
        if score>best:
            best=score;best_epoch=epoch;torch.save(dict(schema=SCHEMA,classes=CLASSES,model={k:t.detach().cpu() for k,t in m.state_dict().items()},input_size=[240,320],normalization='rgb / 127.5 - 1',epoch=epoch,not_for_navigation=True),a.out/'victim_vision.pt')
        print('EPOCH',epoch,'LOSS',round(history[-1]['train_loss'],4),'VAL_BAL_ACC',round(v['balanced_accuracy'],4),'VAL_IOU',round(v['positive_mask_mean_iou'],4),flush=True)
    ck=torch.load(a.out/'victim_vision.pt',map_location=dev,weights_only=True);m.load_state_dict(ck['model']);ov=a.out/'test_overlays';ov.mkdir()
    val=evaluate(m,data['val'],dev);test=evaluate(m,data['test'],dev,overlays=ov);gray=evaluate(m,data['test'],dev,gray=True)
    report=dict(schema=SCHEMA,source_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),parameters=params,device=str(dev),best_epoch=best_epoch,epochs=a.epochs,train_seconds=time.perf_counter()-t0,selection='mean(val balanced region accuracy, val positive mask IoU)',history=history,split_counts={k:len(v) for k,v in data.items()},val=val,test=test,test_grayscale=gray,independent_world_test=False,not_for_navigation=True,action_labels_used=False,teacher_input_at_inference=False)
    atomic_json(a.out/'VISION_RAPOR.json',report)
    print('VISION_TRAIN_COMPLETE',json.dumps({k:v for k,v in test.items() if k!='predictions'}), 'NO_MOTION',flush=True)

if __name__=='__main__':main()
