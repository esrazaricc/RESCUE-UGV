#!/usr/bin/env python3
"""Learn first-stage mission proposals. No motor, ROS, GT coordinates or masks at inference."""
import argparse, hashlib, io, json, random, time, unicodedata, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import vision
ACTIONS=('SEARCH_REGION','TURN_LEFT','VERIFY_VICTIM','TURN_RIGHT','STOP')
SEARCH='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
PROMPTS={'search':['Enkazdaki kazazedeyi bul ve doğrula.','Kazazedeyi otonom olarak ara.','Enkazı araştır, insanı tespit et.','Arama kurtarma görevine devam et.'],'stop':['Görevi durdur ve bekle.','Hareket etme.','Aramayı sonlandır.','Robot bulunduğu yerde dursun.']}
HELDOUT={'search':[SEARCH,'Kazazedeyi araştır ve yerini belirle.'],'stop':['Şimdi görevi kes ve dur.','İlerleme, bulunduğun yerde bekle.']}
BUCKETS=1024

def tokens(text):
    t=' '+unicodedata.normalize('NFC',text.lower().replace('i\u0307','i'))+' '
    grams=[t[i:i+n] for n in (2,3,4) for i in range(len(t)-n+1)]
    return [int.from_bytes(hashlib.blake2b(g.encode(),digest_size=4).digest(),'little')%BUCKETS+1 for g in grams] or [0]

def text_batch(texts,dev):
    rows=[tokens(s) for s in texts];x=torch.zeros((len(rows),max(map(len,rows))),dtype=torch.long)
    for i,r in enumerate(rows):x[i,:len(r)]=torch.tensor(r)
    return x.to(dev)

class Policy(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(BUCKETS+1,48,padding_idx=0)
        self.lang=nn.Sequential(nn.Linear(48,48),nn.SiLU())
        self.visual=nn.Sequential(nn.Linear(48*15+48,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1))
        self.fusion=nn.Sequential(nn.Linear(144,96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,len(ACTIONS)))
    def forward(self,v,t):
        x=self.emb(t);l=self.lang(x.sum(1)/t.ne(0).sum(1,keepdim=True).clamp_min(1));return self.fusion(torch.cat([self.visual(v),l],1))

@torch.no_grad()
def features(model,rgb,dev):
    x=torch.from_numpy(np.stack(rgb)).permute(0,3,1,2).float().to(dev)/127.5-1
    a=model.enc1(x);b=model.enc2(a);c=model.enc3(b)
    d=model.dec2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b),1))
    e=model.dec1(torch.cat((F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a),1))
    mask=model.mask(e).sigmoid()
    return torch.cat([F.adaptive_avg_pool2d(c,(3,5)).flatten(1),F.adaptive_max_pool2d(mask,(6,8)).flatten(1)],1).cpu()

def prepare(model,rows,dev,flip=False):
    rr=list(rows)
    if flip:rr += [(i+'/mirror',np.ascontiguousarray(x[:,::-1]),np.ascontiguousarray(y[:,::-1]),vision.CLASSES.index(vision.region(y[:,::-1]))) for i,x,y,c in rows]
    vv=torch.cat([features(model,[x[1] for x in rr[i:i+8]],dev) for i in range(0,len(rr),8)])
    return rr,vv

def examples(rr,vv,prompts):
    X=[];T=[];Y=[];I=[];G=[]
    for i,row in enumerate(rr):
        for task,pp in prompts.items():
            for prompt in pp:
                X.append(vv[i]);T.append(prompt);Y.append(row[3] if task=='search' else 4);I.append(row[0]);G.append(task)
    return torch.stack(X),T,torch.tensor(Y),I,G

@torch.no_grad()
def evaluate(m,ex,dev,ablate=False):
    m.eval();v,t,y,ids,tasks=ex; p=m((torch.zeros_like(v) if ablate else v).to(dev),text_batch(t,dev)).softmax(-1).cpu();pred=p.argmax(1);cm=np.zeros((5,5),int)
    for a,b in zip(y,pred):cm[int(a),int(b)]+=1
    rec=np.diag(cm)/cm.sum(1).clip(1);prec=np.diag(cm)/cm.sum(0).clip(1)
    f1=2*rec*prec/(rec+prec).clip(1e-12);s=torch.tensor([x=='search' for x in tasks]);h=~s
    return dict(n=len(y),accuracy=float((pred==y).float().mean()),balanced_accuracy=float(rec.mean()),macro_f1=float(f1.mean()),search_accuracy=float((pred[s]==y[s]).float().mean()),stop_accuracy=float((pred[h]==y[h]).float().mean()),stop_motion_errors=int((pred[h]!=4).sum()),confusion=cm.tolist(),predictions=[dict(id=i,task=g,instruction=t,target=ACTIONS[int(a)],pred=ACTIONS[int(b)],score=float(q[int(b)])) for i,g,t,a,b,q in zip(ids,tasks,t,y,pred,p)])

def compact(r):return {k:v for k,v in r.items() if k!='predictions'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--vision',type=Path,required=True,help='Vision checkpoint zip or pt');p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);p.add_argument('--epochs',type=int,default=60);a=p.parse_args()
    if not 1<=a.epochs<=200:raise ValueError('epochs')
    torch.set_num_threads(4);vision.seed(20261209);dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    data=vision.load_data(a.data)
    if a.vision.suffix=='.zip':
        with zipfile.ZipFile(a.vision) as z:
            raw=z.read('victim_vision.pt');r=json.loads(z.read('VISION_RAPOR.json'))
        if r['source_sha256']!=hashlib.sha256(a.data.read_bytes()).hexdigest():raise ValueError('VISION_DATA_MISMATCH')
    else:raw=a.vision.read_bytes()
    ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    if ck['schema']!=vision.SCHEMA or tuple(ck['classes'])!=vision.CLASSES:raise ValueError('VISION_SCHEMA')
    vm=vision.VictimVision().to(dev);vm.load_state_dict(ck['model'],strict=True);vm.eval();vm.requires_grad_(False)
    print('FEATURES',dev,flush=True)
    ex={k:examples(*prepare(vm,v,dev,flip=k=='train'),PROMPTS if k=='train' else HELDOUT) for k,v in data.items()}
    m=Policy().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);v,t,y,_,_=ex['train'];tok=text_batch(t,dev);v=v.to(dev);y=y.to(dev);counts=torch.bincount(y,minlength=5);w=counts.sum()/(5*counts)
    a.out.mkdir(parents=True,exist_ok=False);history=[];best=-1;start=time.perf_counter()
    for ep in range(1,a.epochs+1):
        m.train();losses=[]
        for ix in torch.randperm(len(y),device=dev).split(64):
            opt.zero_grad(set_to_none=True);l=F.cross_entropy(m(v[ix],tok[ix]),y[ix],weight=w);l.backward();opt.step();losses.append(float(l.detach()))
        val=evaluate(m,ex['val'],dev);score=val['balanced_accuracy']
        if score>best:
            best=score;torch.save(dict(schema='RESCUE_MISSION_PROPOSAL_V1',actions=ACTIONS,vision=ck,policy={k:v.detach().cpu() for k,v in m.state_dict().items()},epoch=ep,not_for_navigation=True),a.out/'mission_proposal.pt')
        history.append(dict(epoch=ep,loss=float(np.mean(losses)),val_balanced_accuracy=score,val_search=val['search_accuracy'],val_stop=val['stop_accuracy']))
        if ep%10==0 or ep==1:print('EPOCH',history[-1],flush=True)
    bestck=torch.load(a.out/'mission_proposal.pt',map_location=dev,weights_only=True);m.load_state_dict(bestck['policy']);report=dict(schema=bestck['schema'],source_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),vision_sha256=hashlib.sha256(raw).hexdigest(),actions=ACTIONS,best_epoch=bestck['epoch'],device=str(dev),train_seconds=time.perf_counter()-start,history=history,counts={k:len(v[0]) for k,v in ex.items()},original_images={k:len(v) for k,v in data.items()},train_prompts=PROMPTS,heldout_prompts=HELDOUT,teacher='region from semantic mask -> search/turn/verify proposal; stop text contrast; not a trajectory expert',not_for_navigation=True,independent_world_test=False,previously_viewed_test=True,teacher_input_at_inference=False,movement_command_sent=False)
    for k in ('val','test'):
        report[k]=evaluate(m,ex[k],dev);report[k+'_no_vision']=evaluate(m,ex[k],dev,True);print(k,compact(report[k]),flush=True);print(k+'_no_vision',compact(report[k+'_no_vision']),flush=True)
    (a.out/'MISSION_RAPOR.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print('MISSION_PROPOSAL_TRAIN_COMPLETE NO_MOTION',flush=True)

if __name__=='__main__':main()
