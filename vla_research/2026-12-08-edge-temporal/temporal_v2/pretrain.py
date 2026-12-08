import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from spatial import Spatial,load_static

def batch(rows,mode,dev):
    x=torch.stack([r[1] for r in rows]).to(dev);y=torch.stack([r[2] for r in rows]).to(dev);c=torch.tensor([r[3] for r in rows],device=dev)
    if mode=='rgb':x[:,3:]=0
    return x,y,c
@torch.no_grad()
def evaluate(m,rows,mode,dev):
    m.eval();cm=np.zeros((4,4),int);ious=[];records=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,c=batch(rr,mode,dev);l,p=m(x);q=l.sigmoid()>=.5;pred=p.argmax(1)
        for r,a,b,u,v in zip(rr,c.cpu().numpy(),pred.cpu().numpy(),q.cpu().numpy(),y.cpu().numpy()>0):
            cm[a,b]+=1;inter=int((u&v).sum());union=int((u|v).sum());iou=inter/max(union,1)
            if a:ious.append(iou)
            records.append({'id':r[0],'target':int(a),'prediction':int(b),'iou':iou})
    tp=int(cm[1:,1:].sum());tn=int(cm[0,0]);fp=int(cm[0,1:].sum());fn=int(cm[1:,0].sum());return {'n':len(rows),'region_accuracy':float(np.trace(cm)/cm.sum()),'positive_mask_iou':float(np.mean(ious)),'visibility_accuracy':(tp+tn)/len(rows),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'f1':2*tp/max(1,2*tp+fp+fn),'confusion':cm.tolist(),'records':records}
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=20);p.add_argument('--device',default='cpu');a=p.parse_args();torch.set_num_threads(2);data,skip=load_static(a.data);a.out.mkdir(parents=True,exist_ok=False);dev=a.device;report={'counts':{k:len(v) for k,v in data.items()},'skipped':skip,'action_training':False,'independent_world':False,'mask_resolution':[120,160],'results':{}}
    for mode in ('rgb','rgbd'):
        random.seed(42);torch.manual_seed(42);m=Spatial().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001);best=-1;t0=time.monotonic();history=[]
        for e in range(a.epochs):
            m.train();rr=data['train'][:];random.shuffle(rr);losses=[]
            for i in range(0,len(rr),8):
                x,y,c=batch(rr[i:i+8],mode,dev);l,p=m(x);prob=l.sigmoid();inter=(prob*y).flatten(1).sum(1);den=(prob+y).flatten(1).sum(1);pos=c.ne(0);dice=(1-(2*inter[pos]+1)/(den[pos]+1)).mean() if pos.any() else l.sum()*0
                loss=F.binary_cross_entropy_with_logits(l,y,pos_weight=torch.tensor(15.,device=dev))+dice+.5*F.cross_entropy(p,c);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
            v=evaluate(m,data['val'],mode,dev);score=(v['region_accuracy']+v['positive_mask_iou'])/2;history.append({'epoch':e+1,'val_score':score,'loss':float(np.mean(losses))})
            if score>best:best=score;torch.save({'schema':'SPATIAL_RGBD_V2','mode':mode,'epoch':e+1,'model':m.state_dict()},a.out/(mode+'.pt'))
            if (e+1)%5==0:print(mode,e+1,round(score,4),flush=True)
        ck=torch.load(a.out/(mode+'.pt'),weights_only=True,map_location=dev);m.load_state_dict(ck['model']);report['results'][mode]={'params':sum(p.numel() for p in m.parameters()),'best_epoch':ck['epoch'],'seconds':time.monotonic()-t0,'history':history,'val':evaluate(m,data['val'],mode,dev),'test':evaluate(m,data['test'],mode,dev)}
    (a.out/'PRETRAIN_RAPOR.json').write_text(json.dumps(report,indent=2));print('PRETRAIN_COMPLETE',flush=True)
if __name__=='__main__':main()
