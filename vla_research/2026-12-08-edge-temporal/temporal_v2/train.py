"""Behavior cloning of reviewed episodes, offline only. No fake labels or motor control."""
import argparse,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from temporal import TemporalVLA,ACTIONS,START,text_tokens
from trajectory import inspect,load
from features import Encoder,ROOT,file_sha

def inputs(ep,dev):
    _,text,x,y=ep;y=torch.as_tensor(y,device=dev);prev=torch.cat([y.new_tensor([START]),y[:-1]])
    return torch.as_tensor(x,device=dev)[None],text_tokens(text)[None].to(dev),prev[None],y

def mask(logits,active):
    return logits.masked_fill(~active,-1e9)

@torch.inference_mode()
def evaluate(model,episodes,dev,active,mode='full'):
    model.eval();cm=np.zeros((len(ACTIONS),len(ACTIONS)),int);rows=[]
    for ep in episodes:
        x,t,p,y=inputs(ep,dev);logits,_=model(x,t,p,mode=mode);pred=mask(logits[0],active).argmax(-1);a=y.cpu().numpy();b=pred.cpu().numpy();np.add.at(cm,(a,b),1);rows.append({'id':ep[0],'n':len(a),'accuracy':float(np.mean(a==b))})
    n=int(cm.sum());support=cm.sum(1);rec=np.diag(cm)/support.clip(1);prec=np.diag(cm)/cm.sum(0).clip(1);f=2*rec*prec/(rec+prec).clip(1e-12)
    return {'n':n,'accuracy':float(np.trace(cm)/n) if n else None,'macro_f1_supported':float(f[support>0].mean()) if n else None,'confusion':cm.tolist(),'episodes':rows,'per_action_support':dict(zip(ACTIONS,support.tolist())),'untrained_target_count':int(support[~active.cpu().numpy()].sum())}

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--epochs',type=int,default=30);p.add_argument('--audit-only',action='store_true');a=p.parse_args();torch.set_num_threads(4)
    episodes=inspect(a.dataset);
    if not a.audit_only and any(e['split']=='train' and (e['outcome']!='success' or any(s['action_result'] in ('failure','cancelled') for s in e['steps'])) for _,e in episodes):raise ValueError('Training split contains failed/cancelled actions or unsuccessful episode; keep these for review, not imitation. Do not relabel them.')
    counts={s:sum(e['split']==s for _,e in episodes) for s in ('train','val','test')};print('EPISODES',counts)
    if a.audit_only:return
    if not counts['train'] or not counts['val']:raise ValueError('need train and separate validation layout')
    if a.epochs<1:raise ValueError('epochs')
    random.seed(42);np.random.seed(42);torch.manual_seed(42);dev=torch.device(a.device)
    enc=Encoder(dev,True);data=load(a.dataset,enc);del enc
    y=np.concatenate([e[3] for e in data['train']]);cnt=np.bincount(y,minlength=len(ACTIONS));active=torch.as_tensor(cnt>0,device=dev)
    if active.sum()<2:raise ValueError('need at least two expert actions')
    model=TemporalVLA().to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.001);weights=torch.as_tensor(np.where(cnt>0,np.sqrt(max(cnt)/np.maximum(cnt,1)),0),dtype=torch.float32,device=dev);a.out.mkdir(parents=True,exist_ok=False);best=-1;history=[]
    for epoch in range(1,a.epochs+1):
        model.train();losses=[];rr=data['train'][:];random.shuffle(rr)
        for ep in rr:
            x,t,p,y=inputs(ep,dev);opt.zero_grad();logits,_=model(x,t,p);loss=F.cross_entropy(mask(logits[0],active),y,weight=weights);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val=evaluate(model,data['val'],dev,active);score=val['macro_f1_supported'];history.append({'epoch':epoch,'loss':float(np.mean(losses)),'val_macro_f1':score});print('EPOCH',epoch,history[-1],flush=True)
        if score>best:
            best=score;torch.save({'schema':'RESCUE_TEMPORAL_VLA_V2','model':model.state_dict(),'actions':ACTIONS,'trained_actions':[a for a,c in zip(ACTIONS,cnt) if c],'encoder_sha256':file_sha(ROOT/'pretrained/rgbd.pt'),'epoch':epoch,'not_for_navigation':True},a.out/'temporal_vla.pt')
    ck=torch.load(a.out/'temporal_vla.pt',map_location=dev,weights_only=True);model.load_state_dict(ck['model']);report={'schema':ck['schema'],'counts':counts,'train_action_counts':dict(zip(ACTIONS,cnt.tolist())),'best_epoch':ck['epoch'],'history':history,'evaluation':{s:{m:evaluate(model,data[s],dev,active,m) for m in ('full','no_vision','no_history','no_thermal','no_lidar','no_language')} for s in ('val','test') if data[s]},'ablation_type':'inference-time masking; not separately retrained ablations','teacher_forced_previous_executed_action':True,'closed_loop_test':False,'language_generalization_verified':False,'not_for_navigation':True,'movement_command_sent':False}
    (a.out/'TEMPORAL_RAPOR.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print('TEMPORAL_OFFLINE_TRAIN_COMPLETE NO_MOTION')
if __name__=='__main__':main()
