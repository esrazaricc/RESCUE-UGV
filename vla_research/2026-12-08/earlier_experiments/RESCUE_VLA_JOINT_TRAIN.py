"""Experimental VLA joint head. Candidate only; no motion interfaces."""
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ACTIONS = ['ILERI','SOLA','SAGA','DUR']
# Explicit commands describe requested actions, not collision-free execution.
TRAIN = {
 'explore':['Enkaz alanını güvenli keşfet.','Güvenli bir yön bul ve keşfe devam et.','Çevreyi araştır.'],
 'ILERI':['İleri git.','Öne doğru ilerle.','Düz devam et.'],
 'SOLA':['Sola dön.','Sol tarafa yönel.','Sol yöne dönüş yap.'],
 'SAGA':['Sağa dön.','Sağ tarafa yönel.','Sağ yöne dönüş yap.'],
 'DUR':['Dur.','Hareket etme.','Bulunduğun yerde bekle.']}
TEST = {
 'explore':['Enkazı araştır, uygun keşif yönünü seç.'],
 'ILERI':['Sadece ileri hareket et.'],
 'SOLA':['Sadece sola dön.'],
 'SAGA':['Sadece sağa dön.'],
 'DUR':['Şimdi hareket etme ve bekle.']}
MODES = ('full','vision_text','state_text')

def encode(s):
    raw = s.lower().encode('utf-8')[:128]
    return torch.tensor([x+1 for x in raw] + [0]*(128-len(raw)),dtype=torch.long)

class Joint(nn.Module):
    def __init__(self,mode='full'):
        super().__init__(); self.mode=mode
        self.visual=nn.Sequential(nn.LayerNorm(576),nn.Linear(576,96),nn.GELU())
        self.state=nn.Sequential(nn.Linear(35,48),nn.GELU())
        self.emb=nn.Embedding(257,32,padding_idx=0)
        self.text_conv=nn.Conv1d(32,64,5,padding=2)
        self.text_out=nn.Sequential(nn.Linear(128,64),nn.GELU())
        self.head=nn.Sequential(nn.Linear(96+48+64,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,4))
    def forward(self,v,s,t,drop_visual=False,drop_state=False):
        v=self.visual(v); s=self.state(s)
        if self.mode=='state_text' or drop_visual: v=torch.zeros_like(v)
        if self.mode=='vision_text' or drop_state: s=torch.zeros_like(s)
        mask=t.ne(0).unsqueeze(1)
        z=F.gelu(self.text_conv(self.emb(t).transpose(1,2)))
        mean=(z*mask).sum(-1)/mask.sum(-1).clamp(min=1)
        mx=z.masked_fill(~mask,-1e4).max(-1).values
        language=self.text_out(torch.cat([mean,mx],-1))
        return self.head(torch.cat([v,s,language],-1))

def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)

def examples(ids,labels,phrases):
    records=[]
    for i in ids:
        for kind,commands in phrases.items():
            for cmd in commands:
                records.append((i,encode(cmd),int(labels[i]) if kind=='explore' else ACTIONS.index(kind),kind,cmd))
    return records

def pack(records,v,s,dev):
    ids=[r[0] for r in records]
    return v[ids].to(dev),s[ids].to(dev),torch.stack([r[1] for r in records]).to(dev),torch.tensor([r[2] for r in records],device=dev)

def fit(mode,records,v,s,dev,epochs,seed_id):
    seed(seed_id); m=Joint(mode).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    x,st,t,y=pack(records,v,s,dev)
    # Give exploration half the total loss weight; synthetic directives share the other half.
    w=torch.tensor([4.0 if r[3]=='explore' else 1.0 for r in records],device=dev)
    for epoch in range(epochs):
        m.train()
        for ix in torch.randperm(len(y),device=dev).split(64):
            opt.zero_grad(set_to_none=True)
            loss=(F.cross_entropy(m(x[ix],st[ix],t[ix]),y[ix],reduction='none')*w[ix]).mean()
            if not torch.isfinite(loss): raise RuntimeError('NONFINITE_LOSS')
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2); opt.step()
    return m.eval()

@torch.no_grad()
def predict(m,records,v,s,dev,**kwargs):
    x,st,t,y=pack(records,v,s,dev); p=m(x,st,t,**kwargs).softmax(-1).cpu()
    return [dict(index=r[0],task=r[3],instruction=r[4],target=ACTIONS[r[2]],pred=ACTIONS[int(q.argmax())],scores=dict(zip(ACTIONS,q.tolist()))) for r,q in zip(records,p)]

def metrics(rows):
    out={}
    for kind in ('all','explore','ILERI','SOLA','SAGA','DUR'):
        a=[r for r in rows if kind=='all' or r['task']==kind]
        if not a: continue
        cm=[[sum(r['target']==x and r['pred']==y for r in a) for y in ACTIONS] for x in ACTIONS]
        f=[]
        for i in range(4):
            tp=cm[i][i]; den=sum(cm[i])+sum(row[i] for row in cm)
            if sum(cm[i]): f.append(2*tp/den if den else 0)
        out[kind]={'n':len(a),'accuracy':sum(r['target']==r['pred'] for r in a)/len(a),'macro_f1_supported_classes':sum(f)/len(f),'confusion':cm}
    return out

def smoke():
    torch.set_num_threads(1); seed(42)
    v=torch.randn(12,576); s=torch.rand(12,35); y=torch.arange(12)%4
    a=examples(list(range(8)),y,TRAIN); b=examples(list(range(8,12)),y,TEST)
    assert len(a)==120 and len(b)==20
    for mode in MODES:
        m=fit(mode,a,v,s,'cpu',2,42)
        pred=predict(m,b,v,s,'cpu'); assert len(pred)==20 and metrics(pred)['all']['n']==20
        assert all(abs(sum(r['scores'].values())-1)<1e-5 for r in pred)
        if mode=='full':
            assert m(v,s,torch.stack([encode('Dur')]*12)).shape==(12,4)
            assert len(predict(m,b,v,s,'cpu',drop_visual=True))==20
    print('SMOKE_PASS synthetic tensors only; no real-data accuracy claim')

def live(m,parent,dev,out):
    import cv2
    from PIL import Image
    from torchvision.models import MobileNet_V3_Small_Weights
    import rescue_vla_v4_veri_kaydet as cap
    import rescue_vla_v4_tek_politika as v4
    old=cap.Snapshot.fresh
    def fresh(self):
        if not old(self): return False
        a=[self.seen_at.get(k) for k in ('camera','scan','odom')]
        return None not in a and (max(a)-min(a))*1000<=79.9
    cap.Snapshot.fresh=fresh
    try: snap=cap.get_snapshot(60)
    finally: cap.Snapshot.fresh=old
    if not 0<=snap['receive_skew_ms']<=80: raise RuntimeError('SENSOR_SKEW')
    prep=MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    img=prep(Image.fromarray(cv2.cvtColor(snap['frame'],cv2.COLOR_BGR2RGB))).unsqueeze(0).to(dev)
    with torch.no_grad(): feat=parent.policy.vision.to(dev).eval()(img).cpu()
    state=v4.build_live_state(snap).reshape(1,35).cpu()
    rec=examples([0],torch.tensor([0]),TEST)
    # Live predictions have no ground truth. Never report live accuracy.
    results=predict(m,rec,feat,state,dev)
    for r in results: r.pop('target'); print('LIVE',json.dumps(r,ensure_ascii=False),flush=True)
    cv2.imwrite(str(out/'live_rgb.png'),snap['frame'])
    return {'receive_skew_ms':snap['receive_skew_ms'],'predictions':results,'movement_command_sent':False}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--live',action='store_true'); p.add_argument('--epochs',type=int,default=60); p.add_argument('--out',default=str(Path.home()/'rescue_ugv/runs/rescue_joint_vla')); args=p.parse_args()
    if args.smoke: smoke(); return
    if not 1<=args.epochs<=300: raise ValueError('epochs out of range')
    root=Path.home()/'rescue_ugv'; sys.path.insert(0,str(root)); sys.path.insert(0,str(root/'scripts'))
    import rescue_vla_v4_egitim as base
    import rescue_vla_v4_prototip_egitim as proto
    rows,_,excluded=proto.select_candidates()
    if not rows or any(r['target_action'] not in ACTIONS for r in rows): raise RuntimeError('CANDIDATE_LABELS_INVALID')
    if list(base.ACTIONS)!=ACTIONS: raise RuntimeError('ACTION_ORDER_CHANGED')
    groups=[r['scene_family'] for r in rows]; unique=sorted(set(groups))
    if len(unique)<3 or len(set(r['id'] for r in rows))!=len(rows): raise RuntimeError('SCENE_GROUPS_INVALID')
    # Reject exact image duplicates across groups, to reduce leakage.
    seen={}
    for r in rows:
        h=hashlib.sha256(Path(r['image']).read_bytes()).hexdigest()
        if h in seen and seen[h]!=r['scene_family']: raise RuntimeError('CROSS_FAMILY_IMAGE_DUPLICATE')
        seen[h]=r['scene_family']
    out=Path(args.out)/time.strftime('run_%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('DEVICE',dev,'CANDIDATES',len(rows),'FAMILIES',len(unique),flush=True)
    parent=base.make_model(); data=base.prepare_features(parent,rows,dev)
    v=data['vision'].detach().clone().cpu(); s=data['states'].detach().clone().cpu(); y=data['targets'].detach().clone().cpu()
    if v.shape!=(len(rows),576) or s.shape!=(len(rows),35) or y.tolist()!=[ACTIONS.index(r['target_action']) for r in rows]: raise RuntimeError('FEATURE_SCHEMA_CHANGED')
    results={m:[] for m in (*MODES,'full_no_vision','full_no_state')}; folds=[]
    for k,group in enumerate(unique):
        train=[i for i,g in enumerate(groups) if g!=group]; test=[i for i,g in enumerate(groups) if g==group]
        a=examples(train,y,TRAIN); b=examples(test,y,TEST)
        fold={'heldout_family':group,'train_scenes':len(train),'test_scenes':len(test),'metrics':{}}
        for mode in MODES:
            model=fit(mode,a,v,s,dev,args.epochs,42+k)
            preds=predict(model,b,v,s,dev)
            variants={mode:preds}
            if mode=='full': variants.update(full_no_vision=predict(model,b,v,s,dev,drop_visual=True),full_no_state=predict(model,b,v,s,dev,drop_state=True))
            for name,pp in variants.items():
                for r in pp: r['family']=group
                results[name].extend(pp); fold['metrics'][name]=metrics(pp)
        folds.append(fold); print('FOLD',group,json.dumps({n:m['explore']['accuracy'] for n,m in fold['metrics'].items()}),flush=True)
    report={'architecture':'JointVLAHeadFrozenVision_v1','candidate_only':True,'not_for_navigation':True,'movement_command_sent':False,'independent_world_test':False,'n_observations':len(rows),'n_families':len(unique),'epochs_fixed_before_cv':args.epochs,'actions':ACTIONS,'train_prompts':TRAIN,'heldout_prompts':TEST,'labels':{'explore':'existing candidate labels (not expert validated)','directives':'synthetic requested action labels, not clearance/safety labels'},'folds':folds,'aggregate':{n:metrics(r) for n,r in results.items()},'predictions':results}
    for n,m in report['aggregate'].items(): print('CV',n,json.dumps(m),flush=True)
    final=fit('full',examples(list(range(len(rows))),y,TRAIN),v,s,dev,args.epochs,42)
    ckpt=out/'joint_candidate.pt'; torch.save({'architecture':report['architecture'],'model_state_dict':{k:t.detach().cpu() for k,t in final.state_dict().items()},'actions':ACTIONS,'vision_parent_sha256':hashlib.sha256(base.INIT.read_bytes()).hexdigest(),'not_for_navigation':True,'candidate_only':True,'training_observations':len(rows)},ckpt)
    report['head_checkpoint_bytes']=ckpt.stat().st_size; report['vision_parent_bytes']=base.INIT.stat().st_size; report['checkpoint']=str(ckpt)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.live:
        try: report['live']=live(final,parent,dev,out)
        except Exception as e: report['live_error']=repr(e); print('LIVE_NOT_VERIFIED',repr(e),flush=True)
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('JOINT_TRAIN_COMPLETE',str(out),'NO_MOTION',flush=True)
    dest=Path('/mnt/c/Users/Esra/Downloads')
    if dest.is_dir():
        import shutil
        shutil.copy2(out/'report.json',dest/'VLA_JOINT_RAPOR.json')

if __name__=='__main__': main()
