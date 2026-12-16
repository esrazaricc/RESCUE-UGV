#!/usr/bin/env python3
"""Offline diagnostic action fit. Explicit opt-in for retrospective scoped candidates; never deployment."""
import argparse, json, hashlib, collections, random, math, time
from pathlib import Path
import numpy as np
import torch
from vla_dataset_v1 import ACTIONS,encode
from vla_sahra_pilot_adapter_v1 import SahraPilot
from vla_temporal_policy_v1 import RescueTemporalPolicyV1
from vla_spatial_memory_v1 import FEATURES,MAX_TARGETS
from vla_language_v1 import tokenize
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(x,m):
    if not bool(x):raise ValueError(m)
def run(a):
    need(a.accept_retrospective_pilot,'Explicit retrospective experimental label opt-in required')
    need(1<=a.epochs<=100,'epochs 1..100');torch.set_num_threads(2);torch.manual_seed(42);rng=random.Random(42);dev=torch.device(a.device)
    need(a.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    ds=SahraPilot(a.sahra);samples=[];masked=[]
    for i,row in enumerate(ds.rows):
        s=ds[i];s['source']='sahra_original';s['features']=np.zeros((MAX_TARGETS,len(FEATURES)),np.float32);s['memory_mask']=np.zeros(MAX_TARGETS,bool)
        for k,sl,j in [('thermal',slice(3,4),1),('depth',slice(4,6),2)]:
            if row['modalities'][k]['stamp_ns']!=s['stamp_ns']:s['ground'][sl]=0;s['vision_mask'][j]=False;masked.append([s['sample_id'],k])
        # Prior-only odometry, never use a sample from after the visual timestamp.
        od=row['modalities'].get('odom')
        if od and od['stamp_ns']>s['stamp_ns']:s['state'][4:6]=0;s['state_mask'][4:6]=False
        samples.append(s)
    manifest=json.loads((ROOT/'candidate_manifest.json').read_text());need(manifest['approved_training_samples']==0 and not manifest['motion_authorized'],'unexpected approval')
    for r in manifest['rows']:
        need(r['approval']=='retrospective_review_required','invalid scope');p=ROOT/r['raw_file'];need(sha(p)==r['raw_sha256'],'raw hash mismatch');need(r['decision_stamp_ns'] is None or r['stamp_ns']<=r['decision_stamp_ns'],'future image')
        with np.load(p,allow_pickle=False) as f: ground=encode({k:f[k] for k in ('rgb','thermal','depth')})
        x=np.zeros((MAX_TARGETS,len(FEATURES)),np.float32);mm=np.zeros(MAX_TARGETS,bool)
        if r['target_features'] is not None:x[0]=r['target_features'];mm[0]=True
        samples.append(dict(sample_id=r['sample_id'],episode_id=r['episode_id'],source='retrospective_scoped',ground=ground,aerial=np.zeros((6,640,640),np.float32),vision_mask=np.array([1,1,1,0,0,0],bool),state=np.array(r['state'],np.float32),state_mask=np.array(r['state_mask'],bool),features=x,memory_mask=mm,instruction=r['instruction'],action_label=ACTIONS.index(r['action'])))
    need(len({s['sample_id'] for s in samples})==len(samples),'duplicate sample id');counts=collections.Counter(s['action_label'] for s in samples);need(len(counts)>=2,'insufficient classes')
    w=torch.tensor([1/counts[i] if i in counts else 0 for i in range(len(ACTIONS))],device=dev);w/=w[w>0].mean()
    m=RescueTemporalPolicyV1().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0)
    def forward(model,s,ablate=False):
        ids,lm=tokenize([s['instruction']]);t=lambda k:torch.from_numpy(s[k])[None].to(dev)
        f,mm=t('features'),t('memory_mask')
        if ablate:f=torch.zeros_like(f);mm=torch.zeros_like(mm)
        o,h=model.step(t('ground'),t('aerial'),ids.to(dev),lm.to(dev),f,mm,t('state'),t('state_mask'),torch.tensor([-100],device=dev),model.initial(1,dev),torch.ones(1,dtype=torch.bool,device=dev),t('vision_mask'))
        need(o['score_available'].all() and torch.isfinite(o['action_logits']).all(),'invalid scores');return o['action_logits']
    def evaluate(model):
        model.eval();rows=[]
        with torch.inference_mode():
            for s in samples:
                x=forward(model,s);y=int(x.argmax(-1));row={'id':s['sample_id'],'source':s['source'],'expected':ACTIONS[s['action_label']],'predicted':ACTIONS[y],'correct':y==s['action_label']}
                if s['memory_mask'].any():row['target_mask_ablation_logit_max_delta']=float((x-forward(model,s,True)).abs().max())
                rows.append(row)
        return {'accuracy':sum(r['correct'] for r in rows)/len(rows),'rows':rows}
    initial=evaluate(m);start=time.monotonic();history=[];before=m.base.head.action[0].weight.detach().clone()
    for e in range(a.epochs):
        m.train();order=list(range(len(samples)));rng.shuffle(order);opt.zero_grad(set_to_none=True);total=0
        for i in order:
            s=samples[i];y=torch.tensor([s['action_label']],device=dev);loss=torch.nn.functional.cross_entropy(forward(m,s),y)*w[y[0]]/len(samples);need(torch.isfinite(loss),'nonfinite loss');loss.backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();history.append(total);print('EXPANDED_EPOCH',e+1,'LOSS',round(total,6),flush=True)
    final=evaluate(m);need(not torch.equal(before,m.base.head.action[0].weight),'unchanged weights');out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False)
    meta={'architecture':'RescueTemporalPolicyV1','actions':list(ACTIONS),'status':'EXPANDED_DIAGNOSTIC_TRAIN_COMPLETE','deployment_ready':False,'motion_authorized':False,'target_supervised':False,'temporal_sequence_supervised':False,'retrospective_opt_in':True,'official_approved_new_samples':0,'sahra_sha256':sha(a.sahra),'candidate_manifest_sha256':sha(ROOT/'candidate_manifest.json'),'samples':len(samples),'class_counts':{n:counts[i] for i,n in enumerate(ACTIONS)},'target_conditioned_rows':sum(bool(s['memory_mask'].any()) for s in samples),'independent_validation_samples':0,'independent_test_samples':0,'majority_baseline':max(counts.values())/len(samples),'masked_async_modalities':masked,'device':a.device,'history':history,'initial_train':initial,'final_train':final,'elapsed_s':time.monotonic()-start,'limitations':['train-only diagnostic, no generalization evidence','three retrospective fixture labels share one episode and common reconstructed task text','APPROACH is bounded experimental standoff; REPORT provisional surface only','STOP not trained; all aerial masked; no target label or dense temporal sequence supervision','ablation delta shows sensitivity only, not benefit']}
    ck=out/'rescue_temporal_expanded_diagnostic.pt';torch.save({'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'metadata':meta},ck);other=RescueTemporalPolicyV1().to(dev);other.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict']);need(evaluate(other)==final,'reload mismatch');meta['checkpoint_reload_ok']=True;meta['checkpoint_sha256']=sha(ck);(out/'EXPANDED_TRAIN_REPORT.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(meta['status'],json.dumps({k:meta[k] for k in ['samples','class_counts','target_conditioned_rows','checkpoint_reload_ok','deployment_ready','motion_authorized']}));print('TRAIN_ACCURACY_ONLY',final['accuracy'],'REPORT',out/'EXPANDED_TRAIN_REPORT.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sahra',required=True);p.add_argument('--out-dir',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--epochs',type=int,default=30);p.add_argument('--accept-retrospective-pilot',action='store_true');run(p.parse_args())
