#!/usr/bin/env python3
"""Supervised action-only pilot for the existing Temporal VLA V1.
Offline only. No ROS, deployment, target training or motion authorization.
Uses explicit successful expert decisions; no fabricated labels.
"""
import argparse, collections, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from vla_dataset_v1 import ACTIONS
from vla_sahra_pilot_adapter_v1 import SahraPilot
from vla_language_v1 import tokenize
from vla_spatial_memory_v1 import MAX_TARGETS, FEATURES
from vla_temporal_policy_v1 import RescueTemporalPolicyV1

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def run(a):
    if a.epochs<1 or not 0<a.lr<=.01: raise ValueError('Invalid training configuration')
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    dev=torch.device(a.device)
    ds=SahraPilot(a.dataset)
    samples=[ds[i] for i in range(len(ds))]
    counts=collections.Counter(s['action_label'] for s in samples)
    if len(counts)<2: raise ValueError('Need at least two observed action classes for this pilot')
    # Strict same-stamp thermal/depth for training; do not promote loose sync to exact alignment.
    masked=[]
    for s,r in zip(samples,ds.rows):
        for modality,channels,mask_index in [('thermal',slice(3,4),1),('depth',slice(4,6),2)]:
            if r['modalities'][modality]['stamp_ns'] != s['stamp_ns']:
                s['ground'][channels]=0.;s['vision_mask'][mask_index]=False
                masked.append({'sample_id':s['sample_id'],'modality':modality})
        if s['target_label']!=-100 or s['motion_authorized'] or s['vision_mask'][3:].any():
            raise ValueError('Unexpected target or aerial supervision')
    weights=torch.tensor([1./counts[i] if i in counts else 0. for i in range(len(ACTIONS))],device=dev)
    weights=weights/weights[weights>0].mean()
    model=RescueTemporalPolicyV1().to(dev)
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.)
    # Batch 1 to keep memory modest. Each row is an isolated decision; no fake recurrent links.
    def forward(m,s):
        ids,lm=tokenize([s['instruction']]); t=lambda k:torch.from_numpy(s[k])[None].to(dev)
        o,h=m.step(t('ground'),t('aerial'),ids.to(dev),lm.to(dev),
            torch.zeros(1,MAX_TARGETS,len(FEATURES),device=dev),torch.zeros(1,MAX_TARGETS,dtype=torch.bool,device=dev),
            t('state'),t('state_mask'),torch.tensor([-100],device=dev),m.initial(1,dev),
            torch.ones(1,dtype=torch.bool,device=dev),t('vision_mask'))
        if not bool(o['score_available'].all()) or not bool(o['action_mask'].all()) or not torch.isfinite(o['action_logits']).all(): raise RuntimeError('Invalid action scores')
        if bool(o['target_mask'][0,:MAX_TARGETS].any()): raise RuntimeError('Unexpected target slot')
        return o['action_logits']
    def evaluate(m):
        m.eval();rows=[]
        with torch.inference_mode():
            for s in samples:
                logits=forward(m,s); p=logits.softmax(-1)[0]; pred=int(p.argmax());y=s['action_label']
                rows.append({'sample_id':s['sample_id'],'episode_id':s['episode_id'],'expected':ACTIONS[y], 'predicted':ACTIONS[pred],'correct':pred==y,'confidence':float(p[pred])})
        return {'accuracy':sum(x['correct'] for x in rows)/len(rows),'rows':rows}
    initial=evaluate(model); history=[]; start=time.monotonic()
    for epoch in range(a.epochs):
        model.train();order=list(range(len(samples)));random.shuffle(order)
        # Accumulate weighted gradients so inverse-frequency weighting is not canceled by batch=1 CE normalization.
        opt.zero_grad(set_to_none=True); total=0.
        for i in order:
            s=samples[i];y=torch.tensor([s['action_label']],device=dev)
            loss=torch.nn.functional.cross_entropy(forward(model,s),y)*weights[y[0]]/len(samples)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward();total+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append({'epoch':epoch+1,'weighted_loss':total,'gradient_norm':float(norm)})
        print('PILOT_EPOCH',epoch+1,'loss',round(total,6),flush=True)
    final=evaluate(model)
    after={k:v.detach().cpu() for k,v in model.state_dict().items()}
    changed=[k for k,v in after.items() if not torch.equal(v,before[k])]
    if not changed or not any(k.startswith('base.head.action.') for k in changed): raise RuntimeError('Action weights did not update')
    if any(k.startswith(('base.head.target.','base.head.no_target.','target_fuse.')) for k in changed): raise RuntimeError('Unexpected target-only update')
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False)
    ckpt=out/'rescue_temporal_pilot_v1.pt'
    meta={'architecture':'RescueTemporalPolicyV1','actions':list(ACTIONS),'trained_on_pilot':True,'deployment_ready':False,'motion_authorized':False,'target_supervised':False,'temporal_sequence_supervised':False,'dataset_sha256':sha(a.dataset),'source_sha256':{p.name:sha(p) for p in [Path(__file__),*[Path(__file__).resolve().parent / n for n in ('vla_dataset_v1.py','vla_sahra_pilot_adapter_v1.py','vla_language_v1.py','vla_vision_v1.py','vla_cross_attention_v1.py','vla_spatial_memory_v1.py','vla_policy_v1.py','vla_temporal_policy_v1.py')]]}}
    torch.save({'state_dict':after,'metadata':meta},ckpt)
    restored=RescueTemporalPolicyV1().to(dev);restored.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    reload=evaluate(restored)
    if any(x['predicted']!=y['predicted'] or abs(x['confidence']-y['confidence'])>1e-5 for x,y in zip(final['rows'],reload['rows'])): raise RuntimeError('Checkpoint reload mismatch')
    report={**meta,'status':'VLA_PILOT_TRAIN_COMPLETE','samples':len(samples),'episodes':len({s['episode_id'] for s in samples}),'scenes':len({r['scene_id'] for r in ds.rows}), 'class_counts':{name:counts[i] for i,name in enumerate(ACTIONS)},'missing_action_classes':[name for i,name in enumerate(ACTIONS) if i not in counts],'train_only':True,'validation_samples':0,'test_samples':0,'majority_baseline_train_accuracy':max(counts.values())/len(samples),'initial_train':initial,'final_train':final,'history':history,'masked_async_modalities':masked,'weights_updated':True,'changed_tensor_count':len(changed),'checkpoint_reload_ok':True,'checkpoint_sha256':sha(ckpt),'parameters':sum(p.numel() for p in model.parameters()),'device':str(dev),'elapsed_s':time.monotonic()-start,'limitations':['Training-set fit only, not generalization or task success.','No independent validation/test scenes; absent action classes, aerial and target supervision.','Hidden state reset for each isolated snapshot; no sequence training.','No motor, ROS, safety clearance or board benchmark.']}
    (out/'PILOT_TRAIN_REPORT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('VLA_PILOT_TRAIN_COMPLETE',json.dumps({k:report[k] for k in ('samples','class_counts','majority_baseline_train_accuracy','weights_updated','checkpoint_reload_ok','parameters','device','elapsed_s','deployment_ready','motion_authorized')},ensure_ascii=False))
    print('TRAIN_ACCURACY_ONLY',final['accuracy'],'REPORT',out/'PILOT_TRAIN_REPORT.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--out-dir',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--epochs',type=int,default=20);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);run(p.parse_args())
