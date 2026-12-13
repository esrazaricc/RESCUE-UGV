#!/usr/bin/env python3
"""Experimental VLA mask adapter; no training, ROS or actuation.
Preserves legacy weights and adds a trainable missing-field embedding initialized
at zero. Only a shadow test: no action/target correctness or deployment claim.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

class MaskedVLA(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core=core
        self.missing=nn.Linear(27,27,bias=False)
        nn.init.zeros_(self.missing.weight)
    def project(self,features,mm,feature_valid):
        known=feature_valid & mm.unsqueeze(-1)
        missing=(~feature_valid & mm.unsqueeze(-1)).to(features.dtype)
        clean=torch.where(known,features,torch.zeros_like(features))
        return clean+self.missing(missing)
    def forward(self,ground,aerial,ids,lm,features,mm,state,state_mask,previous_executed,hidden,reset,vision_mask,feature_valid):
        x=self.project(features,mm,feature_valid)
        o,h=self.core.step(ground,aerial,ids,lm,x,mm,state,state_mask,previous_executed,hidden,reset,vision_mask)
        return (*[o[k] for k in OUT[:-1]],h)

NAMES='ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask'.split()
OUT='action_logits target_logits action_mask target_mask score_available hidden_out'.split()
def need(p,msg):
    if not bool(p):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def equal(a,b):return all(torch.allclose(x,y,atol=2e-4,rtol=1e-4) if x.is_floating_point() else torch.equal(x,y) for x,y in zip(a,b))
def selftest():
    m=MaskedVLA(nn.Identity()); x=torch.arange(27,dtype=torch.float32).reshape(1,1,27).repeat(1,16,1); mm=torch.zeros(1,16,dtype=torch.bool);mm[:,0]=True;v=mm[:,:,None].expand_as(x).clone();v[0,0,3]=False
    y=m.project(x,mm,v);x2=x.clone();x2[~v]=float('nan');need(torch.equal(y,m.project(x2,mm,v)),'unknown value leak');need(y[0,0,3]==0 and not y[:,1:].any(),'padding')
    y.sum().backward();need(m.missing.weight.grad[:,3].abs().sum()>0,'mask branch gradient');need(m.missing.weight.grad[:,4].abs().sum()==0,'known mask gradient')
    with torch.no_grad():m.missing.weight[4,3]=1
    need(m.project(x,mm,v)[0,0,4]==y[0,0,4]+1,'missing embedding sensitivity')
    print('MASK_PROJECTION_SELFTEST_PASS',flush=True)

def main(a):
    torch.set_num_threads(2);selftest()
    if a.self_test:return
    for k in ['root','checkpoint','replay','capture','packet','out']:
        need(getattr(a,k),f'--{k} required')
    sys.path.insert(0,str(Path(a.root).resolve()))
    from vla_temporal_policy_v1 import RescueTemporalPolicyV1
    from vla_spatial_memory_v1 import FEATURES
    from vla_dataset_v1 import Capture,encode,ACTIONS
    core=RescueTemporalPolicyV1().eval(); ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    core.load_state_dict(ck['state_dict'],strict=True)
    m=MaskedVLA(core).eval()
    before={k:v.detach().clone() for k,v in core.state_dict().items()}
    with np.load(a.replay,allow_pickle=False) as z:
        keys=sorted(k.removesuffix('__in__ground') for k in z.files if k.endswith('__in__ground'))
        need(len(keys)==60,'expected STOP V2 60 replay rows')
        # 3 fixed regression rows, one of them the exact instruction used in Gemstone.
        check_keys=['case_00_0','case_06_0','case_09_1'];need(all(k in keys for k in check_keys),'missing replay keys')
        replay=[]
        with torch.inference_mode():
            for key in check_keys:
                args=[torch.from_numpy(z[f'{key}__in__{k}']) for k in NAMES]
                o,h=core.step(*args);ref=tuple([o[k] for k in OUT[:-1]]+[h])
                expected=tuple(torch.from_numpy(z[f'{key}__out__{k}']) for k in OUT)
                need(equal(ref,expected),'checkpoint/export parity failed: '+key)
                v=args[5].unsqueeze(-1).expand_as(args[4]);out=m(*args,v)
                need(equal(ref,out),'all-known compatibility failed: '+key)
                replay.append(key);print('LEGACY_PARITY_PASS',key,flush=True)
            base=[torch.from_numpy(z[f'case_06_0__in__{k}']) for k in NAMES]
    cap=Capture(a.capture);p=json.loads(Path(a.packet).read_text())['packet'];need(tuple(p['feature_names'])==tuple(FEATURES),'feature order mismatch');need(p['motion_authorized'] is False and p['registration_validated'] is False,'unexpected authorization')
    row=cap.rows[p['row_index']];need(row['ground_file']==p['ground_file'] and row['aerial_file']==p['aerial_file'] and row['aerial_stamp_ns']==p['stamp_ns'] and row['ground_stamp_ns']==p['ground_stamp_ns'],'capture join mismatch')
    raw={s:cap.raw(s,row[s+'_file']) for s in ('ground','aerial')};h=hashlib.sha256()
    for s in ('ground','aerial'):
        for k in ('rgb','thermal','depth'):h.update(raw[s][k].tobytes())
    need(h.hexdigest()==p['sensor_sha256'],'sensor digest mismatch')
    args=list(base);args[0]=torch.from_numpy(encode(raw['ground']))[None];args[1]=torch.from_numpy(encode(raw['aerial']))[None];args[4]=torch.tensor(p['features'],dtype=torch.float32)[None];args[5]=torch.tensor(p['mm'],dtype=torch.bool)[None];valid=torch.tensor(p['feature_valid'],dtype=torch.bool)[None]
    need(args[4].shape==(1,16,27) and valid.shape==args[4].shape and args[5].shape==(1,16),'shape');need(not (valid & ~args[5][:,:,None]).any(),'padding validity');need(torch.isfinite(args[4][valid]).all(),'nonfinite known field')
    args[6]=torch.zeros(1,7);args[7]=torch.zeros(1,7,dtype=torch.bool);args[8]=torch.tensor([-100]);args[9]=torch.zeros(1,64);args[10]=torch.ones(1,dtype=torch.bool);args[11]=torch.ones(1,6,dtype=torch.bool)
    with torch.inference_mode():
        out=m(*args,valid);need(all(torch.isfinite(x).all() for x in out),'nonfinite output');need(torch.equal(out[3][0,:16],args[5][0]),'target mask');bad=list(args);bad[4]=torch.where(valid,args[4],torch.full_like(args[4],float('nan')));need(equal(out,m(*bad,valid)),'unknown field leakage')
        perm=torch.arange(15,-1,-1);pa=list(args);pa[4]=args[4][:,perm];pa[5]=args[5][:,perm];po=m(*pa,valid[:,perm]);need(torch.allclose(out[0],po[0],atol=2e-4,rtol=1e-4) and torch.allclose(out[1][:,:16][:,perm],po[1][:,:16],atol=2e-4,rtol=1e-4),'permutation mismatch')
    need(all(torch.equal(v,before[k]) for k,v in core.state_dict().items()),'legacy weights modified')
    report=dict(status='VLA_MASKED_V2_SHADOW_PASS',checkpoint_sha256=sha(a.checkpoint),replay_sha256=sha(a.replay),packet_sha256=sha(a.packet),legacy_parity_rows=replay,active_slots=int(args[5].sum()),known_fields_per_slot=valid[0,args[5][0]].sum(-1).tolist(),prediction=ACTIONS[int(out[0][0].argmax())] if bool(out[4].item()) else None,action_logits=out[0][0].tolist(),unknown_value_invariance=True,permutation_pass=True,legacy_weights_unchanged=True,mask_branch_trained=False,mask_branch_initialization='zero',target_selection_validated=False,registration_validated=False,independent_accuracy_validated=False,motion_authorized=False,deployment_ready=False)
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=False);torch.save({'state_dict':m.state_dict(),'metadata':report},dest/'masked_v2_initial.pt');(dest/'REPORT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print(json.dumps(report,indent=2,ensure_ascii=False));print(report['status'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true')
    for k in ['root','checkpoint','replay','capture','packet','out']:p.add_argument('--'+k)
    main(p.parse_args())
