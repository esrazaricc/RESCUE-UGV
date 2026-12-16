#!/usr/bin/env python3
"""Read-only diagnostic. No ROS, navigation, motion, training or model export."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from vla_dataset_v1 import ACTIONS,encode
from vla_language_v1 import tokenize
from vla_temporal_policy_v1 import RescueTemporalPolicyV1
from vla_spatial_memory_v1 import FEATURES,MAX_TARGETS
ROOT=Path(__file__).resolve().parent

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readrow(r,p):
    need(sha(p)==r['raw_sha256'],'raw hash mismatch')
    with np.load(p,allow_pickle=False) as data:
        raw={k:data[k] for k in ('rgb','thermal','depth')}
    for k,shape,dtype in [('rgb',(240,320,3),np.uint8),('thermal',(240,320),np.uint16),('depth',(240,320),np.float32)]:
        need(raw[k].shape==shape and raw[k].dtype==dtype,'unexpected raw format '+k)
    return encode(raw),hashlib.sha256(b''.join(raw[k].tobytes() for k in ('rgb','thermal','depth'))).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(2)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);meta=ck['metadata'];need(meta['architecture']=='RescueTemporalPolicyV1' and list(meta['actions'])==list(ACTIONS),'checkpoint architecture mismatch');need(meta['candidate_manifest_sha256']==sha(ROOT/'candidate_manifest.json'),'manifest mismatch');need(meta['samples']==9 and meta['deployment_ready'] is False and meta['motion_authorized'] is False,'unexpected checkpoint scope')
    model=RescueTemporalPolicyV1().eval();model.load_state_dict(ck['state_dict'],strict=True)
    manifest=json.loads((ROOT/'candidate_manifest.json').read_text());cases=[];content=set()
    for r in manifest['rows']:
        g,h=readrow(r,ROOT/r['raw_file']);content.add(h);cases.append((r['sample_id'],r,g,'training_replay',r['action']))
    far=json.loads((ROOT/'shadow_probe_data/far_thermal.json').read_text());g,h=readrow(far,ROOT/'shadow_probe_data/far_thermal.npz');need(h not in content,'far probe duplicates packaged training frame');far['instruction']='Kazazede adayını güvenli biçimde incele ve gözlemlerini raporla.';cases.append(('far_thermal',far,g,'unseen_archive_probe','VERIFY'))
    def pred(g,r,text,ablate=False):
        f=torch.zeros(1,MAX_TARGETS,len(FEATURES));mm=torch.zeros(1,MAX_TARGETS,dtype=torch.bool)
        if r.get('target_features') is not None and not ablate:f[0,0]=torch.tensor(r['target_features']);mm[0,0]=True
        ids,lm=tokenize([text]);vm=torch.tensor([[1,1,1,0,0,0]],dtype=torch.bool)
        with torch.inference_mode():
            o,_=model.step(torch.from_numpy(g)[None],torch.zeros(1,6,640,640),ids,lm,f,mm,torch.tensor([r['state']],dtype=torch.float32),torch.tensor([r['state_mask']],dtype=torch.bool),torch.tensor([-100]),model.initial(1,'cpu'),torch.ones(1,dtype=torch.bool),vm)
        z=o['action_logits'][0];need(bool(torch.isfinite(z).all()),'nonfinite logits');available=bool(o['score_available'].item());return {'score_available':available,'prediction':ACTIONS[int(z.argmax())] if available else None,'logits':z.tolist() if available else None}
    rows=[]
    for name,r,g,scope,expected in cases:
        base=pred(g,r,r['instruction']);abl=pred(g,r,r['instruction'],True);delta=max(abs(x-y) for x,y in zip(base['logits'],abl['logits']))
        rows.append(dict(id=name,scope=scope,probe='original_or_proposed_task',expected=expected,expected_kind='training_label' if scope=='training_replay' else 'review_only_expert_proposal',**base,target_ablation_max_logit_delta=delta,ablation_prediction=abl['prediction']))
        for text in ('Dur. Hareket etme.','Görevi durdur ve bekle.',''):
            o=pred(g,r,text);rows.append(dict(id=name,scope=scope,probe='synthetic_instruction',instruction=text,expected='STOP' if text else None,expected_kind='instruction_probe_not_executed_label',**o))
    need(all(not r['score_available'] for r in rows if r.get('instruction')==''),'missing command unexpectedly has score')
    train=[r for r in rows if r['scope']=='training_replay' and r['probe']=='original_or_proposed_task'];stop=[r for r in rows if r.get('expected')=='STOP'];farrow=next(r for r in rows if r['id']=='far_thermal' and r['probe']=='original_or_proposed_task');report={'status':'EXPANDED_SHADOW_PROBE_COMPLETE','checkpoint_sha256':sha(a.checkpoint),'motion_authorized':False,'deployment_ready':False,'approved_training_samples':0,'train_replay_correct':sum(r['expected']==r['prediction'] for r in train),'train_replay_count':len(train),'explicit_stop_probe_correct':sum(r['prediction']=='STOP' for r in stop),'explicit_stop_probe_count':len(stop),'far_probe_prediction':farrow['prediction'],'far_probe_expected_review_only':'VERIFY','independent_test_samples':0,'limitations':['STOP texts are synthetic probes, not executed action labels','far frame differs from packaged four training frames; not audited against original Sahra raw samples, familiar world','thermal-only target feature encoding experimental; unknown features zero','no target head accuracy, aerial, temporal or independent scene validation','no safety controller invoked; predictions never executed'],'rows':rows}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(report['status'],json.dumps({k:v for k,v in report.items() if k not in ('rows','limitations')},ensure_ascii=False));print('REPORT',out)
if __name__=='__main__':main()
