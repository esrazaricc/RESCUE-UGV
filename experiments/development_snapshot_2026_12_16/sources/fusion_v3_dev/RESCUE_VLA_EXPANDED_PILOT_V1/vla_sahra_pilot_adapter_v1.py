#!/usr/bin/env python3
"""Read-only adapter for Sahra expert pilot ZIP; offline forward smoke only.
Run supplied verify_dataset.py separately. No optimizer, ROS or motion API.
Existing VLA normalization unchanged. Missing inputs explicitly masked.
"""
import argparse, collections, hashlib, io, json, math, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
from vla_dataset_v1 import ACTIONS, encode, DTYPES

class SahraPilot:
    def __init__(self, archive):
        self.archive=Path(archive)
        with zipfile.ZipFile(self.archive) as z:
            names=z.namelist()
            if len(names)!=len(set(names)) or z.testzip() is not None:
                raise ValueError('ZIP integrity failure')
            manifests=[n for n in names if n=='manifest.jsonl' or n.endswith('/manifest.jsonl')]
            if len(manifests)!=1: raise ValueError('Expected one manifest')
            self.prefix=manifests[0][:-len('manifest.jsonl')]
            self.rows=[json.loads(s) for s in z.read(manifests[0]).splitlines() if s.strip()]
        if not self.rows or len({r['sample_id'] for r in self.rows})!=len(self.rows): raise ValueError('Empty or duplicate samples')
        if any(r['split']!='train' for r in self.rows): raise ValueError('This adapter is for train-only pilot')
    def __len__(self): return len(self.rows)
    def read(self, path):
        p=PurePosixPath(path)
        if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0]!='sensors': raise ValueError('Not an admitted sensor path')
        with zipfile.ZipFile(self.archive) as z: return z.read(self.prefix+str(p))
    def __getitem__(self, i):
        r=self.rows[i]; m=r['modalities']; t=r['timestamp_ns']
        text=r['instruction_tr']; action=r['expert_action']
        if not isinstance(text,str) or not text.strip() or action not in ACTIONS or r['executed_action']!=action or r['action_result']['status']!='succeeded': raise ValueError('Invalid decision')
        if not isinstance(t,int) or t>r['start_sim_ns']: raise ValueError('Noncausal decision observation')
        if m.get('aerial') is not None: raise ValueError('This pilot adapter does not support aerial observations')
        raw={}
        for k,dtype in DTYPES.items():
            v=m[k]; x=np.load(io.BytesIO(self.read(v['file'])),allow_pickle=False)
            if x.dtype!=dtype or x.shape!=(240,320)+((3,) if k=='rgb' else ()): raise ValueError('Invalid '+k)
            if abs(v['stamp_ns']-t)>100_000_000 or v['stamp_ns']>r['start_sim_ns']: raise ValueError('Sensor timing outside pilot limit')
            raw[k]=x
        if m['rgb']['stamp_ns']!=t: raise ValueError('RGB stamp mismatch')
        if m['rgb'].get('image_sha256') and hashlib.sha256(str(raw['rgb'].shape).encode()+raw['rgb'].tobytes()).hexdigest()!=m['rgb']['image_sha256']: raise ValueError('RGB hash mismatch')
        # Map pose not available: odometry positions are NOT map positions.
        state=np.zeros(7,np.float32); state_mask=np.zeros(7,bool)
        od=m.get('odom')
        if od is not None and abs(od['stamp_ns']-t)<=100_000_000 and od['stamp_ns']<=r['start_sim_ns']:
            for j,field,k in [(4,'linear',0),(5,'angular',2)]:
                val=float(od['value'][field][k]);
                if math.isfinite(val): state[j]=val; state_mask[j]=True
        prev=r.get('previous_executed_action')
        if prev is not None and prev not in ACTIONS: raise ValueError('Invalid prior action')
        return {'ground':encode(raw),'aerial':np.zeros((6,640,640),np.float32),
                'vision_mask':np.array([1,1,1,0,0,0],bool),'state':state,'state_mask':state_mask,
                'instruction':text,'action_label':ACTIONS.index(action),'target_label':-100,
                'previous_executed_action':-100 if prev is None else ACTIONS.index(prev),
                'lidar_present':m.get('lidar') is not None,'episode_id':r['episode_id'],
                'sample_id':r['sample_id'],'stamp_ns':t,'motion_authorized':False}

def smoke(archive):
    import torch
    from vla_temporal_policy_v1 import RescueTemporalPolicyV1
    from vla_language_v1 import tokenize
    from vla_spatial_memory_v1 import FEATURES, MAX_TARGETS
    torch.set_num_threads(2); torch.manual_seed(42)
    ds=SahraPilot(archive); model=RescueTemporalPolicyV1().eval(); before=[p.detach().clone() for p in model.parameters()]
    results=[]
    with torch.inference_mode():
        for i in range(len(ds)):
            s=ds[i]; ids,lm=tokenize([s['instruction']]); tensor=lambda k:torch.from_numpy(s[k])[None]
            # Isolated decision snapshots, not a dense recurrent sequence. Reset each row.
            args=(tensor('ground'),tensor('aerial'),ids,lm,torch.zeros(1,MAX_TARGETS,len(FEATURES)),torch.zeros(1,MAX_TARGETS,dtype=torch.bool),tensor('state'),tensor('state_mask'),torch.tensor([s['previous_executed_action']]),model.initial(1,torch.device('cpu')),torch.tensor([True]),tensor('vision_mask'))
            out,h=model.step(*args)
            if not(out['action_logits'].shape==(1,5) and out['target_logits'].shape==(1,17) and h.shape==(1,64) and bool(out['score_available'].all()) and all(torch.isfinite(x).all() for x in [*out.values(),h])): raise RuntimeError('Forward contract failure')
            if out['target_mask'][0,:MAX_TARGETS].any(): raise RuntimeError('Unexpected target slot')
            # Mask invariance: replacing missing aerial padding must not change results.
            other=list(args);other[1]=torch.ones_like(args[1]);o2,h2=model.step(*other)
            if not all(torch.allclose(out[k],o2[k],atol=1e-6,rtol=1e-6) for k in out) or not torch.allclose(h,h2,atol=1e-6,rtol=1e-6): raise RuntimeError('Missing aerial mask not respected')
            results.append({'episode':s['episode_id'],'label':ACTIONS[s['action_label']],'forward_ok':True,'aerial_mask_ok':True,'lidar_present':s['lidar_present'],'target_label':-100,'map_pose_masked':not bool(s['state_mask'][:4].any())})
    if not all(torch.equal(a,b) for a,b in zip(before,model.parameters())): raise RuntimeError('Weights changed')
    return {'status':'SAHRA_PILOT_FORWARD_PASS','samples':len(ds),'class_counts':dict(collections.Counter(x['label'] for x in results)),'rows':results,'trained':False,'weights_updated':False,'motion_authorized':False,'training_ready':False,'limitations':['random weights; forward wiring only','isolated decision snapshots; hidden state reset every row','no target supervision, map pose or aerial evidence; masked','LiDAR preserved as metadata only; model has no LiDAR input branch','no independent validation/test scenes']}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--out');a=p.parse_args();r=smoke(a.dataset);text=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False);print(text)
    if a.out: Path(a.out).write_text(text+'\n')
