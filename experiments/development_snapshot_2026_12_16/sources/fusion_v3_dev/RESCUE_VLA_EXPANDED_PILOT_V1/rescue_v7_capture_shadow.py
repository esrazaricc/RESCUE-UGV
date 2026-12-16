#!/usr/bin/env python3
"""V7 stationary capture -> model proposal, read-only; no ROS actuator."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from vla_dataset_v1 import ACTIONS, DTYPES, encode
from vla_language_v1 import tokenize
from vla_temporal_policy_v1 import RescueTemporalPolicyV1
from vla_spatial_memory_v1 import FEATURES, MAX_TARGETS

EXPECTED_CHECKPOINT='4fa7b635b8dbcb37054d38ef564c586cdee1f88b37fea2f3d59d857aedb540b2'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def features(raw,mask,per):
    f=np.zeros((MAX_TARGETS,len(FEATURES)),np.float32);mm=np.zeros(MAX_TARGETS,bool)
    from scipy.ndimage import label
    need(not per['motion_authorized'],'perception scope'); details=[]
    if mask[1] and mask[2]:
        th=raw['thermal'];d=raw['depth'];labs,n=label((th>=30000)&(th<=31800),np.ones((3,3),int))
        for i in range(1,n+1):
            yy,xx=np.where(labs==i);zv=d[yy,xx];valid=np.isfinite(zv)&(zv>.1)&(zv<30);nv=int(valid.sum())
            if nv<12 or nv/len(zv)<.5:continue
            matches=[]
            for c in per['candidates']:
                if c['status']!='RGB_THERMAL_CANDIDATE':continue
                b=c.get('bbox_xyxy',c.get('bbox_uv',c.get('bbox')));need(b is not None,'bbox contract');x0,y0,x1,y1=b
                if np.mean((xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1))>=.8:matches.append(c)
            vals={'ground_present':1.,'ground_warm_fraction':len(xx)/th.size,'ground_valid_fraction':nv/len(xx),'ground_depth':float(np.median(zv[valid]))/30.}
            if len(matches)==1:
                c=matches[0];e=c['evidence']['depth_evidence'];vals.update(ground_rgb_conf=c['confidence'],ground_warm_fraction=e['warm_box_fraction'],ground_valid_fraction=e.get('valid_warm_depth_fraction') or 0.,ground_local_continuity=e.get('local_continuity') or 0.)
            details.append(vals)
    # RGB-only proposals are separate if no thermal/depth target was admitted.
    if not details:
        for c in per['candidates']:
            if c.get('confidence') is not None:details.append({'ground_present':1.,'ground_rgb_conf':float(c['confidence'])})
    need(len(details)<=MAX_TARGETS,'target capacity')
    for j,v in enumerate(details):f[j]=[v.get(k,0.) for k in FEATURES];mm[j]=True

    need(np.isfinite(f).all(),'nonfinite target features')
    return f,mm

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--instruction',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    need(a.instruction.strip(),'missing instruction');need(not a.out.exists(),'output exists');need(sha(a.checkpoint)==EXPECTED_CHECKPOINT,'checkpoint hash mismatch');torch.set_num_threads(2)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=True);meta=c['metadata'];m=RescueTemporalPolicyV1().eval();m.load_state_dict(c['state_dict'],strict=True)
    r=json.loads(a.capture.read_text());need(r['status']=='VERIFY_CAPTURE_COMPLETE' and len(r['samples'])>=3,'capture incomplete');need(r['runtime_hashes']==meta['runtime_files'],'runtime source mismatch');need(not r['motion_authorized'],'capture scope')
    rows=[];last=-1;seen=set();ids,lm=tokenize([a.instruction]);need(lm.any(),'tokenized instruction missing');
    for s in r['samples']:
        t=s['stamp_ns'];need(t>last,'nonmonotonic stamp');last=t
        n=Path(s['file']);need(n.name==str(n),'frame path');fp=a.capture.parent/n;need(sha(fp)==s['sha256'],'frame hash mismatch')
        per=s['runtime'];need(per['source']=='ground' and per['profile']=='compatibility' and per['stamp_ns']==t,'perception contract');need(per['model']['sha256']==meta['runtime']['ground']['sha256'],'perception weight mismatch');need(all(per['sensor_stamps_ns'].get(k)==t for k in DTYPES),'sensor mismatch')
        with np.load(fp,allow_pickle=False) as z: raw={k:z[k] for k in DTYPES}
        for k,x in raw.items():need(x.dtype==DTYPES[k] and x.shape==(240,320)+((3,) if k=='rgb' else ()),'shape/dtype '+k)
        content=hashlib.sha256(b''.join(raw[k].tobytes() for k in DTYPES)).hexdigest()
        if content in seen: continue
        seen.add(content);mask=np.array([1,1,1,0,0,0],bool);f,mm=features(raw,mask,per);state=np.zeros(7,np.float32);sm=np.zeros(7,bool)
        if 0<=t-s['odom_stamp_ns']<=100_000_000:
            v=s['odom_velocity'];need(np.isfinite(v).all(),'odom nonfinite');state[4]=v[0];state[5]=v[2];sm[4:6]=True
        ten=lambda x:torch.from_numpy(x)[None]
        with torch.inference_mode():
            o,h=m.step(ten(encode(raw)),torch.zeros(1,6,640,640),ids,lm,ten(f),ten(mm),ten(state),ten(sm),torch.tensor([-100]),m.initial(1,'cpu'),torch.tensor([True]),ten(mask))
            need(o['score_available'].all() and torch.isfinite(o['action_logits']).all(),'invalid scores');scores=o['action_logits'][0].tolist();act=ACTIONS[int(o['action_logits'].argmax(-1))]
        row=dict(stamp_ns=t,frame=n.name,frame_sha256=s['sha256'],target_count=int(mm.sum()),rgb_candidates=per['candidate_count'],thermal_hypotheses=per.get('thermal_hypothesis_count'),proposal=act,logits=dict(zip(ACTIONS,scores)),odom_mask=sm.tolist(),executed=False,decision='HOLD_SHADOW_ONLY');rows.append(row);print('V7_SHADOW_DECISION',json.dumps(row,ensure_ascii=False),flush=True)
    need(rows,'no unique sensor observations');result=dict(status='V7_CAPTURE_SHADOW_COMPLETE',checkpoint_sha256=EXPECTED_CHECKPOINT,capture_sha256=sha(a.capture),instruction=a.instruction,rows=rows,motion_authorized=False,deployment_ready=False,registration_validated=False,approved_training_samples=0,limitations=['Recorded stationary frames, not continuous control.','Air inputs masked; no executed action history; GRU reset per independent proposal.','User instruction explicit; no expected labels or accuracy claim.','Every action is held, including STOP; no actuator interface.'])
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(result['status'],len(rows),flush=True)
if __name__=='__main__': main()
