#!/usr/bin/env python3
"""V7 decision-event training; no ROS, motion, or deployment authorization."""
import argparse, collections, hashlib, io, json, math, random, sys, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
import torch
from vla_dataset_v1 import ACTIONS, encode, DTYPES
from vla_language_v1 import tokenize
from vla_temporal_policy_v1 import RescueTemporalPolicyV1
from vla_spatial_memory_v1 import FEATURES, MAX_TARGETS

def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def counts(rows): return {a:sum(s['action']==a for s in rows) for a in ACTIONS}
def load(path, runtime=None):
    samples=[]; seen=set(); scenes={}; episodes={}; image_splits={}
    with zipfile.ZipFile(path) as z:
        names=z.namelist();need(len(names)==len(set(names)) and z.testzip() is None,'archive integrity')
        rows=[json.loads(l) for l in z.read('manifest.jsonl').splitlines() if l.strip()]
        def arr(v,k,hw):
            p=PurePosixPath(v['file']);need(not p.is_absolute() and '..' not in p.parts and p.parts[0]=='sensors','sensor path')
            x=np.load(io.BytesIO(z.read(str(p))),allow_pickle=False)
            need(x.dtype==DTYPES[k] and x.shape==hw+((3,) if k=='rgb' else ()), 'shape/dtype '+str(p))
            if v.get('image_sha256'):need(sha(str(x.shape).encode()+x.tobytes())==v['image_sha256'],'image hash '+str(p))
            return x
        for r in rows:
            sid=r['sample_id'];ep=r['episode_id'];scene=r['scene_id'];sp=r['split'];t=r['timestamp_ns'];m=r['modalities'];act=r['expert_action'];text=r['instruction_tr']
            need(sid not in seen and sp in ('train','val','test') and act in ACTIONS and act==r['executed_action'] and r['action_result']['status']=='succeeded','decision '+sid);seen.add(sid)
            need(isinstance(text,str) and text.strip() and t<=r['start_sim_ns']<=r['end_sim_ns'],'time/text '+sid)
            need(scenes.setdefault(scene,sp)==sp and episodes.setdefault(ep,sp)==sp,'split leakage')
            raw={}; mask=np.zeros(6,bool); masked=[]
            for j,k in enumerate(DTYPES):
                v=m[k];x=arr(v,k,(240,320));good=v['stamp_ns']==t
                need(abs(v['stamp_ns']-t)<=100_000_000 and v['stamp_ns']<=r['start_sim_ns'],'ground time')
                raw[k]=x if good else np.zeros_like(x);mask[j]=good
                if not good:masked.append(k)
            need(mask[0],'missing RGB');h=sha(raw['rgb'].tobytes());need(image_splits.setdefault(h,sp)==sp,'identical RGB across splits')
            g=encode(raw);g[4:6]*=mask[2]
            a=np.zeros((6,640,640),np.float32);air=m.get('aerial')
            if air:
                x=arr(air,'rgb',(640,640));age=t-air['stamp_ns']
                need(abs(age)<=100_000_000 and air['stamp_ns']<=r['start_sim_ns'],'air time')
                # Explicit prior-only RGB tolerance; no air thermal/depth or coordinate association.
                if 0<=age<=100_000_000:a[:3]=x.transpose(2,0,1)/255.;mask[3]=True
                else:masked.append('aerial_rgb')
            st=np.zeros(7,np.float32);sm=np.zeros(7,bool);od=m.get('odom')
            if od and 0<=t-od['stamp_ns']<=100_000_000:
                for j,k,n in [(4,'linear',0),(5,'angular',2)]:
                    v=float(od['value'][k][n]);need(math.isfinite(v),'odom nonfinite');st[j]=v;sm[j]=True
            f=np.zeros((MAX_TARGETS,len(FEATURES)),np.float32);mm=np.zeros(MAX_TARGETS,bool)
            if runtime is not None:
                from scipy.ndimage import label
                data={k:raw[k] for j,k in enumerate(DTYPES) if mask[j]}
                per=runtime.infer('ground',t,**data,sensor_stamps_ns={k:t for k in data},profile='compatibility')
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
            need(np.isfinite(f).all(),'features nonfinite')
            samples.append(dict(id=sid,ep=ep,scene=scene,split=sp,t=t,start=r['start_sim_ns'],end=r['end_sim_ns'],action=act,prior=r.get('previous_executed_action'),text=text,ground=g,aerial=a,vision_mask=mask,state=st,state_mask=sm,features=f,mm=mm,masked=masked))
    return samples

def sequences(rows):
    groups=collections.defaultdict(list)
    for s in rows:groups[s['ep']].append(s)
    seq=[]
    for ep,rr in sorted(groups.items()):
        prev=None;cur=[]
        for s in sorted(rr,key=lambda x:x['t']):
            # Decision-event memory, NOT dense frame GRU: previous completed action must
            # match, observation must follow completion within 2s. Instruction changes
            # within an evidenced episode are allowed; exact frame dt only if <=2s.
            link=prev is not None and s['prior']==prev['action'] and 0<=s['t']-prev['end']<=2_000_000_000 and prev['t']<s['t']
            if not link:
                if cur:seq.append(cur)
                cur=[]
            s=dict(s,state=s['state'].copy(),state_mask=s['state_mask'].copy(),reset=not link,prev=ACTIONS.index(prev['action']) if link else -100)
            if link and s['t']-prev['t']<=2_000_000_000:s['state'][6]=(s['t']-prev['t'])/2e9;s['state_mask'][6]=True
            cur.append(s);prev=s
        if cur:seq.append(cur)
    return seq

def step(m,s,h,dev,cold=False):
    t=lambda k:torch.from_numpy(s[k])[None].to(dev)
    ids,lm=tokenize([s['text']]);reset=torch.tensor([s['reset'] or cold],device=dev)
    o,h=m.step(t('ground'),t('aerial'),ids.to(dev),lm.to(dev),t('features'),t('mm'),t('state'),t('state_mask'),torch.tensor([s['prev']],device=dev),h,reset,t('vision_mask'))
    need(o['score_available'].all() and torch.isfinite(o['action_logits']).all(),'invalid score')
    return o['action_logits'],h

def evaluate(m,seq,dev,cold=False):
    m.eval(); rows=[]
    with torch.inference_mode():
        for ss in seq:
            h=m.initial(1,dev)
            for s in ss:
                x,h=step(m,s,h,dev,cold);pred=ACTIONS[int(x.argmax(-1))];rows.append(dict(id=s['id'],episode=s['ep'],expected=s['action'],predicted=pred,correct=pred==s['action'],reset=s['reset']))
    return dict(count=len(rows),accuracy=sum(r['correct'] for r in rows)/len(rows) if rows else None,per_class={a:dict(count=sum(r['expected']==a for r in rows),correct=sum(r['expected']==a and r['correct'] for r in rows)) for a in ACTIONS},rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--runtime');p.add_argument('--out-dir',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--epochs',type=int,default=20);p.add_argument('--audit-only',action='store_true');a=p.parse_args();need(1<=a.epochs<=100,'epochs');torch.set_num_threads(2);torch.manual_seed(42);rng=random.Random(42)
    rt=None
    if a.runtime:
        sys.path.insert(0,str(Path(a.runtime).resolve()));from perception_runtime import PerceptionRuntime
        rt=PerceptionRuntime(Path(a.runtime)/'config.json',sources=('ground',));need(rt.model_info()['ground']['sha256']=='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','unexpected Arzu weight')
    rows=load(a.dataset,rt);spl={k:[s for s in rows if s['split']==k] for k in ('train','val','test')};sq={k:sequences(v) for k,v in spl.items()}
    report=dict(dataset_sha256=sha(Path(a.dataset).read_bytes()),split_counts={k:counts(v) for k,v in spl.items()},scene_splits={k:sorted({s['scene'] for s in v}) for k,v in spl.items()},sequences={k:[dict(episode=ss[0]['ep'],actions=[s['action'] for s in ss],ids=[s['id'] for s in ss]) for ss in v] for k,v in sq.items()},masked_rows=[dict(id=s['id'],masked=s['masked']) for s in rows if s['masked']],aerial_rgb_rows=sum(bool(s['vision_mask'][3]) for s in rows),target_rows=sum(bool(s['mm'].any()) for s in rows),runtime=rt.model_info() if rt else None,runtime_files={k:sha((Path(a.runtime)/k).read_bytes()) for k in ('perception_runtime.py','config.json','npcompat.py','edge_pipeline.py')} if rt else None,motion_authorized=False,deployment_ready=False,target_supervised=False,registration_validated=False,limitations=['Sparse decision events, not continuous sensor sequence. Same episode may change instruction; only prior completed action links within 2s of completion.','Aerial RGB prior-only <=100ms; no aerial thermal/depth, TF or association.','Map pose masked; target tokens are sensor proposals without map coordinates.','Held-out scenes contain EXPLORE only; no held-out accuracy for other actions. Detector pretraining overlap unknown.','New random initialization; no old checkpoint or retrospective/synthetic rows; no target-label loss.'])
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False);(out/'V7_DATA_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print('V7_DATA_AUDIT_OK',json.dumps({k:report[k] for k in ('split_counts','aerial_rgb_rows','target_rows')}),flush=True)
    if a.audit_only:return
    dev=torch.device(a.device);need(a.device!='cuda' or torch.cuda.is_available(),'CUDA unavailable');m=RescueTemporalPolicyV1().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001)
    c=counts(spl['train']);need(all(c.values()),'missing train class');w=torch.tensor([1/c[k] for k in ACTIONS],device=dev);w/=w.mean();hist=[];before=m.gru.weight_hh.detach().clone();train=sq['train'];need(any(len(s)>1 for s in train),'no recurrent sequence')
    denom=sum(w[ACTIONS.index(v['action'])].item() for v in spl['train'])
    for e in range(a.epochs):
        m.train();order=list(range(len(train)));rng.shuffle(order);opt.zero_grad(set_to_none=True);tot=0.
        for i in order:
            h=m.initial(1,dev);loss=0.
            for s in train[i]:
                x,h=step(m,s,h,dev);y=torch.tensor([ACTIONS.index(s['action'])],device=dev);loss=loss+torch.nn.functional.cross_entropy(x,y)*w[y[0]]/denom
            need(torch.isfinite(loss),'loss');loss.backward();tot+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();hist.append(tot);print('V7_SEQUENCE_EPOCH',e+1,'LOSS',round(tot,6),flush=True)
    need(not torch.equal(before,m.gru.weight_hh),'GRU recurrent weights unchanged');report.update(status='V7_SEQUENCE_DIAGNOSTIC_COMPLETE',history=hist,recurrent_weight_updated=True,train=evaluate(m,train,dev),val=evaluate(m,sq['val'],dev),test=evaluate(m,sq['test'],dev),train_cold_ablation=evaluate(m,train,dev,True),temporal_sequence_supervised=True,actions=list(ACTIONS),architecture='RescueTemporalPolicyV1');ck=out/'rescue_temporal_v7_diagnostic.pt';torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},metadata=report),ck);report['checkpoint_sha256']=sha(ck.read_bytes());clone=RescueTemporalPolicyV1().to(dev);clone.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict']);need(evaluate(clone,sq['test'],dev)==report['test'],'reload mismatch');report['checkpoint_reload_ok']=True;(out/'V7_SEQUENCE_REPORT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print(report['status'],json.dumps({k:report[k]['accuracy'] for k in ('train','val','test','train_cold_ablation')}),flush=True)
if __name__=='__main__':main()
