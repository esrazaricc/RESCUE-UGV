#!/usr/bin/env python3
"""V8_11 + original supervised rehearsal, offline only. Never opens test sensor arrays.
Exact synchronized modality masks, no outcome/target coordinates in policy inputs.
Keep original checkpoint immutable. No ROS, no motion authorization.
"""
import argparse, collections, hashlib, io, json, math, random, sys, zipfile
from pathlib import Path
import numpy as np
EXPECTED='1635cd6efe394e030625ddf1bf7c36a44323e58e16d0488fa5ee3cd9e3aa61a4'
GROUND_SHA='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5'
ACTIONS=('EXPLORE','VERIFY','APPROACH','REPORT','STOP')
def need(p,msg):
    if not bool(p): raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def load_manifest(z):
    rows=[json.loads(l) for l in z.read('manifest.jsonl').splitlines() if l.strip()]
    need(len(rows)==118 and len({r['sample_id'] for r in rows})==118,'manifest size/ids')
    expected={'train':83,'val':17,'test':18}
    need(collections.Counter(r['split'] for r in rows)==expected,'split counts')
    for sp in expected:
        need(set(z.read(f'splits/{sp}.txt').decode().splitlines())=={r['sample_id'] for r in rows if r['split']==sp},'split index')
    for k in ('scene_id','episode_id'):
        groups=collections.defaultdict(set)
        for r in rows: groups[r[k]].add(r['split'])
        need(all(len(v)==1 for v in groups.values()),k+' leakage')
    return rows

def exact_raw(z,r):
    """Read only anchor RGB and exact thermal/depth. Missing placeholders never observed."""
    t=r['timestamp_ns']; raw={}; flags=[]; stamps={}
    shapes={'rgb':(240,320,3),'thermal':(240,320),'depth':(240,320)}
    dtypes={'rgb':np.uint8,'thermal':np.uint16,'depth':np.float32}
    for k in shapes:
        e=r['modalities'].get(k); ok=bool(e and e['stamp_ns']==t)
        if ok:
            arr=np.load(io.BytesIO(z.read(e['file'])),allow_pickle=False)
            need(arr.shape==shapes[k] and arr.dtype==dtypes[k],k+' shape/dtype')
            if k=='rgb': need(hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest()==e['image_sha256'],'RGB hash')
            raw[k]=arr;stamps[k]=t
        flags.append(ok)
    need(flags[0],'RGB missing')
    return raw,stamps,np.array(flags+[False]*3,dtype=bool)

def audit(z,rows):
    c=collections.Counter();groups=collections.defaultdict(list)
    for r in rows:
        groups[r['episode_id']].append(r)
        if r['split']=='test':continue
        raw,_,vm=exact_raw(z,r)
        c[(r['split'],'rows')]+=1
        c[(r['split'],'exact_all_ground')]+=int(vm[:3].all())
        c[(r['split'],'exact_thermal')]+=int(vm[1]);c[(r['split'],'exact_depth')]+=int(vm[2])
    return {'prepared_counts':{s:{k:v for (sp,k),v in c.items() if sp==s} for s in ('train','val')},'test_sensor_arrays_opened':False,'episodes':len(groups)}

def main(a):
    need(sha(a.dataset)==EXPECTED,'Unexpected V8_11 archive digest')
    with zipfile.ZipFile(a.dataset) as z:
        rows=load_manifest(z); au=audit(z,rows);print('V8_AUDIT_PASS',json.dumps(au),flush=True)
        if a.audit_only:return
        train(a,z,rows,au)

def train(a,z,rows,au):
    import torch
    from torch.nn import functional as F
    from rescue_vla_masked_v2 import MaskedVLA, NAMES, OUT
    from rescue_v4_memory_adapter_v1 import adapt,FEATURES
    sys.path.insert(0,str(Path(a.root).resolve()))
    from vla_temporal_policy_v1 import RescueTemporalPolicyV1
    from vla_dataset_v1 import encode,ACTIONS as model_actions
    from vla_language_v1 import tokenize
    sys.path.insert(0,str(Path(a.runtime).resolve()))
    from perception_runtime import PerceptionRuntime
    need(tuple(model_actions)==ACTIONS,'action order');need(1<=a.epochs<=30,'epochs 1..30')
    torch.manual_seed(42);torch.set_num_threads(2);rng=random.Random(42);dev=torch.device(a.device)
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    need(ck['metadata']['status']=='VLA_MASKED_V2_SHADOW_PASS' and not ck['metadata']['mask_branch_trained'],'expected initial V2')
    need(sha(a.replay)==ck['metadata']['replay_sha256'],'legacy replay digest')
    m=MaskedVLA(RescueTemporalPolicyV1()).to(dev).eval();m.load_state_dict(ck['state_dict'],strict=True)
    rt=PerceptionRuntime(str(Path(a.runtime).resolve()/'config.json'),sources=('ground',))
    info=rt.model_info()['ground'];need(info['sha256']==GROUND_SHA and info['providers']==['CPUExecutionProvider'],'ground model provenance')
    prepared={'train':[],'val':[]};stats=collections.Counter(); air=torch.zeros(1,6,640,640,device=dev)
    for r in rows:
        sp=r['split']
        if sp=='test':continue
        raw,stamps,vm=exact_raw(z,r);t=r['timestamp_ns']
        g=rt.infer('ground',t,**raw,sensor_stamps_ns=stamps)
        # Empty source container is NOT an aerial observation. No aerial slots or vision enabled.
        empty=dict(source='aerial',stamp_ns=t,motion_authorized=False,registration_validated=False,candidate_count=0,candidates=[],sensor_status={})
        p=adapt(g,empty); need(all(s['source']=='ground' for s in p['slots']),'aerial slot')
        full=dict(raw);full.setdefault('thermal',np.zeros((240,320),np.uint16));full.setdefault('depth',np.zeros((240,320),np.float32))
        state=np.zeros(7,np.float32);sm=np.zeros(7,bool)
        od=r['modalities'].get('odom')
        if od and od['stamp_ns']==t:
            v=od['value'];vel=[v['linear'][0],v['angular'][2]]
            if all(math.isfinite(float(x)) for x in vel):state[4:6]=vel;sm[4:6]=True
        ids,lm=tokenize([r['instruction_tr']]);need(lm.any(),'empty tokenized instruction')
        # No map pose, no target labels, no future/outcome evidence, reset each decision.
        sample=dict(id=r['sample_id'],ground=encode(full),ids=ids.cpu(),lm=lm.cpu(),features=np.array(p['features'],np.float32),mm=np.array(p['mm'],bool),valid=np.array(p['feature_valid'],bool),state=state,sm=sm,vm=vm,y=ACTIONS.index(r['expert_action']))
        prepared[sp].append(sample);stats[sp+'_active_slot_rows']+=int(p['active_slots']>0);stats[sp+'_active_slots']+=p['active_slots']
        print('V8_PREPARED',sp,r['sample_id'],r['expert_action'],'slots',p['active_slots'],'vision',vm.astype(int).tolist(),flush=True)
    need(len(prepared['train'])==83 and len(prepared['val'])==17,'prepared counts')
    need(stats['train_active_slot_rows']>0,'no V4 feature training rows')
    def forward(s):
        t=lambda k:torch.from_numpy(s[k])[None].to(dev)
        o=m(t('ground'),air,s['ids'].to(dev),s['lm'].to(dev),t('features'),t('mm'),t('state'),t('sm'),torch.tensor([-100],device=dev),torch.zeros(1,64,device=dev),torch.ones(1,dtype=torch.bool,device=dev),t('vm'),t('valid'))
        need(bool(o[4].item()) and torch.isfinite(o[0]).all(),'unavailable/nonfinite scores');return o[0]
    def evaluate(samples):
        mat=np.zeros((5,5),int);m.eval()
        with torch.inference_mode():
            for s in samples:mat[s['y'],int(forward(s).argmax(-1).item())]+=1
        f=[]
        for i in range(4):
            d=mat[i,:].sum()+mat[:,i].sum();f.append(float(2*mat[i,i]/d) if d else 0.)
        return dict(n=int(mat.sum()),correct=int(mat.trace()),accuracy=float(mat.trace()/mat.sum()),macro_f1_four_classes=float(np.mean(f)),confusion_matrix=mat.tolist(),class_order=list(ACTIONS),stop_support=int(mat[4,:].sum()))
    # Reconstruct only the original training rows; never train on the replay probes.
    import train_stop_contrast_v2 as old
    old_ck_path=Path(a.root)/'training_runs/stop_contrast_20261212_013723/rescue_temporal_stop_contrast_diagnostic.pt'
    need(sha(old_ck_path)==ck['metadata']['checkpoint_sha256'],'original checkpoint digest')
    om=torch.load(old_ck_path,map_location='cpu',weights_only=True)['metadata']
    need(sha(a.sahra)==om['sahra_sha256'],'original Sahra training archive digest')
    manifest_path=Path(a.root)/'candidate_manifest.json'
    need(sha(manifest_path)==om['candidate_manifest_sha256'],'original candidate manifest digest')
    manifest=json.loads(manifest_path.read_text())
    need(manifest['approved_training_samples']==0 and manifest['motion_authorized'] is False,'original manifest scope')
    ds=old.SahraPilot(a.sahra); original=[]
    for i,row in enumerate(ds.rows):
        s=ds[i];s['features']=np.zeros((16,27),np.float32);s['memory_mask']=np.zeros(16,bool)
        for k,sl,j in [('thermal',slice(3,4),1),('depth',slice(4,6),2)]:
            if row['modalities'][k]['stamp_ns']!=s['stamp_ns']:s['ground'][sl]=0;s['vision_mask'][j]=False
        od=row['modalities'].get('odom')
        if od and od['stamp_ns']>s['stamp_ns']:s['state'][4:6]=0;s['state_mask'][4:6]=False
        original.append(s)
    for r in manifest['rows']:
        need(r['approval']=='retrospective_review_required' and (r['decision_stamp_ns'] is None or r['stamp_ns']<=r['decision_stamp_ns']),'original candidate scope/time')
        original.append(old.from_record(r,Path(a.root)/r['raw_file']))
    need(len(original)==9 and len({s['sample_id'] for s in original})==9,'original training rows')
    need(not set(old.TRAIN_STOP)&set(old.PROBE_STOP),'STOP phrase overlap')
    def old_sample(s,text=None):
        ids,lm=tokenize([s['instruction'] if text is None else text]);mm=np.asarray(s['memory_mask'],bool);f=np.asarray(s['features'],np.float32)
        return dict(id=s['sample_id'] if text is None else s['sample_id']+'::'+text,ground=np.asarray(s['ground'],np.float32),ids=ids.cpu(),lm=lm.cpu(),features=f,mm=mm,valid=np.broadcast_to(mm[:,None],f.shape).copy(),state=np.asarray(s['state'],np.float32),sm=np.asarray(s['state_mask'],bool),vm=np.asarray(s['vision_mask'],bool),y=int(s['action_label']) if text is None else ACTIONS.index('STOP'))
    rehearsal=[old_sample(s) for s in original]+[old_sample(s,t) for s in original for t in old.TRAIN_STOP]
    # Synthetic instruction contrasts on V8 train backgrounds only. No new physical STOP observations.
    pool=[s for s in prepared['train'] if s['y']!=4];rng.shuffle(pool);contrasts=[]
    for i,s in enumerate(pool[:24]):
        ids,lm=tokenize([old.TRAIN_STOP[i%len(old.TRAIN_STOP)]])
        contrasts.append(dict(s,id=s['id']+'::synthetic_stop',ids=ids.cpu(),lm=lm.cpu(),y=4))
    train_samples=prepared['train']+rehearsal+contrasts
    print('REHEARSAL_PREPARED',json.dumps(dict(v8_real=83,legacy_original=9,legacy_synthetic_stop=27,v8_synthetic_stop=len(contrasts),total=len(train_samples))),flush=True)
    baseline=evaluate(prepared['val']);print('V8_BASELINE_VAL',json.dumps(baseline),flush=True)
    # Known legacy probe is a development retention gate, never a training input or independent test.
    def replay_result():
        with np.load(a.replay,allow_pickle=False) as rp, torch.inference_mode():
            keys=sorted(k.removesuffix('__in__ground') for k in rp.files if k.endswith('__in__ground'));need(len(keys)==60,'legacy replay size')
            agreement=0;stop_total=0;stop_agree=0;blank_ok=0
            for k in keys:
                inp=[torch.from_numpy(rp[k+'__in__'+n]).to(dev) for n in NAMES]
                out=m(*inp,inp[5].unsqueeze(-1).expand_as(inp[4]));old=rp[k+'__out__action_logits'];avail=bool(rp[k+'__out__score_available'].item());now=bool(out[4].item())
                if not avail:blank_ok+=int(not now);continue
                oldpred=int(old.argmax(-1).item());pred=int(out[0].argmax(-1).item()) if now else -1
                agreement+=int(pred==oldpred)
                if oldpred==4:stop_total+=1;stop_agree+=int(pred==4)
            return dict(active_prediction_agreement=agreement,legacy_active_rows=50,legacy_stop_predictions=stop_total,retained_legacy_stop_predictions=stop_agree,blank_abstain=blank_ok)
    # Small, bounded fine-tune: preserve visual/language/GRU and target-head weights.
    for param in m.parameters():param.requires_grad_(False)
    for module in (m.missing,m.core.base.head.action):
        for param in module.parameters():param.requires_grad_(True)
    params=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=0.00025,weight_decay=0.0001)
    counts=np.bincount([s['y'] for s in train_samples],minlength=5);need((counts>0).all(),'missing class')
    w=torch.tensor(np.minimum(np.sqrt(counts.max()/counts),3),dtype=torch.float32,device=dev);w/=w.mean()
    snapshot=lambda:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    best=snapshot();best_val=baseline;best_epoch=0;history=[];baseline_replay=replay_result();need(baseline_replay['legacy_stop_predictions']==38 and baseline_replay['retained_legacy_stop_predictions']==38 and baseline_replay['blank_abstain']==10,'baseline replay drift')
    for ep in range(1,a.epochs+1):
        order=list(range(len(train_samples)));rng.shuffle(order);losses=[];opt.zero_grad(set_to_none=True)
        # eval mode intentionally holds dropout/BN behavior constant; gradients still flow.
        for j,i in enumerate(order):
            s=train_samples[i];y=torch.tensor([s['y']],device=dev);loss=F.cross_entropy(forward(s),y)*w[s['y']]
            need(torch.isfinite(loss),'loss');(loss/4).backward();losses.append(float(loss.detach()))
            if (j+1)%4==0 or j==len(order)-1:
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
        val=evaluate(prepared['val']);retention=replay_result()
        eligible=retention['retained_legacy_stop_predictions']>=38 and retention['blank_abstain']==10
        history.append(dict(epoch=ep,loss=float(np.mean(losses)),val=val,known_replay_development_gate=retention,eligible=eligible))
        if eligible and val['macro_f1_four_classes']>best_val['macro_f1_four_classes']+1e-9:best=snapshot();best_val=val;best_epoch=ep
        print('REHEARSAL_EPOCH',ep,json.dumps(history[-1]),flush=True)
    m.load_state_dict(best,strict=True)
    replay=replay_result();report=dict(status='V8_REHEARSAL_DIAGNOSTIC_COMPLETE',dataset_sha256=EXPECTED,initial_checkpoint_sha256=sha(a.checkpoint),legacy_replay_sha256=sha(a.replay),ground_model=info,audit=au,features=dict(stats),train_rows=83,legacy_original_rows=9,legacy_synthetic_stop_rows=27,v8_synthetic_stop_rows=len(contrasts),total_training_rows=len(train_samples),known_replay_used_for_selection=True,retention_gate_min=38,baseline_replay=baseline_replay,val_rows=17,test_rows_used=0,test_metrics=None,baseline_val=baseline,best_val=best_val,best_epoch=best_epoch,history=history,trainable_parameters=sum(p.numel() for p in params),mask_branch_updated=bool(m.missing.weight.detach().abs().any()),legacy_replay_diagnostic=replay,training_selected=best_epoch>0,temporal_sequence_trained=False,aerial_supervised=False,target_supervised=False,registration_validated=False,motion_authorized=False,deployment_ready=False,limitations=['Ground-only decision diagnostic, all steps reset, no target labels used','No test data used for training/selection; test not evaluated','One V8 real STOP in train, no val/test STOP; synthetic STOP contrasts are not new physical events','Legacy replay is a known development gate used for checkpoint selection, not independent STOP safety validation','Original nine backgrounds are reconstructed from the previous training sources; retrospective samples remain diagnostic','Best epoch may be zero; no model promotion or export authorized'])
    cp=dest/'masked_v2_v8_rehearsal_diagnostic.pt';torch.save(dict(state_dict=best,metadata=report),cp);report['checkpoint_sha256']=sha(cp)
    (dest/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False));print('V8_REHEARSAL_DIAGNOSTIC_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--audit-only',action='store_true')
    for k in ('root','runtime','checkpoint','replay','out','sahra'):p.add_argument('--'+k)
    p.add_argument('--epochs',type=int,default=8);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');a=p.parse_args()
    if not a.audit_only:need(all(getattr(a,k) for k in ('root','runtime','checkpoint','replay','out','sahra')),'training args missing')
    main(a)
