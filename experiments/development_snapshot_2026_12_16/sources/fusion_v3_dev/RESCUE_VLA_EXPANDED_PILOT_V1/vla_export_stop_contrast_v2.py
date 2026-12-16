#!/usr/bin/env python3
"""Export actual pilot checkpoint and replay on ARM64. Offline; no motion API."""
import argparse, hashlib, json, platform, resource, time, zipfile
from pathlib import Path
import numpy as np
NAMES='ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask'.split()
OUT='action_logits target_logits action_mask target_mask score_available hidden_out'.split()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def verify(got,ref):
    errors={}
    for k,a,b in zip(OUT,got,ref):
        check(a.shape==b.shape and a.dtype==b.dtype and np.isfinite(a).all(),k+' contract')
        if a.dtype==bool: check(np.array_equal(a,b),k+' mask mismatch')
        else:
            errors[k]=float(np.max(np.abs(a-b)))
            check(np.allclose(a,b,atol=2e-4,rtol=1e-4),k+' parity '+str(errors[k]))
    return errors

def session(path):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1;o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    s=ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])
    check([x.name for x in s.get_inputs()]==NAMES,'input contract')
    check([x.name for x in s.get_outputs()]==OUT,'output contract')
    return s

def prepare(a):
    import torch
    from vla_sahra_pilot_adapter_v1 import SahraPilot
    from vla_dataset_v1 import ACTIONS
    from vla_language_v1 import tokenize
    from vla_spatial_memory_v1 import MAX_TARGETS, FEATURES
    from vla_temporal_policy_v1 import RescueTemporalPolicyV1
    from train_stop_contrast_v2 import from_record, PROBE_STOP, ROOT
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    report=json.loads(Path(a.train_report).read_text())
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True);meta=ckpt['metadata']
    check(sha(a.checkpoint)==report['checkpoint_sha256'],'checkpoint hash mismatch')
    check(meta['sahra_sha256']==sha(a.dataset)==report['sahra_sha256'],'dataset hash mismatch')
    check(meta['candidate_manifest_sha256']==sha(ROOT/'candidate_manifest.json'),'candidate manifest mismatch')
    check(meta['architecture']=='RescueTemporalPolicyV1' and not meta['deployment_ready'] and not meta['motion_authorized'] and not meta['smoke_random_init'],'checkpoint scope')
    check(meta['actions']==list(ACTIONS) and meta['base_rows']==9 and meta['synthetic_stop_rows']==27,'training contract')
    check(meta['final']==report['final'],'report metadata mismatch')
    model=RescueTemporalPolicyV1().eval();model.load_state_dict(ckpt['state_dict'],strict=True)
    check(sum(p.numel() for p in model.parameters())==243607,'parameter count')
    ds=SahraPilot(a.dataset);base=[]
    for i,row in enumerate(ds.rows):
        s=ds[i];s['features']=np.zeros((MAX_TARGETS,len(FEATURES)),np.float32);s['memory_mask']=np.zeros(MAX_TARGETS,bool)
        for k,sl,j in [('thermal',slice(3,4),1),('depth',slice(4,6),2)]:
            if row['modalities'][k]['stamp_ns']!=s['stamp_ns']:s['ground'][sl]=0;s['vision_mask'][j]=False
        od=row['modalities'].get('odom')
        if od and od['stamp_ns']>s['stamp_ns']:s['state'][4:6]=0;s['state_mask'][4:6]=False
        base.append(s)
    for r in json.loads((ROOT/'candidate_manifest.json').read_text())['rows']:base.append(from_record(r,ROOT/r['raw_file']))
    far=from_record(json.loads((ROOT/'shadow_probe_data/far_thermal.json').read_text()),ROOT/'shadow_probe_data/far_thermal.npz')
    check(len(base)==9,'base count');data={};rows={};prior=report['final']['rows'];air=np.zeros((1,6,640,640),np.float32)
    for i,s in enumerate(base+[far]):
        for j,(text,kind,expected) in enumerate([(s['instruction'],'far_review' if s is far else 'base_replay',ACTIONS[s['action_label']])]+[(t,'stop_phrase_probe','STOP') for t in PROBE_STOP]+[('','missing_instruction',None)]):
            k=f'case_{i:02d}_{j}';ids,lm=tokenize([text]);data[k]=dict(ground=s['ground'][None],aerial=air,ids=ids.numpy(),lm=lm.numpy(),features=s['features'][None],mm=s['memory_mask'][None],state=s['state'][None],state_mask=s['state_mask'][None],previous_executed=np.array([-100],np.int64),hidden=np.zeros((1,64),np.float32),reset=np.array([True]),vision_mask=s['vision_mask'][None]);r=prior[i*6+j];check((r['id'],r['kind'],r['instruction'],r['expected'])==(s['sample_id'],kind,text,expected),'reference row mismatch');rows[k]=dict(r)
    check(len(prior)==len(data)==60,'case count')
    class Wrap(torch.nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,g,air,ids,lm,x,mm,s,sm,p,h,r,vm):
            o,z=self.m.step(g,air,ids,lm,x,mm,s,sm,p,h,r,vm)
            return tuple(o[k] for k in OUT[:-1])+(z,)
    class FixedPool(torch.nn.Module):
        def __init__(self,peak):super().__init__();self.peak=peak
        def forward(self,x):
            rows=[]
            for i in range(4):
                cols=[]
                for j in range(5):
                    z=x[:,:,(i*15)//4:((i+1)*15+3)//4,j*4:(j+1)*4]
                    cols.append(torch.amax(z,dim=(-2,-1),keepdim=True) if self.peak else torch.mean(z,dim=(-2,-1),keepdim=True))
                rows.append(torch.cat(cols,dim=3))
            return torch.cat(rows,dim=2)
    wrap=Wrap(model).eval()
    def tens(d):return tuple(torch.from_numpy(d[k]) for k in NAMES)
    def predict(d):
        with torch.no_grad():return [v.detach().cpu().numpy() for v in wrap(*tens(d))]
    refs={k:predict(d) for k,d in data.items()}
    for k,r in rows.items():
        y=refs[k];pred=ACTIONS[int(y[0][0].argmax())] if y[4].item() else None
        check(pred==r['prediction'],'reference action mismatch '+k)
        if pred is not None:check(np.allclose(y[0][0],r['logits'],atol=5e-4,rtol=2e-4),'reference logits mismatch '+k)
        else:check(not y[2].any() and not y[3].any() and not y[5].any(),'missing instruction not fail closed '+k)
    for branch in model.base.encoder.vision.ground.branches:
        branch.avg=FixedPool(False);branch.peak=FixedPool(True)
    for k,d in data.items():verify(predict(d),refs[k])
    print('CHECKPOINT_AND_EXACT_POOL_PARITY_OK',len(data),flush=True)
    return wrap,tens,data,refs,rows,report

def export(a):
    import torch, onnx
    wrap,tens,data,refs,rows,report=prepare(a)
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=False);model=out/'rescue_temporal_stop_contrast_v2.onnx'
    with torch.no_grad():torch.onnx.export(wrap,tens(data['case_00_0']),str(model),input_names=NAMES,output_names=OUT,opset_version=17,dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(model));ss=session(model);errors={}
    for k,d in data.items():
        errors[k]=verify(ss.run(OUT,d),refs[k]);print('LOCAL_ORT_PARITY_OK',k,errors[k],flush=True)
    np.savez_compressed(out/'replay.npz',**{k+'__in__'+n:v for k,d in data.items() for n,v in d.items()},**{k+'__out__'+n:v for k,y in refs.items() for n,v in zip(OUT,y)})
    manifest={'status':'STOP_CONTRAST_EXPORT_OK','checkpoint_sha256':report['checkpoint_sha256'],'dataset_sha256':report['sahra_sha256'],'model_sha256':sha(model),'replay_sha256':sha(out/'replay.npz'),'cases':list(data),'rows':rows,'local_parity':errors,'parameters':243607,'trained_on_pilot':True,'deployment_ready':False,'motion_authorized':False,'train_only':True,'actions':report['actions'],'limitations':report['limitations']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    bundle=out/'GEMSTONE_STOP_CONTRAST_V2.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in (model,out/'replay.npz',out/'manifest.json',Path(__file__)):z.write(p,p.name)
    print('STOP_CONTRAST_EXPORT_OK',sha(model),'BUNDLE',bundle,flush=True)

def bench(a):
    import onnxruntime as ort
    check(platform.machine()=='aarch64','Expected ARM64 board')
    root=Path(a.bundle_dir);m=json.loads((root/'manifest.json').read_text());model=root/'rescue_temporal_stop_contrast_v2.onnx';replay=root/'replay.npz'
    check(sha(model)==m['model_sha256'] and sha(replay)==m['replay_sha256'],'bundle hash mismatch')
    s=session(model);errors={};rows={};times=[]
    with np.load(replay,allow_pickle=False) as z:
        def inputs(k):return {n:z[k+'__in__'+n] for n in NAMES}
        for k in m['cases']:
            y=s.run(OUT,inputs(k));errors[k]=verify(y,[z[k+'__out__'+n] for n in OUT]);print('ARM64_PARITY_OK',k,errors[k],flush=True)
            if k in m['rows']:
                pred=m['actions'][int(y[0][0].argmax())] if y[4].item() else None;check(pred==m['rows'][k]['prediction'],'action mismatch');rows[k]=dict(m['rows'][k],board_predicted=pred)
        d=inputs('case_00_0')
        for _ in range(3):s.run(OUT,d)
        for _ in range(15):
            t=time.perf_counter();s.run(OUT,d);times.append((time.perf_counter()-t)*1000)
    report=dict(status='GEMSTONE_STOP_CONTRAST_PARITY_PASS',machine=platform.machine(),onnxruntime=ort.__version__,providers=s.get_providers(),model_sha256=sha(model),checkpoint_sha256=m['checkpoint_sha256'],parity=errors,rows=rows,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,trained_on_pilot=True,train_only=True,deployment_ready=False,motion_authorized=False,limitations=m['limitations']+['Board replay of preprocessed tensors; latency excludes preprocessing, perception and navigation.'])
    report['diagnostics']={kind:{'correct':sum(r['board_predicted']==r['expected'] for r in rows.values() if r['kind']==kind),'count':sum(r['kind']==kind for r in rows.values())} for kind in ('base_replay','stop_phrase_probe','far_review','missing_instruction')}
    (root/'GEMSTONE_STOP_CONTRAST_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('GEMSTONE_STOP_CONTRAST_PARITY_PASS',json.dumps({k:v for k,v in report.items() if k not in ('rows','parity','limitations')},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='mode',required=True);e=sp.add_parser('export');e.add_argument('--checkpoint',required=True);e.add_argument('--train-report',required=True);e.add_argument('--dataset',required=True);e.add_argument('--out-dir',required=True);b=sp.add_parser('bench');b.add_argument('--bundle-dir',default='.')
    a=p.parse_args();export(a) if a.mode=='export' else bench(a)
