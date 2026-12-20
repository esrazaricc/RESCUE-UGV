#!/usr/bin/env python3
"""Export experimental mask-aware VLA, verify local parity, package ARM64 replay.
No training, ROS or motion. Board runner needs only NumPy and ONNX Runtime.
"""
import argparse, hashlib, json, platform, time, sys
from pathlib import Path
import numpy as np
NAMES='ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask feature_valid'.split()
OUT='action_logits target_logits action_mask target_mask score_available hidden_out'.split()

def need(x,msg):
    if not bool(x): raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def verify(got,ref):
    err={}
    for k,x,y in zip(OUT,got,ref):
        need(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all(),k+' shape/type/finite')
        need(np.array_equal(x,y) if x.dtype==bool else np.allclose(x,y,atol=2e-4,rtol=1e-4),k+' parity')
        if x.dtype!=bool:err[k]=float(np.max(np.abs(x-y)))
    return err

def session(p):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1;o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    s=ort.InferenceSession(str(p),sess_options=o,providers=['CPUExecutionProvider'])
    need(s.get_providers()==['CPUExecutionProvider'],'provider')
    need([v.name for v in s.get_inputs()]==NAMES,'input contract')
    need([v.name for v in s.get_outputs()]==OUT,'output contract')
    return s

def export(a):
    import torch, onnx
    from torch import nn
    from rescue_vla_masked_v2 import MaskedVLA
    sys.path.insert(0,str(Path(a.root).resolve()))
    from vla_temporal_policy_v1 import RescueTemporalPolicyV1
    from vla_spatial_memory_v1 import FEATURES
    from vla_dataset_v1 import Capture,encode,ACTIONS
    torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    need(ck['metadata']['status']=='VLA_MASKED_V2_SHADOW_PASS','checkpoint status')
    need(ck['metadata']['mask_branch_trained'] is False,'expected initial checkpoint')
    need(ck['metadata']['packet_sha256']==sha(a.packet) and ck['metadata']['replay_sha256']==sha(a.replay),'source digest mismatch')
    m=MaskedVLA(RescueTemporalPolicyV1()).eval();m.load_state_dict(ck['state_dict'],strict=True)
    need(not m.missing.weight.detach().any(),'expected zero initialization')
    count=sum(p.numel() for p in m.parameters());need(count==244336,'parameter count')
    def pred(d):
        with torch.inference_mode():return [v.detach().cpu().numpy() for v in m(*(torch.from_numpy(np.ascontiguousarray(d[k])) for k in NAMES))]
    def clone(d,**kw):return dict(d,**kw)
    with np.load(a.replay,allow_pickle=False) as z:
        keys=sorted(k.removesuffix('__in__ground') for k in z.files if k.endswith('__in__ground'));need(len(keys)==60,'legacy rows')
        def legacy(k):
            d={n:z[k+'__in__'+n] for n in NAMES[:-1]};d['feature_valid']=np.broadcast_to(d['mm'][...,None],d['features'].shape).copy();return d
        base=legacy('case_06_0')
        p=json.loads(Path(a.packet).read_text())['packet'];cap=Capture(a.capture);r=cap.rows[p['row_index']]
        need(list(FEATURES)==p['feature_names'] and p['motion_authorized'] is False and p['registration_validated'] is False,'packet contract')
        need(all(r[s+'_file']==p[s+'_file'] for s in ('ground','aerial')) and r['aerial_stamp_ns']==p['stamp_ns'] and r['ground_stamp_ns']==p['ground_stamp_ns'],'packet join')
        raw={s:cap.raw(s,r[s+'_file']) for s in ('ground','aerial')};h=hashlib.sha256()
        for s in ('ground','aerial'):
            for k in ('rgb','thermal','depth'):h.update(raw[s][k].tobytes())
        need(h.hexdigest()==p['sensor_sha256'],'raw digest')
        d=clone(base,ground=encode(raw['ground'])[None],aerial=encode(raw['aerial'])[None],features=np.array(p['features'],np.float32)[None],mm=np.array(p['mm'],bool)[None],feature_valid=np.array(p['feature_valid'],bool)[None],state=np.zeros((1,7),np.float32),state_mask=np.zeros((1,7),bool),previous_executed=np.array([-100],np.int64),hidden=np.zeros((1,64),np.float32),reset=np.ones(1,bool),vision_mask=np.ones((1,6),bool))
        need(d['features'].shape==(1,16,27) and d['feature_valid'].shape==(1,16,27),'feature shape')
        need(not (d['feature_valid'] & ~d['mm'][...,None]).any(),'padding validity')
        need(np.isfinite(d['features'][d['feature_valid']]).all(),'known features')
        hist=np.full((1,64),.2,np.float32)
        cases={k:legacy(k) for k in ('case_00_0','case_06_0','case_09_1')}
        cases.update(v4_current=d,v4_unknown=clone(d,features=np.where(d['feature_valid'],d['features'],np.float32(12345))),v4_permuted=clone(d,features=d['features'][:,::-1].copy(),mm=d['mm'][:,::-1].copy(),feature_valid=d['feature_valid'][:,::-1].copy()),v4_history=clone(d,hidden=hist,reset=np.zeros(1,bool)),v4_reset_history=clone(d,hidden=hist),v4_blank=clone(d,ids=np.zeros_like(d['ids']),lm=np.zeros_like(d['lm']),hidden=hist,reset=np.zeros(1,bool)),v4_no_context=clone(d,mm=np.zeros_like(d['mm']),feature_valid=np.zeros_like(d['feature_valid']),vision_mask=np.zeros_like(d['vision_mask']),hidden=hist,reset=np.zeros(1,bool)))
        refs={k:pred(v) for k,v in cases.items()}
        verify(refs['v4_unknown'],refs['v4_current']);verify(refs['v4_reset_history'],refs['v4_current'])
        for k in ('v4_blank','v4_no_context'):
            y=refs[k];need(not y[4].any() and not y[2].any() and not y[3].any() and not y[5].any(),'missing context '+k)
        # Exact replacement of legacy non-divisible adaptive pooling (15x20 -> 4x5).
        class FixedPool(nn.Module):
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
        for branch in m.core.base.encoder.vision.ground.branches:branch.avg=FixedPool(False);branch.peak=FixedPool(True)
        for k,v in cases.items():verify(pred(v),refs[k])
        print('EXACT_POOL_PARITY_PASS',len(cases),flush=True)
        dest=Path(a.out);dest.mkdir(parents=True,exist_ok=False);model=dest/'rescue_vla_masked_initial_v2.onnx'
        with torch.no_grad():torch.onnx.export(m,tuple(torch.from_numpy(np.ascontiguousarray(d[k])) for k in NAMES),str(model),input_names=NAMES,output_names=OUT,opset_version=17,dynamo=False,do_constant_folding=True)
        onnx.checker.check_model(str(model));ss=session(model);errs={}
        for k in keys:
            inp=legacy(k);ref=[z[k+'__out__'+n] for n in OUT];errs[k]=verify(ss.run(OUT,inp),ref)
        print('LEGACY_ORT_PARITY_PASS',len(keys),flush=True)
        for k,v in cases.items():errs[k]=verify(ss.run(OUT,v),refs[k]);print('MASKED_ORT_PARITY_PASS',k,flush=True)
        packed={}
        for k,v in cases.items():
            for n in NAMES:packed[k+'__in__'+n]=v[n]
            for n,y in zip(OUT,refs[k]):packed[k+'__out__'+n]=y
        np.savez_compressed(dest/'masked_v2_board_replay.npz',**packed)
        rep=dict(status='MASKED_V2_EXPORT_PASS',model_sha256=sha(model),replay_sha256=sha(dest/'masked_v2_board_replay.npz'),checkpoint_sha256=sha(a.checkpoint),parameters=count,legacy_replay_rows=len(keys),board_cases=list(cases),v4_prediction=ACTIONS[int(refs['v4_current'][0].argmax())],max_abs_error=max(v for e in errs.values() for v in e.values()),mask_branch_trained=False,unique_new_joint_inputs=1,temporal_sequence_trained=False,registration_validated=False,target_selection_validated=False,motion_authorized=False,deployment_ready=False)
        (dest/'EXPORT_REPORT.json').write_text(json.dumps(rep,indent=2,allow_nan=False));print(json.dumps(rep,indent=2));print(rep['status'],flush=True)

def board(a):
    need(platform.machine()=='aarch64','ARM64 board required');p=Path(a.bundle);r=json.loads((p/'EXPORT_REPORT.json').read_text());model=p/'rescue_vla_masked_initial_v2.onnx';replay=p/'masked_v2_board_replay.npz'
    need(r['status']=='MASKED_V2_EXPORT_PASS' and sha(model)==r['model_sha256'] and sha(replay)==r['replay_sha256'],'bundle digest')
    s=session(model);rows=[]
    with np.load(replay,allow_pickle=False) as z:
        for k in r['board_cases']:
            d={n:z[k+'__in__'+n] for n in NAMES};t=time.perf_counter();y=s.run(OUT,d);ms=(time.perf_counter()-t)*1000;e=verify(y,[z[k+'__out__'+n] for n in OUT]);rows.append(dict(case=k,ms=ms,max_abs_error=max(e.values())));print('ARM64_MASKED_PARITY_PASS',k,flush=True)
        d={n:z['v4_current__in__'+n] for n in NAMES};s.run(OUT,d);times=[]
        for _ in range(10):t=time.perf_counter();s.run(OUT,d);times.append((time.perf_counter()-t)*1000)
    report=dict(status='MASKED_V2_ARM64_PASS',machine=platform.machine(),model_sha256=r['model_sha256'],replay_sha256=r['replay_sha256'],rows=rows,p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),unique_new_joint_inputs=1,mask_branch_trained=False,registration_validated=False,motion_authorized=False,deployment_ready=False)
    out=Path(a.out);need(not out.exists(),'output exists');out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(report['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True);e=sub.add_parser('export')
    for k in ('root','checkpoint','replay','capture','packet','out'):e.add_argument('--'+k,required=True)
    b=sub.add_parser('board');b.add_argument('--bundle',required=True);b.add_argument('--out',required=True);a=p.parse_args();(export if a.mode=='export' else board)(a)
