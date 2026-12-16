#!/usr/bin/env python3
"""Read-only static batch-1 export and ARM64 replay; untrained; no control."""
import argparse, hashlib, json, platform, time, unicodedata, resource
from pathlib import Path
import numpy as np
from vla_dataset_v1 import VLADataset
from vla_spatial_numpy_v1 import build_row, replay_index
NAMES='ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask'.split()
OUT='action_logits target_logits action_mask target_mask score_available hidden_out'.split()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs(ds, replay):
    s=ds[0]; x,mm,_=build_row(ds.capture,ds.rows[0],replay)
    ids=np.zeros((1,160),np.int64)
    raw=unicodedata.normalize('NFC','Enkaz alanını güvenli keşfet.').strip().encode('utf-8')
    ids[0,:len(raw)]=[b+1 for b in raw]
    base=dict(ground=s['ground'][None],aerial=s['aerial'][None],ids=ids,lm=ids!=0,features=x[None],mm=mm[None],state=np.zeros((1,7),np.float32),state_mask=np.zeros((1,7),bool),previous_executed=np.array([-100],np.int64),hidden=np.zeros((1,64),np.float32),reset=np.array([True]),vision_mask=np.ones((1,6),bool))
    return base

def cases(base):
    history=np.full((1,64),.2,np.float32)
    return {'reset':base,'history':dict(base,hidden=history,reset=np.array([False])), 'reset_history':dict(base,hidden=history), 'blank':dict(base,ids=np.zeros_like(base['ids']),lm=np.zeros_like(base['lm']),hidden=history,reset=np.array([False])), 'no_context':dict(base,mm=np.zeros_like(base['mm']),vision_mask=np.zeros_like(base['vision_mask']),hidden=history,reset=np.array([False]))}

def verify(got,expected):
    errors={}
    for k,a,b in zip(OUT,got,expected):
        assert a.shape==b.shape and a.dtype==b.dtype and np.isfinite(a).all(),k
        if a.dtype==bool: assert np.array_equal(a,b),k
        else:
            assert np.allclose(a,b,atol=2e-4,rtol=1e-4), (k,float(np.max(np.abs(a-b))))
            errors[k]=float(np.max(np.abs(a-b)))
    return errors

def semantic(results):
    for k in ('blank','no_context'):
        y=results[k]; assert not y[4].any() and not y[2].any() and not y[3].any() and not y[5].any() and (y[0]==-10000).all() and (y[1]==-10000).all(),k
    verify(results['reset_history'],results['reset'])
    assert results['reset'][4].all() and results['reset'][3][0,-1] and not np.allclose(results['history'][5],results['reset'][5]),'history'

def session(path):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1;o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])

def export(a,base):
    import torch, onnx
    from torch import nn
    from vla_temporal_policy_v1 import RescueTemporalPolicyV1
    torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    model=RescueTemporalPolicyV1().eval()
    count=sum(p.numel() for p in model.parameters());assert count==243607,count
    class Wrap(nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,g,air,ids,lm,x,mm,s,sm,p,h,r,vm):
            o,z=self.m.step(g,air,ids,lm,x,mm,s,sm,p,h,r,vm)
            return tuple(o[k] for k in OUT[:-1])+(z,)
    # Exact fixed-shape adaptive pooling: 15x20 -> 4x5 is non-divisible.
    # PyTorch legacy ONNX export cannot represent that directly.
    class FixedPool(nn.Module):
        def __init__(self,peak):super().__init__();self.peak=peak
        def forward(self,x):
            rows=[]
            for i in range(4):
                cols=[]
                for j in range(5):
                    z=x[:,:,(i*15)//4:((i+1)*15+3)//4,j*4:(j+1)*4]
                    y=torch.amax(z,dim=(-2,-1),keepdim=True) if self.peak else torch.mean(z,dim=(-2,-1),keepdim=True)
                    cols.append(y)
                rows.append(torch.cat(cols,dim=3))
            return torch.cat(rows,dim=2)
    wrapper=Wrap(model).eval()
    def tens(d):return tuple(torch.from_numpy(d[k]) for k in NAMES)
    def predict(d):
        with torch.no_grad():return [v.detach().cpu().numpy() for v in wrapper(*tens(d))]
    refs={k:predict(d) for k,d in cases(base).items()};semantic(refs)
    for branch in model.base.encoder.vision.ground.branches:
        branch.avg=FixedPool(False);branch.peak=FixedPool(True)
    for k,d in cases(base).items():verify(predict(d),refs[k])
    print('EXACT_POOL_PARITY_OK',flush=True)
    model_path=Path(a.model)
    with torch.no_grad():
        torch.onnx.export(wrapper,tens(base),str(model_path),input_names=NAMES,output_names=OUT,opset_version=17,dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(model_path))
    ss=session(model_path)
    assert [v.name for v in ss.get_inputs()]==NAMES
    for k,d in cases(base).items(): print('LOCAL_ORT_PARITY',k,verify(ss.run(OUT,d),refs[k]),flush=True)
    np.savez_compressed(a.reference,**{k+'__'+n:v for k,y in refs.items() for n,v in zip(OUT,y)},model_sha256=np.array(sha(model_path)),input_sha256=np.array(input_sha(base)),parameters=np.array(count))
    print('VLA_EXPORT_OK',count,model_path.stat().st_size,sha(model_path),flush=True)

def input_sha(d):
    h=hashlib.sha256()
    for k in NAMES:h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()

def bench(a,base,ds,replay):
    import onnxruntime as ort
    assert platform.machine()=='aarch64','Run benchmark on Gemstone ARM64'
    ss=session(a.model)
    with np.load(a.reference,allow_pickle=False) as ref:
        assert str(ref['model_sha256'])==sha(a.model),'model hash mismatch'
        input_hash_equal=str(ref['input_sha256'])==input_sha(base)
        if not input_hash_equal: print('INPUT_FLOAT_BYTES_DIFFER: cross-platform preprocessing may round differently; output parity still required',flush=True)
        results={}; errors={}
        for k,d in cases(base).items():
            y=ss.run(OUT,d);errors[k]=verify(y,[ref[k+'__'+n] for n in OUT]);results[k]=y
            print('ARM64_PARITY_OK',k,errors[k],flush=True)
        semantic(results)
        # Replay actual captured rows, preserving their missing commands.
        h=np.zeros((1,64),np.float32); actual=[]; last=None; old=None
        for i,r in enumerate(ds.rows):
            s=ds[i];x,mm,_=build_row(ds.capture,r,replay);t=r['aerial_stamp_ns'];text=r.get('language_instruction') or ''
            assert last is None or t>last
            reset=last is None or t-last>2_000_000_000 or old!=text
            state=np.zeros((1,7),np.float32);sm=np.zeros((1,7),bool)
            if not reset:state[0,-1]=(t-last)/2_000_000_000;sm[0,-1]=True
            ids=np.zeros((1,160),np.int64);raw=unicodedata.normalize('NFC',text).strip().encode('utf-8');assert len(raw)<=160
            ids[0,:len(raw)]=[b+1 for b in raw]
            d=dict(base,ground=s['ground'][None],aerial=s['aerial'][None],features=x[None],mm=mm[None],ids=ids,lm=ids!=0,state=state,state_mask=sm,hidden=h,reset=np.array([reset]))
            y=ss.run(OUT,d);h=y[-1];available=bool(y[4].item());assert available==bool(raw)
            if not raw:assert not h.any() and not y[2].any() and not y[3].any()
            actual.append(available);last=t;old=text
        for _ in range(3):ss.run(OUT,base)
        tt=[]
        for _ in range(15):
            start=time.perf_counter();ss.run(OUT,base);tt.append((time.perf_counter()-start)*1000)
        report=dict(status='GEMSTONE_VLA_TEMPORAL_ONNX_PASS',parameters=int(ref['parameters']),model_sha256=sha(a.model),input_sha256=input_sha(base),local_input_sha256=str(ref['input_sha256']),input_hash_equal=input_hash_equal,machine=platform.machine(),onnxruntime=ort.__version__,providers=ss.get_providers(),threads=4,opset=17,parity=errors,actual_score_available=actual,rows=len(ds),replay_rows=len(replay),warmup=3,runs=15,median_ms=float(np.median(tt)),p95_ms=float(np.percentile(tt,95)),raw_times_ms=tt,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,trained=False,motion_authorized=False,limitations=['random weights, not task accuracy','stationary capture, synthetic command and history for parity','only neural forward timing, excludes preprocessing, YOLO and safety','fixed batch1 and fixed input shapes; caller must validate state and previous action outside ONNX','CPU only, no physical sensor or actuator'])
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2),flush=True);print('GEMSTONE_VLA_TEMPORAL_ONNX_PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','bench']);p.add_argument('--capture',required=True);p.add_argument('--replay',required=True);p.add_argument('--model',default='rescue_temporal_v1.onnx');p.add_argument('--reference',default='rescue_temporal_reference.npz');p.add_argument('--out',default='GEMSTONE_VLA_TEMPORAL_ONNX.json');a=p.parse_args()
    ds=VLADataset(a.capture);replay=replay_index(a.replay,ds.capture);base=inputs(ds,replay)
    if a.mode=='export':export(a,base)
    else:bench(a,base,ds,replay)
