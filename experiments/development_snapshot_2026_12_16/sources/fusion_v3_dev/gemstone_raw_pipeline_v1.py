#!/usr/bin/env python3
"""Offline raw sensor -> perception and trained VLA replay, no control API."""
import argparse, hashlib, io, json, platform, resource, sys, time, unicodedata
from pathlib import Path
import numpy as np
from vla_dataset_v1 import ACTIONS
from vla_sahra_pilot_adapter_v1 import SahraPilot

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def prepare(ds,i):
    r=ds.rows[i]; s=ds[i]; stamp=s['stamp_ns']; stamps={k:r['modalities'][k]['stamp_ns'] for k in ('rgb','thermal','depth')}
    raw={k:np.load(io.BytesIO(ds.read(r['modalities'][k]['file'])),allow_pickle=False) for k in stamps}
    for k,channels,j in [('thermal',slice(3,4),1),('depth',slice(4,6),2)]:
        if stamps[k]!=stamp: s['ground'][channels]=0.;s['vision_mask'][j]=False
    text=unicodedata.normalize('NFC',s['instruction']).strip().encode('utf-8');check(0<len(text)<=160,'language length')
    ids=np.zeros((1,160),np.int64);ids[0,:len(text)]=np.frombuffer(text,np.uint8).astype(np.int64)+1
    d=dict(ground=s['ground'][None],aerial=s['aerial'][None],ids=ids,lm=ids!=0,features=np.zeros((1,16,27),np.float32),mm=np.zeros((1,16),bool),state=s['state'][None],state_mask=s['state_mask'][None],previous_executed=np.array([-100],np.int64),hidden=np.zeros((1,64),np.float32),reset=np.array([True]),vision_mask=s['vision_mask'][None])
    return r,s,raw,stamps,d

def check_inputs(d,z,key):
    for n,v in d.items():
        ref=z[key+'__in__'+n]
        check(v.shape==ref.shape and v.dtype==ref.dtype,'input contract '+n)
        check(np.allclose(v,ref,atol=1e-6,rtol=1e-6) if v.dtype.kind=='f' else np.array_equal(v,ref),'raw input differs '+n)

def stats(v): return {'median_ms':float(np.median(v)), 'p95_ms':float(np.percentile(v,95)), 'n':len(v)}

def main(a):
    import onnxruntime as ort
    from vla_export_trained_pilot_v1 import NAMES, OUT, session, verify
    root=Path(a.pilot_bundle); m=json.loads((root/'manifest.json').read_text());model=root/'rescue_temporal_pilot_v1.onnx'; replay=root/'replay.npz'
    check(m['trained_on_pilot'] and not m['motion_authorized'] and not m['deployment_ready'],'pilot flags')
    check(sha(model)==m['model_sha256'] and sha(replay)==m['replay_sha256'] and sha(a.dataset)==m['dataset_sha256'],'model/replay/dataset hash mismatch')
    ds=SahraPilot(a.dataset)
    runtime=Path(a.runtime).resolve();sys.path.insert(0,str(runtime))
    from perception_runtime import PerceptionRuntime
    rt=PerceptionRuntime(runtime/'config.json'); vla=session(model)
    info=rt.model_info();check(all(v['providers']==['CPUExecutionProvider'] for v in info.values()) and vla.get_providers()==['CPUExecutionProvider'],'nonlocal provider')
    results=[];timings=[]
    with np.load(replay,allow_pickle=False) as z:
        for i in range(len(ds)):
            key='pilot_%02d'%i
            start=time.perf_counter(); r,s,raw,stamps,d=prepare(ds,i);prep=(time.perf_counter()-start)*1000
            check(s['sample_id']==m['rows'][key]['sample_id'],'sample mismatch');check_inputs(d,z,key)
            t=time.perf_counter(); perception=rt.infer('ground',s['stamp_ns'],**raw,sensor_stamps_ns=stamps); pms=(time.perf_counter()-t)*1000
            t=time.perf_counter();y=vla.run(OUT,d);vms=(time.perf_counter()-t)*1000
            errors=verify(y,[z[key+'__out__'+n] for n in OUT]);check(y[4].all() and y[2].all() and not y[3][0,:16].any(),'pilot output masks')
            pred=ACTIONS[int(y[0][0].argmax())];check(pred==m['rows'][key]['predicted'],'action mismatch');check(not perception['motion_authorized'],'perception authorization')
            row=dict(sample_id=s['sample_id'],expert_action=r['expert_action'],pilot_prediction=pred,perception=perception,raw_to_tensor_parity=True,output_parity=errors,prep_ms=prep,perception_ms=pms,vla_ms=vms,serial_sum_ms=prep+pms+vms,motion_authorized=False)
            results.append(row);timings.append([prep,pms,vms,prep+pms+vms]);print('RAW_GROUND_VLA_OK',key,pred,'candidates',perception['candidate_count'],'serial_ms',round(row['serial_sum_ms'],2),flush=True)
    ar=Path(a.aerial);ar_report=json.loads((ar/'AERIAL_CANDIDATES_V1.json').read_text());air=[]
    for row in ar_report['samples']:
        stamps=row['stamps_ns'];check(len(set(stamps.values()))==1,'aerial stamps differ');fn=Path(row['file']);check(fn.name==str(fn),'aerial filename')
        t=time.perf_counter()
        with np.load(ar/fn,allow_pickle=False) as z: raw={k:z[k] for k in ('rgb','thermal','depth')}
        perception=rt.infer('aerial',stamps['rgb'],**raw,sensor_stamps_ns=stamps);ms=(time.perf_counter()-t)*1000
        check(not perception['motion_authorized'],'aerial authorization');air.append({'file':str(fn),'perception':perception,'load_and_perception_ms':ms});print('RAW_AERIAL_OK',fn,'candidates',perception['candidate_count'],flush=True)
    report=dict(status='RAW_PIPELINE_SHADOW_PASS',machine=platform.machine(),ort=ort.__version__,numpy=np.__version__,model_sha256=sha(model),dataset_sha256=sha(a.dataset),perception_models=info,ground=results,aerial=air,ground_timings={n:stats(np.asarray(timings)[:,j]) for j,n in enumerate(['read_and_preprocess','perception','vla','serial_sum'])},aerial_timings=stats([r['load_and_perception_ms'] for r in air]),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,train_only=True,perception_candidates_condition_vla=False,aerial_condition_vla=False,registration_validated=False,deployment_ready=False,motion_authorized=False,limitations=['Five training snapshots with isolated hidden reset; no independent accuracy.','Separate aerial replay, not paired with ground.','Both branches use the same ground sensor inputs; perception outputs do not condition pilot VLA.','No ROS, Nav2, live camera or movement.','Serial sum excludes model loading, audit comparison and reporting; small sample descriptive timings only.'])
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('RAW_PIPELINE_SHADOW_PASS',json.dumps({k:report[k] for k in ['machine','ground_timings','aerial_timings','peak_rss_mib','motion_authorized']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot-bundle',required=True);p.add_argument('--runtime',required=True);p.add_argument('--dataset',required=True);p.add_argument('--aerial',required=True);p.add_argument('--out',default='GEMSTONE_RAW_PIPELINE_REPORT.json');main(p.parse_args())
