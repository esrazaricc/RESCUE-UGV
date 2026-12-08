"""ARM64 CPU replay benchmark. No sensors, networking or robot motion."""
import hashlib, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from edge_test import pre, boxes
from policy import Policy, PROMPT, state, ACTIONS, INTENTS

def iou(a,b):
    a,b=np.asarray(a),np.asarray(b)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1e-9,np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-inter))

def metrics(rows):
    tp=sum(r['semantic_visible'] and bool(r['boxes']) for r in rows)
    tn=sum(not r['semantic_visible'] and not r['boxes'] for r in rows)
    fp=sum(not r['semantic_visible'] and bool(r['boxes']) for r in rows)
    fn=sum(r['semantic_visible'] and not r['boxes'] for r in rows)
    div=lambda a,b: a/b if b else None
    return dict(n=len(rows),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=div(tp+tn,len(rows)),precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),top_box_iou50_recall=div(sum(r['top_box_iou'] is not None and r['top_box_iou']>=.5 for r in rows),tp+fn))

def main():
    if platform.machine()!='aarch64': raise SystemExit('Run on Gemstone ARM64, not local WSL.')
    import onnxruntime as ort
    from PIL import Image
    manifest=json.loads((HERE/'manifest.json').read_text())
    for r in manifest:
        if hashlib.sha256((HERE/'samples'/r['file']).read_bytes()).hexdigest()!=r['sha256']: raise ValueError('IMAGE_HASH_MISMATCH '+r['file'])
    model=ROOT/'arzu_best.onnx'; policy=Policy(ROOT/'policy.npz')
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(model),sess_options=opt,providers=['CPUExecutionProvider']);inp=session.get_inputs()[0]
    if inp.shape!=[1,3,320,320]: raise ValueError(str(inp.shape))
    for _ in range(3):session.run(None,{inp.name:np.zeros((1,3,320,320),np.float32)})
    intent,lang=policy.intent(PROMPT); rows=[]
    for r in manifest:
        im=Image.open(HERE/'samples'/r['file']).convert('RGB');times=[]
        for _ in range(3):
            t=time.perf_counter();x,meta=pre(im);raw=session.run(None,{inp.name:x})[0];b=boxes(raw,meta,.65);times.append((time.perf_counter()-t)*1000)
        t=time.perf_counter();sc=policy.scores(lang,state(conf=b[0]['confidence'] if b else 0,track=int(bool(b))));act=ACTIONS[int(sc.argmax())] if intent not in ('STOP','UNSUPPORTED') else 'STOP';policy_ms=(time.perf_counter()-t)*1000
        row={**r,'boxes':b,'top_box_iou':iou(b[0]['xyxy'],r['bbox']) if b and r.get('bbox') else None,'latency_ms':times,'policy_ms':policy_ms,'proposal_only':act};rows.append(row)
        print(f"{len(rows)}/{len(manifest)} {r['file']} boxes={len(b)} median_ms={np.median(times):.2f} proposal={act}",flush=True)
    labeled=[r for r in rows if r['group']=='semantic_test'];review=[r for r in rows if r['group']=='v4_review'];ms=[v for r in labeled for v in r['latency_ms']]
    report={'machine':platform.machine(),'providers':session.get_providers(),'onnxruntime':ort.__version__,'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'policy_sha256':hashlib.sha256((ROOT/'policy.npz').read_bytes()).hexdigest(),'confidence_threshold':.65,'threads':2,'runs_per_image':3,'prompt':PROMPT,'intent':intent,'no_motion':True,'semantic_test_metrics':metrics(labeled),'v4_review_count':len(review),'v4_review_with_boxes':sum(bool(r['boxes']) for r in review),'median_pipeline_ms':float(np.median(ms)),'p95_pipeline_ms':float(np.percentile(ms,95)),'approx_pipeline_fps':float(1000/np.median(ms)),'median_policy_ms':float(np.median([r['policy_ms'] for r in labeled])),'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'limitations':['Reused held-out region of same Gazebo world, not independent final test.','Four images overlap pilot.','V4 review images have no verified semantic labels; excluded from metrics.','Static input replay; no physical camera, depth fusion, robot control or TIDL.','Policy trained on synthetic abstract states.'],'samples':rows}
    dest=HERE/'EDGE_FULL_RAPOR.json';dest.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False));print('EDGE_FULL_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='samples'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
