import hashlib, json, time, zipfile, io, platform
from pathlib import Path
import numpy as np
from fusion_v3 import evidence_v3
HERE=Path(__file__).resolve().parent

def metrics(rows,key):
    tp=sum(r['expected_visible'] and r[key] for r in rows); tn=sum(not r['expected_visible'] and not r[key] for r in rows)
    fp=sum(not r['expected_visible'] and r[key] for r in rows); fn=sum(r['expected_visible'] and not r[key] for r in rows)
    div=lambda a,b:a/b if b else None
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,accuracy=div(tp+tn,len(rows)),precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn))

def synthetic():
    depth=np.ones((240,320),np.float32); thermal=np.full((240,320),29315,np.uint16); thermal[40:80,40:80]=30840
    boxes=[dict(xyxy=[40,40,80,80],confidence=.9)]
    tests=[]
    def check(name,d,t,b,expected):
        r=evidence_v3(d,t,b); got=r['status']=='RGB_THERMAL_DEPTH_CANDIDATE'
        assert got==expected and r['motion_authorized'] is False and r['registration_validated'] is False,name
        tests.append(dict(name=name,expected=expected,actual=got,passed=True))
    ramp=depth.copy(); ramp[40:80,40:80]=np.tile(np.linspace(.8,1.6,40,dtype=np.float32),(40,1));check('smooth_long_surface',ramp,thermal,boxes,True)
    checker=depth.copy();checker[40:80,40:80]=1+np.indices((40,40)).sum(0)%2;check('checkerboard_discontinuity',checker,thermal,boxes,False)
    missing=depth.copy();missing[40:80,40:80]=np.nan;check('missing_depth',missing,thermal,boxes,False)
    check('cold_region',depth,np.full_like(thermal,29315),boxes,False)
    check('no_rgb_candidate',depth,thermal,[],False)
    # Document known limitation: coherent warm non-human object may pass.
    check('smooth_warm_nonhuman_proxy_known_limitation',depth,thermal,boxes,True)
    return tests

def main():
    src=json.loads((HERE/'SEVDE_15_RAPOR.json').read_text()); rows=[]
    with zipfile.ZipFile(HERE/'RESCUE_SEVDE_15_TEST.zip') as z:
        for s in src['samples']:
            raw=z.read('sevde_15/samples/'+s['file']); assert hashlib.sha256(raw).hexdigest()==s['sha256'],s['file']
            stamps=s['stamps_ns']; assert set(stamps)=={'rgb','depth','thermal'} and all(type(t)==int and t>0 for t in stamps.values()) and max(stamps.values())-min(stamps.values())<=20_000_000
            with np.load(io.BytesIO(raw),allow_pickle=False) as a: d=a['derinlik']; th=a['termal']
            start=time.perf_counter(); ev=evidence_v3(d,th,s['boxes']); ms=(time.perf_counter()-start)*1000
            row=dict(file=s['file'],sha256=s['sha256'],expected_visible=s['expected_visible'],old_candidate=s['fusion_candidate'],new_candidate=ev['status']=='RGB_THERMAL_DEPTH_CANDIDATE',evidence=ev,local_fusion_ms=ms)
            rows.append(row);print(row['file'],row['old_candidate'],row['new_candidate'],ev['status'])
    report=dict(count=len(rows),machine=platform.machine(),source_model_sha256=src['model_sha256'],cached_yolo_boxes=True,motion_authorized=False,registration_validated=False,old_metrics=metrics(rows,'old_candidate'),new_metrics=metrics(rows,'new_candidate'),synthetic_checks=synthetic(),limitations=['development replay on same 15 selected views; not independent test','one negative view; thermal proxy not independent RGB ground truth','no new YOLO inference; cached Gemstone boxes','candidate evidence only, no validated localization, no motion','local continuity can accept unrelated smooth warm surfaces; no connected component or semantic proof','latency measured on current host, not Gemstone'],samples=rows)
    (HERE/'FUSION_V3_DEV_RAPOR.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print('FUSION_V3_DEV_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='samples'}))
if __name__=='__main__': main()
