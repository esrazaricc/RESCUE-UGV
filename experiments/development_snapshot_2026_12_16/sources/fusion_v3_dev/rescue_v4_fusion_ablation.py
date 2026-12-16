#!/usr/bin/env python3
"""Fixed-threshold replay: RGB vs same-band thermal vs unchanged Fusion V3. No ROS/motion."""
import argparse, hashlib, importlib.util, json, time, statistics
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from PIL import Image
from rescue_v4_compare import EXPECTED, sha, match, metrics
from fusion_v3 import evidence_v3

PASS='RGB_THERMAL_DEPTH_CANDIDATE'
PAIRS=[(.50,.45),(.65,.45)]

def sensor(p,depth=False):
    with Image.open(p) as im: a=np.asarray(im)
    if a.shape!=(240,320) or a.dtype.kind not in 'ui' or a.min()<0 or a.max()>65535: raise ValueError(f'bad sensor {p}: {a.shape} {a.dtype}')
    a=a.astype(np.uint16)
    if not depth:return a
    d=a.astype(np.float32)/np.float32(1000); d[a==0]=np.nan
    return d

def variants(pred,th,depth):
    ev=evidence_v3(depth,th,pred)
    t=[]; f=[]
    if len(ev['candidates'])!=len(pred):raise ValueError('unexpected invalid box')
    for p,r in zip(pred,ev['candidates']):
        if r['warm_pixels_in_box']>=12 and r['warm_box_fraction']>=.03:t.append(p)
        if r['status']==PASS:f.append(p)
    return {'RGB':pred,'RGB_THERMAL':t,'FUSION_V3':f},ev

def selftest():
    p=[{'xyxy':[10,10,30,30],'confidence':.9}]; t=np.full((240,320),29000,np.uint16);d=np.ones((240,320),np.float32)
    v,_=variants(p,t,d);assert [len(v[k]) for k in v]==[1,0,0]
    t[10:30,10:30]=30500;v,_=variants(p,t,d);assert [len(v[k]) for k in v]==[1,1,1]
    d[:]=np.nan;v,_=variants(p,t,d);assert [len(v[k]) for k in v]==[1,1,0]
    assert match(p,[[10,10,30,30]])==(1,0,0)
    print('FUSION_ABLATION_SELFTEST_OK 4',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--v3',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--audit-only',action='store_true');a=ap.parse_args();selftest()
    root=a.root.resolve(); ds=root/'dataset_kara_v4'; sp=ds/'test_yeni'; manifest={m['image']:m for m in json.loads((ds/'manifest.json').read_text())};items=[]
    for p in sorted((sp/'images').glob('*.png')):
        m=manifest[f'test_yeni/images/{p.name}']; stamps=m['sensor_stamps_s']
        if set(stamps)!= {'rgb','thermal','depth'} or len(set(stamps.values()))!=1:raise ValueError(f'stamp mismatch {p}')
        with Image.open(p) as im:
            if im.size!=(320,240):raise ValueError(f'bad rgb size {p}')
        gt=[]
        for line in (sp/'labels'/f'{p.stem}.txt').read_text().splitlines():
            if line.strip():
                c,x,y,w,h=map(float,line.split());assert c==0 and w>0 and h>0
                gt.append([(x-w/2)*320,(y-h/2)*240,(x+w/2)*320,(y+h/2)*240])
        thp=sp/'thermal'/p.name;dp=sp/'depth'/p.name
        sensor(thp);sensor(dp,True)
        items.append((p,gt,m['world'],thp,dp))
    if len(items)!=456 or sum(len(x[1]) for x in items)!=330:raise ValueError('dataset counts')
    print('SENSOR_DATA_OK',len(items),sum(len(x[1]) for x in items),'exact manifest stamps; depth mm to m; thermal centikelvin',flush=True)
    if a.audit_only:return
    models={'V3':a.v3,'V4':root/'models/v4_kara_320.onnx'}
    for k,p in models.items():
        if sha(p)!=EXPECTED[k]:raise ValueError(f'{k} hash mismatch')
    spec=importlib.util.spec_from_file_location('arzu_v4_edge',root/'tools/edge_pipeline.py');edge=importlib.util.module_from_spec(spec);spec.loader.exec_module(edge)
    out={'status':'FUSION_ABLATION_COMPLETE','dataset_images':456,'gt_boxes':330,'model_sha256':EXPECTED,'fusion_sha256':sha(Path(__file__).with_name('fusion_v3.py')),'motion_authorized':False,'registration_validated':False,'models':{},'limitations':['fixed development thresholds, no tuning on test','labels thermal-derived: possible circularity','manifest exact stamps not proof of geometric registration','re-match surviving boxes independently at IoU>=0.5; image metrics mean any prediction, not necessarily correct location','local CPU only']}
    expected={'V3':{'.50':(206,148,124),'.65':(189,101,141)},'V4':{'.50':(219,82,111),'.65':(193,45,137)}}
    for name,path in models.items():
        model=edge.OnnxVictimModel(path,imgsz=320,threads=2);stats=defaultdict(lambda:[0]*7); correctly_localized=Counter();times=defaultdict(list); statuses=defaultdict(Counter)
        for i,(p,gt,world,thp,dp) in enumerate(items,1):
            th=sensor(thp);depth=sensor(dp,True)
            with Image.open(p) as im:x,meta=edge.pre(im.convert('RGB'),320)
            raw=model.s.run(None,{model.inp.name:x})[0]
            for c,u in PAIRS:
                pair=f'{c:.2f}/{u:.2f}';pred=edge.boxes(raw,meta,c,u);start=time.perf_counter();modes,ev=variants(pred,th,depth);times[pair].append((time.perf_counter()-start)*1000)
                statuses[pair].update(r['status'] for r in ev['candidates'])
                for mode,boxes in modes.items():
                    tp,fp,fn=match(boxes,gt);vals=[tp,fp,fn,int(bool(gt) and bool(boxes)),int(not gt and bool(boxes)),int(not gt and not boxes),int(bool(gt) and not boxes)]
                    for group in ('all',world):
                        key=(pair,group,mode);s=stats[key]
                        for j,v in enumerate(vals):s[j]+=v
                        correctly_localized[key]+=int(tp>0)
            if i%100==0:print(name,i,'/',len(items),flush=True)
        result={}
        for (pair,group,mode),s in sorted(stats.items()):
            r=metrics(s);r['images_with_iou_matched_detection']=correctly_localized[(pair,group,mode)];result.setdefault(pair,{}).setdefault(group,{})[mode]=r
        for c,u in PAIRS:
            pair=f'{c:.2f}/{u:.2f}';r=result[pair]['all']['RGB'];assert tuple(r[k] for k in ('tp','fp','fn'))==expected[name][f'{c:.2f}'[1:]],'RGB_BASELINE_MISMATCH'
            for group,modes in result[pair].items():
                base=modes['RGB']
                for m,r in modes.items():
                    r['delta_tp_vs_rgb']=r['tp']-base['tp'];r['fp_removed_vs_rgb']=base['fp']-r['fp'];r['delta_images_with_iou_match']=r['images_with_iou_matched_detection']-base['images_with_iou_matched_detection']
        out['models'][name]={'results':result,'fusion_median_ms':{k:statistics.median(v) for k,v in times.items()},'candidate_statuses':{k:dict(v) for k,v in statuses.items()}}
        print(name,json.dumps(out['models'][name],ensure_ascii=False),flush=True);del model
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print('FUSION_ABLATION_COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
