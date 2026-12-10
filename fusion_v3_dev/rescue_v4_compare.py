#!/usr/bin/env python3
"""Read-only offline comparison of V3/V4 on Arzu's 456 held-out ground images."""
import argparse, hashlib, importlib.util, json, statistics, time
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

EXPECTED = {'V3':'300f8e113818d4d0ce5b4941460fa5461ea735193494c30f2dbba8035fbbe4cb',
            'V4':'97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5'}
PAIRS = [(0.50,0.45),(0.65,0.45),(0.50,0.30)]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
    return inter/max(area(a)+area(b)-inter,1e-12)

def match(pred,gt):
    used=set()
    for d in sorted(pred,key=lambda d:-d['confidence']):
        possible=[(iou(d['xyxy'],g),i) for i,g in enumerate(gt) if i not in used]
        if possible:
            v,i=max(possible,key=lambda x:x[0])
            if v>=0.5:used.add(i)
    return len(used),len(pred)-len(used),len(gt)-len(used)

def metrics(s):
    tp,fp,fn,itp,ifp,itn,ifn=s
    p=tp/max(tp+fp,1);r=tp/max(tp+fn,1)
    return dict(tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=2*p*r/max(p+r,1e-12),image_tp=itp,image_fp=ifp,image_tn=itn,image_fn=ifn)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--v3',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    root=a.root.resolve();ds=root/'dataset_kara_v4'; models={'V3':a.v3,'V4':root/'models/v4_kara_320.onnx'}
    for k,p in models.items():
        if sha(p)!=EXPECTED[k]:raise ValueError(f'{k}: MODEL_HASH_MISMATCH {p}')
    spec=importlib.util.spec_from_file_location('arzu_v4_edge',root/'tools/edge_pipeline.py');edge=importlib.util.module_from_spec(spec);spec.loader.exec_module(edge)
    manifest={x['image']:x for x in json.loads((ds/'manifest.json').read_text())}
    items=[]
    for p in sorted((ds/'test_yeni/images').glob('*.png')):
        with Image.open(p) as img:
            w,h=img.size
        if (w,h)!=(320,240):raise ValueError(f'Unexpected image size: {p}')
        label=ds/'test_yeni/labels'/f'{p.stem}.txt'; gt=[]
        for line in label.read_text().splitlines():
            if not line.strip():continue
            c,x,y,bw,bh=map(float,line.split());assert c==0 and bw>0 and bh>0
            gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        m=manifest[f'test_yeni/images/{p.name}'];items.append((p,gt,m['world']))
    if len(items)!=456 or sum(len(x[1]) for x in items)!=330:raise ValueError('Unexpected dataset counts')
    print('DATA_OK',len(items),sum(len(x[1]) for x in items),flush=True)
    out={'status':'OFFLINE_V3_V4_COMPARE','dataset_images':len(items),'gt_boxes':330,'model_sha256':EXPECTED,'threads':2,'models':{},'motion_authorized':False,'limitations':['simulation labels derived from thermal band','no new threshold tuning','no Gemstone or live navigation inference']}
    for name,path in models.items():
        model=edge.OnnxVictimModel(path,imgsz=320,threads=2); stats=defaultdict(lambda:[0]*7); times=[]
        for i,(p,gt,world) in enumerate(items,1):
            with Image.open(p) as im: x,meta=edge.pre(im.convert('RGB'),320)
            t=time.perf_counter();raw=model.s.run(None,{model.inp.name:x})[0];times.append((time.perf_counter()-t)*1000)
            for c,u in PAIRS:
                pred=edge.boxes(raw,meta,c,u);tp,fp,fn=match(pred,gt)
                vals=[tp,fp,fn,int(bool(gt) and bool(pred)),int(not gt and bool(pred)),int(not gt and not pred),int(bool(gt) and not pred)]
                for group in ['all',world]:
                    s=stats[(f'{c:.2f}/{u:.2f}',group)]
                    for j,v in enumerate(vals):s[j]+=v
            if i%100==0:print(name,i,'/',len(items),flush=True)
        result={}
        for (pair,group),s in sorted(stats.items()):result.setdefault(pair,{})[group]=metrics(s)
        out['models'][name]={'results':result,'forward_median_ms':statistics.median(times),'forward_p95_ms':float(np.percentile(times,95))}
        print(name,json.dumps(out['models'][name],ensure_ascii=False),flush=True)
        del model
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print('V3_V4_COMPARE_COMPLETE',a.out,flush=True)

if __name__=='__main__':main()
