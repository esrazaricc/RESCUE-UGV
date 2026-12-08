"""Read-only offline detector comparison. No ROS or motion interfaces."""
import argparse, hashlib, json, zipfile, time
from pathlib import Path
import numpy as np
import cv2

THRESHOLDS=(.10,.15,.22,.30,.40,.50,.65,.75,.85)

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); inter=x*y
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union else 0.

def ratio(a,b): return a/b if b else None

def metrics(rows,threshold):
    tp=fp=tn=fn=localized=region_correct=0
    for r in rows:
        b=next((b for b in r['boxes'] if b['conf']>=threshold),None)
        positive=r['target']!='none'; pred=b is not None
        tp+=positive and pred; fp+=not positive and pred; fn+=positive and not pred; tn+=not positive and not pred
        localized+=bool(positive and pred and iou(b['xyxy'],r['bbox'])>=.5)
        region_correct+=r['target']==('none' if not pred else region(b['xyxy'],r['width']))
    p=ratio(tp,tp+fp); rec=ratio(tp,tp+fn)
    return dict(n=len(rows),tp=tp,fp=fp,tn=tn,fn=fn,precision=p,recall=rec,visibility_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,specificity=ratio(tn,tn+fp),top_box_iou50_hits=localized,top_box_iou50_recall=ratio(localized,tp+fn),region_accuracy=ratio(region_correct,len(rows)))

def region(b,w):
    x=(b[0]+b[2])/(2*w)
    return 'left' if x<1/3 else 'right' if x>=2/3 else 'center'

def choose(rows):
    # Fixed validation-only objective; localization recall and specificity weighted equally.
    vals=[dict(threshold=t,**metrics(rows,t)) for t in THRESHOLDS]
    if not rows or any(v['top_box_iou50_recall'] is None or v['specificity'] is None for v in vals): raise ValueError('VALIDATION_NEEDS_POSITIVE_AND_NEGATIVE')
    best=max(vals,key=lambda v:((v['top_box_iou50_recall']+v['specificity'])/2,v['specificity'],v['threshold']))
    return best['threshold'],vals

def decode(data):
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if im is None: raise ValueError('BAD_RGB')
    return im

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--vision-report',type=Path,required=True);p.add_argument('--live-evidence',type=Path);p.add_argument('--weights',type=Path,default=Path(__file__).with_name('arzu_best.pt'));p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='0');p.add_argument('--class-id',type=int);a=p.parse_args()
    from ultralytics import YOLO
    model=YOLO(str(a.weights)); names={int(k):str(v) for k,v in (model.names.items() if isinstance(model.names,dict) else enumerate(model.names))};print('MODEL_CLASSES',names,flush=True)
    if a.class_id is not None: ids=[a.class_id]; assert a.class_id in names
    else:
        ids=[k for k,v in names.items() if v.lower().strip() in {'person','human','victim','kazazede','insan','casualty'}]
        if not ids: raise ValueError('UNKNOWN_CLASS_MAPPING: use --class-id only after checking MODEL_CLASSES')
    def infer(im):
        res=model.predict(im,device=a.device,imgsz=640,conf=.05,classes=ids,verbose=False,max_det=30)[0]
        return sorted([dict(xyxy=[float(x) for x in b],conf=float(c),class_id=int(k)) for b,c,k in zip(res.boxes.xyxy.cpu().tolist(),res.boxes.conf.cpu().tolist(),res.boxes.cls.cpu().tolist())],key=lambda b:-b['conf'])
    a.out.mkdir(parents=True,exist_ok=True); rows=[]
    with zipfile.ZipFile(a.data) as z:
        manifest=json.loads(z.read('manifest.json'))
        for r in manifest:
            if r['split'] not in ('val','validation','test') or r['region'] not in ('none','left','center','right'): continue
            raw=z.read(r['rgb']); assert hashlib.sha256(raw).hexdigest()==r['rgb_sha256']; im=decode(raw)
            row=dict(id=r['id'],split='val' if r['split'] in ('val','validation') else 'test',family=r['scene_family'],target=r['region'],bbox=r['bbox'],width=im.shape[1],boxes=infer(im));rows.append(row)
            print('FRAME',row['id'],row['target'],len(row['boxes']),flush=True)
    val=[r for r in rows if r['split']=='val']; test=[r for r in rows if r['split']=='test']; assert len(val)==16 and len(test)==32
    assert not ({r['family'] for r in val}&{r['family'] for r in test})
    threshold,sweep=choose(val)
    with zipfile.ZipFile(a.vision_report) as z:
        prior=json.loads(z.read('VISION_RGBD_RAPOR.json'))
    assert prior['source_sha256']['complex']==hashlib.sha256(a.data.read_bytes()).hexdigest(), 'DATASET_HASH_MISMATCH'
    base=prior['results']['complex']['finetuned']; live=None
    if a.live_evidence:
        with zipfile.ZipFile(a.live_evidence) as z: im=decode(z.read('rgb.png'))
        boxes=infer(im);live=dict(boxes=boxes,above_threshold=[b for b in boxes if b['conf']>=threshold],ground_truth=None)
        for b in live['above_threshold']:
            x1,y1,x2,y2=map(int,b['xyxy']);cv2.rectangle(im,(x1,y1),(x2,y2),(0,220,0),2);cv2.putText(im,f"{b['conf']:.2f}",(x1,max(12,y1)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),1)
        cv2.imwrite(str(a.out/'live_snapshot_boxes.png'),im)
    report=dict(model_names=names,selected_classes=ids,weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),dataset_sha256=prior['source_sha256']['complex'],threshold_selected_on='validation only',threshold=threshold,validation_sweep=sweep,test=metrics(test,threshold),vision_v2_reference=dict(mask_region=base['mask_region'],classifier=base['classifier']),predictions=rows,live_snapshot=live,independent_world_test=False,arzu_training_overlap_unknown=True,not_for_navigation=True,movement_command_sent=False)
    (a.out/'PERCEPTION_RAPOR.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('VALIDATION_THRESHOLD',threshold);print('TEST',json.dumps(report['test']));print('PERCEPTION_BENCHMARK_COMPLETE NO_MOTION',flush=True)
if __name__=='__main__': main()
