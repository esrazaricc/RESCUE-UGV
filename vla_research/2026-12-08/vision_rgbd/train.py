#!/usr/bin/env python3
"""Fine tune RGB perception on mixed domains. Depth is evaluated, not a motion label."""
import argparse, collections, hashlib, io, json, random, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from vision import VictimVision, CLASSES, region, seed, batch, loss_fn, evaluate

def sha(b): return hashlib.sha256(b).hexdigest()
def load(path, domain):
    splits={s:[] for s in ('train','val','test')}; depths={}; groups={}; seen=set(); skipped=[]
    with zipfile.ZipFile(path) as z:
        report=json.loads(z.read('report.json'))
        if not report['passed'] or report['action_labels_generated']: raise ValueError('REPORT')
        for r in json.loads(z.read('manifest.json')):
            s=r['split']; f=r['scene_family']; ident=r['id']; key=domain+'/'+ident
            if s not in splits or groups.setdefault(f,s)!=s: raise ValueError('SPLIT')
            if domain=='complex' and ((s=='test')!=(r['spatial_region']=='victim_03')): raise ValueError('REGION_SPLIT')
            b=z.read(r['rgb']); rgb=np.array(Image.open(io.BytesIO(b)).convert('RGB')); m=np.array(Image.open(io.BytesIO(z.read(r['mask']))).convert('L'))>0
            lab=np.load(io.BytesIO(z.read(ident+'/labels_rgb.npy')),allow_pickle=False); h=sha(rgb.tobytes())
            if rgb.shape!=(240,320,3) or m.shape!=(240,320) or lab.shape!=rgb.shape or h in seen or sha(b)!=r['rgb_sha256'] or not np.array_equal(m,lab[:,:,2]==10) or int(m.sum())!=r['visible_pixels'] or r['action_label'] is not None: raise ValueError('INTEGRITY '+key)
            seen.add(h)
            if domain=='complex':
                d=np.load(io.BytesIO(z.read(r['depth'])),allow_pickle=False); valid=np.isfinite(d)&(d>0)
                family,view=ident.split('/'); st=json.loads(z.read(family+'/capture_status.json'))['buffer_stamps'][view]
                if d.shape!=m.shape or any(r['stamp_ns'] not in st[k] for k in ('rgb','seg','depth')) or int((valid&m).sum())!=r['victim_depth_valid_pixels']: raise ValueError('DEPTH_SYNC '+key)
                depths[key]=d
            if 0<m.sum()<20:
                if r['region']!='uncertain': raise ValueError('SMALL_MASK')
                skipped.append(key); continue
            if region(m)!=r['region']: raise ValueError('REGION '+key)
            splits[s].append((key,rgb,m,CLASSES.index(r['region'])))
    if any(not x for x in splits.values()): raise ValueError('EMPTY_SPLIT')
    return splits,depths,seen,skipped

def checkpoint(path,dev):
    with zipfile.ZipFile(path) as z: ck=torch.load(io.BytesIO(z.read('victim_vision.pt')),map_location=dev,weights_only=True)
    if tuple(ck['classes'])!=CLASSES or ck['schema']!='RESCUE_VICTIM_VISION_V1': raise ValueError('CHECKPOINT_SCHEMA')
    m=VictimVision().to(dev);m.load_state_dict(ck['model']);return m

def summary(cm):
    rec=np.diag(cm)/cm.sum(1).clip(1);pre=np.diag(cm)/cm.sum(0).clip(1);f=2*rec*pre/(rec+pre).clip(1e-12)
    tp=int(cm[1:,1:].sum());fn=int(cm[1:,0].sum());fp=int(cm[0,1:].sum());tn=int(cm[0,0]);return dict(n=int(cm.sum()),accuracy=float(np.trace(cm)/cm.sum()),macro_f1=float(f.mean()),balanced_accuracy=float(rec.mean()),confusion=cm.tolist(),visibility=dict(tp=tp,fn=fn,fp=fp,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),specificity=tn/max(1,tn+fp)))

def mask_region(m, minpix):
    yy,xx=np.where(m)
    if len(xx)<minpix:return 0
    return 1 if xx.mean()<m.shape[1]/3 else 3 if xx.mean()>=2*m.shape[1]/3 else 2

@torch.inference_mode()
def predictions(model,rows,dev):
    model.eval();out=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,_,_=batch(rr,dev);l,c=model(x)
        for row,p,s in zip(rr,l.sigmoid().cpu().numpy()[:,0],c.softmax(-1).cpu().numpy()):out.append((row,p,s))
    return out

def measure(preds,threshold,minpix,depths,overlays=None):
    cm=np.zeros((4,4),int); head=np.zeros_like(cm);ious=[]; ranges=[]; range_targets=0; rec=[]; tp=fp=fn=0
    for (ident,rgb,gt,target),p,s in preds:
        m=p>=threshold; k=mask_region(m,minpix)
        if k==0:m=np.zeros_like(m)
        cm[target,k]+=1;head[target,int(s.argmax())]+=1
        inter=int((gt&m).sum()); union=int((gt|m).sum());iou=inter/union if union else 1.
        tp+=inter;fp+=int((~gt&m).sum());fn+=int((gt&~m).sum())
        if target:ious.append(iou)
        r=dict(id=ident,target=CLASSES[target],pred=CLASSES[k],head_pred=CLASSES[int(s.argmax())],mask_iou=iou,mask_pixels=int(m.sum()),region_scores=dict(zip(CLASSES,map(float,s))))
        if ident in depths:
            d=depths[ident];v=np.isfinite(d)&(d>0);g=d[gt&v];q=d[m&v]
            if len(g)>=20:
                range_targets+=1; r['teacher_depth_m']=float(np.median(g))
                if len(q)>=20:
                    r['predicted_depth_m']=float(np.median(q));r['absolute_error_m']=abs(r['teacher_depth_m']-r['predicted_depth_m']);ranges.append(r['absolute_error_m'])
        rec.append(r)
        if overlays is not None:
            canvas=Image.new('RGB',(640,265),'white');a=rgb.copy();b=rgb.copy();a[gt]=(.5*a[gt]+.5*np.array([255,0,0])).astype(np.uint8);b[m]=(.5*b[m]+.5*np.array([0,255,0])).astype(np.uint8);canvas.paste(Image.fromarray(a),(0,0));canvas.paste(Image.fromarray(b),(320,0));dr=ImageDraw.Draw(canvas);dr.text((4,244),'GT '+CLASSES[target],fill='black');dr.text((324,244),'Pred '+CLASSES[k],fill='black');canvas.save(overlays/(ident.replace('/','_')+'.png'))
    return dict(mask_region=summary(cm),classifier=summary(head),positive_mask_mean_iou=float(np.mean(ious)) if ious else 0.,pixel_precision=tp/max(1,tp+fp),pixel_recall=tp/max(1,tp+fn),depth=dict(eligible_positive_frames=range_targets,estimated_frames=len(ranges),coverage=len(ranges)/max(1,range_targets),mae_m=float(np.mean(ranges)) if ranges else None,median_abs_error_m=float(np.median(ranges)) if ranges else None),predictions=rec)

def calibrate(preds,depths):
    choices=[]
    for t in (.4,.5,.6,.7,.8):
        for n in (20,50,100):
            m=measure(preds,t,n,depths);v=m['mask_region']['visibility'];score=(m['mask_region']['balanced_accuracy']+m['positive_mask_mean_iou']+v['specificity'])/3
            choices.append((score,t,n))
    return max(choices)

def main():
    p=argparse.ArgumentParser();p.add_argument('--simple',type=Path,required=True);p.add_argument('--complex',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda',choices=['cpu','cuda']);p.add_argument('--epochs',type=int,default=50);p.add_argument('--smoke',action='store_true');a=p.parse_args();torch.set_num_threads(4);seed(20261208);dev=torch.device(a.device)
    if not 1<=a.epochs<=200:raise ValueError('EPOCHS')
    old,_,h1,sk1=load(a.simple,'simple');new,depth,h2,sk2=load(a.complex,'complex');assert not h1&h2,'CROSS_DOMAIN_DUPLICATE'
    tr=old['train']+new['train']; val=old['val']+new['val']; print('DATA_PASS',len(tr),len(val),len(old['test']),len(new['test']),'SKIPPED',sk1+sk2,flush=True)
    m=checkpoint(a.prior,dev); counts=torch.tensor([sum(r[3]==i for r in tr) for i in range(4)],device=dev,dtype=torch.float32);w=counts.sum()/(4*counts);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001)
    if a.smoke:
        m.train();x,y,c=batch(new['train'][:4],dev,True);lm,lc=m(x);loss=loss_fn(lm,lc,y,c,w);loss.backward();opt.step();assert torch.isfinite(loss);q=predictions(m,new['val'][:4],dev);print('SMOKE_PASS',measure(q,.5,20,depth)['depth']);return
    a.out.mkdir(parents=True,exist_ok=False);history=[];best=-1.;t0=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        m.train();order=list(tr);random.shuffle(order);ls=[]
        for i in range(0,len(order),8):
            x,y,c=batch(order[i:i+8],dev,True);opt.zero_grad(set_to_none=True);lm,lc=m(x);loss=loss_fn(lm,lc,y,c,w)
            if not torch.isfinite(loss):raise RuntimeError('LOSS')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();ls.append(float(loss.detach()))
        # Equal weighting of validation domains; no test use for selection.
        v=[measure(predictions(m,r,dev),.5,20,depth) for r in (old['val'],new['val'])];score=float(np.mean([(x['mask_region']['balanced_accuracy']+x['positive_mask_mean_iou'])/2 for x in v]));history.append(dict(epoch=epoch,loss=float(np.mean(ls)),val_score=score))
        if score>best:
            best=score;torch.save(dict(schema='RESCUE_VICTIM_VISION_V1',classes=CLASSES,model={k:t.detach().cpu() for k,t in m.state_dict().items()},input_size=[240,320],normalization='rgb / 127.5 - 1',epoch=epoch,not_for_navigation=True),a.out/'victim_vision.pt')
        print('EPOCH',epoch,'LOSS',round(history[-1]['loss'],4),'VAL',round(score,4),flush=True)
    ck=torch.load(a.out/'victim_vision.pt',map_location=dev,weights_only=True);m.load_state_dict(ck['model']);_,t,n=calibrate(predictions(m,val,dev),depth);prior=checkpoint(a.prior,dev);_,bt,bn=calibrate(predictions(prior,val,dev),depth)
    report=dict(training_count=len(tr),validation_count=len(val),skipped=sk1+sk2,device=str(dev),best_epoch=ck['epoch'],history=history,threshold=t,min_pixels=n,baseline_threshold=bt,baseline_min_pixels=bn,source_sha256={k:sha(p.read_bytes()) for k,p in [('simple',a.simple),('complex',a.complex),('prior',a.prior)]},independent_world_test=False,action_labels_used=False,not_for_navigation=True,depth_is_mask_median_not_clearance=True,results={})
    for domain,dset in [('simple',old),('complex',new)]:
        ov=a.out/(domain+'_overlays');ov.mkdir();results={}
        for name,mod,th,nn in [('baseline',prior,bt,bn),('finetuned',m,t,n)]:
            results[name]=measure(predictions(mod,dset['test'],dev),th,nn,depth,ov if name=='finetuned' else None)
            print('TEST',domain,name,json.dumps({k:v for k,v in results[name].items() if k!='predictions'}),flush=True)
        report['results'][domain]=results
    report['seconds']=time.perf_counter()-t0;(a.out/'VISION_RGBD_RAPOR.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print('RGBD_TRAIN_COMPLETE NO_MOTION',flush=True)
if __name__=='__main__':main()
