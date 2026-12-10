#!/usr/bin/env python3
"""Read-only replay of current synchronized aerial capture; no ROS or movement."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

def pairs(candidates, boxes, radius=15.):
    if not candidates or not boxes: return {}
    t=np.array([(np.asarray(c['bbox_uv'][:2])+np.asarray(c['bbox_uv'][2:]))/2 for c in candidates],float)
    b=np.array([(np.asarray(d['xyxy'][:2])+np.asarray(d['xyxy'][2:]))/2 for d in boxes],float)
    dist=np.linalg.norm(t[:,None]-b[None,:],axis=2)
    cost=np.where(dist<radius,dist,1e6)
    i,j=linear_sum_assignment(cost)
    return {int(a):(int(k),float(dist[a,k])) for a,k in zip(i,j) if cost[a,k]<1e6}

def selftest():
    c=[{'bbox_uv':[0,0,10,10]},{'bbox_uv':[1,1,11,11]}]; b=[{'xyxy':[0,0,10,10]}]
    assert len(pairs(c,b))==1 and pairs(c,b)[0][0]==0
    assert pairs(c,[{'xyxy':[50,50,60,60]}])=={}
    assert pairs(c,[])=={}
    assert len(pairs(c,b+[{'xyxy':[1,1,11,11]}]))==2
    print('AERIAL_REPLAY_SELFTEST_OK 4')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--capture',type=Path); ap.add_argument('--delivery',type=Path); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args(); selftest()
    if a.self_test:return
    if not a.capture or not a.delivery:ap.error('--capture and --delivery required')
    from PIL import Image,ImageDraw
    from arzu_fusion_replay_v1 import associate
    sys.path.insert(0,str(a.delivery/'tools')); from edge_pipeline import OnnxVictimModel
    src=a.capture/'AERIAL_CANDIDATES_V1.json'; r=json.loads(src.read_text()); rows=r['samples']
    if r['status']!='AERIAL_CANDIDATES_COMPLETE' or not rows or len(rows)!=r['completed'] or r['motion_authorized'] is not False: raise ValueError('incomplete capture')
    path=a.delivery/'models/hava_yolo11n_640.onnx'; h=sha(path)
    if h!='2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70':raise ValueError('model hash mismatch')
    m=OnnxVictimModel(path,640,threads=4); out=[]; seen=set(); last=0
    for row in rows:
        stamps=row['stamps_ns']; stamp=stamps['rgb']
        if len(set(stamps.values()))!=1 or stamp<=last or row['skew_ms']!=0:raise ValueError('timestamp mismatch')
        last=stamp
        with np.load(a.capture/row['file'],allow_pickle=False) as n: d={k:n[k] for k in ('rgb','thermal','depth')}
        if d['rgb'].shape!=(640,640,3) or d['rgb'].dtype!=np.uint8 or d['thermal'].shape!=(640,640) or d['thermal'].dtype!=np.uint16 or d['depth'].shape!=(640,640) or d['depth'].dtype!=np.float32:raise ValueError('invalid sensor layout')
        visual=tuple(hashlib.sha256(np.ascontiguousarray(d[k]).tobytes()).hexdigest() for k in d);seen.add(visual)
        img=Image.fromarray(d['rgb']); t=time.perf_counter(); b=m(img,.10,.30); ms=(time.perf_counter()-t)*1000
        cs=row['candidates']; p=pairs(cs,b); old=associate(cs,b,.30); draw=ImageDraw.Draw(img); candidates=[]
        for j,box in enumerate(b): draw.rectangle(box['xyxy'],outline='cyan',width=2);draw.text(tuple(box['xyxy'][:2]),f'RGB {box["confidence"]:.2f}',fill='cyan')
        for i,c in enumerate(cs):
            j,dist=p.get(i,(None,None)); item=dict(c); item.update(candidate_id=f'A{i+1:02}',rgb_support=j is not None,rgb_box=b[j] if j is not None else None,center_distance_px=dist,legacy_iou_support=old['candidates'][i]['rgb_support'],motion_authorized=False,semantic_confirmed=False,registration_validated=False);candidates.append(item)
            draw.rectangle(c['bbox_uv'],outline='yellow',width=1);draw.text((c['bbox_uv'][0],max(0,c['bbox_uv'][1]-12)),item['candidate_id'],fill='yellow')
        img.save(a.capture/f'RGB_FUSION_{len(out):03d}.png')
        result=dict(stamp_ns=stamp,model_ms=ms,rgb_count=len(b),thermal_count=len(cs),paired_count=len(p),legacy_iou_count=old['supported_count'],candidates=candidates,rgb_only_boxes=[box for j,box in enumerate(b) if j not in {v[0] for v in p.values()}]);out.append(result)
        print('AERIAL_RGB_FRAME',json.dumps(result,allow_nan=False),flush=True)
    report=dict(status='AERIAL_RGB_REPLAY_COMPLETE',source_sha256=sha(src),model_sha256=h,frames=len(out),unique_sensor_triplets=len(seen),confidence=.10,nms_iou=.30,center_gate_px=15,legacy_iou_gate=.30,median_model_ms=float(np.median([v['model_ms'] for v in out])),samples=out,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['saved current-session frames, not continuous live inference','center proxy from thermal bounding box; not thermal centroid','same scene repetitions not independent accuracy test','no ground truth or map registration','IDs are per-frame order only'])
    (a.capture/'AERIAL_RGB_REPLAY.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
if __name__=='__main__': main()
