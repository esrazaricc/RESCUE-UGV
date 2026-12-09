#!/usr/bin/env python3
"""Offline RGB/thermal/depth candidate integration; no ROS or motion interface."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def iou(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid box')
    aa=np.maximum(0,a[2:]-a[:2]).prod(); bb=np.maximum(0,b[2:]-b[:2]).prod()
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(aa+bb-inter,1e-12))


def associate(candidates,boxes,threshold=.30):
    # Thermal boxes use inclusive integer maxima; RGB boxes are continuous xyxy.
    edges=[]
    for i,c in enumerate(candidates):
        x,y,X,Y=c['bbox_uv']; t=[x,y,X+1,Y+1]
        for j,b in enumerate(boxes):
            overlap=iou(t,b['xyxy'])
            if overlap>=threshold: edges.append((overlap,i,j))
    matched={}; used=set()
    for overlap,i,j in sorted(edges,key=lambda e:(-e[0],e[1],e[2])):
        if i not in matched and j not in used:
            matched[i]=(j,overlap); used.add(j)
    out=[]
    for i,c in enumerate(candidates):
        item=dict(c); item.update(thermal_candidate_index=i,semantic_confirmed=False,motion_authorized=False,registration_validated=False)
        if i in matched:
            j,overlap=matched[i]
            item.update(rgb_support=True,rgb_box_index=j,rgb_box=boxes[j],bbox_iou=overlap,priority_group='RGB_THERMAL_DEPTH_SUPPORTED')
        else: item.update(rgb_support=False,rgb_box_index=None,rgb_box=None,bbox_iou=None,priority_group='THERMAL_DEPTH_ONLY')
        out.append(item)
    return {'candidates':out,'rgb_only_boxes':[b for j,b in enumerate(boxes) if j not in used], 'supported_count':len(matched),'thermal_count':len(candidates),'rgb_count':len(boxes),'motion_authorized':False}


def selftest():
    c=[{'bbox_uv':[0,0,9,9]},{'bbox_uv':[0,0,9,9]}]; b=[{'xyxy':[0,0,10,10],'confidence':.9}]
    r=associate(c,b); assert r['supported_count']==1 and len(r['candidates'])==2
    assert r['candidates'][1]['priority_group']=='THERMAL_DEPTH_ONLY'
    assert associate(c,[])['supported_count']==0 and len(associate(c,[])['candidates'])==2
    assert len(associate([],b)['rgb_only_boxes'])==1
    assert iou([0,0,10,10],[20,20,30,30])==0
    assert associate(c,[{'xyxy':[100,100,110,110],'confidence':.9}])['supported_count']==0
    print('ARZU_FUSION_SELFTEST_PASS 5')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--capture',type=Path);p.add_argument('--delivery',type=Path);p.add_argument('--v2',type=Path,default=Path('arzu_v2.onnx'));p.add_argument('--out',type=Path,default=Path('ARZU_FUSION_REPLAY_V1.json'));a=p.parse_args()
    if a.self_test: selftest();return
    if a.capture is None or a.delivery is None: p.error('--capture and --delivery required')
    from PIL import Image
    from fusion_v3 import evidence_v3
    sys.path.insert(0,str(a.delivery/'tools'));from edge_pipeline import OnnxVictimModel
    g=a.capture/'ground'; ar=a.capture/'aerial'; join=json.loads((a.capture/'VLA_CAPTURE_V1.json').read_text()); sources={'ground':g/'LIVE_MULTIMODAL_V2.json','aerial':ar/'AERIAL_CANDIDATES_V1.json','safety':a.capture/'safety.json'}
    for k,v in sources.items():
        if sha(v)!=join['source_sha256'][k]: raise ValueError('source hash mismatch '+k)
    paths={'v2':a.v2,'v3':a.delivery/'models/v3_kara_320.onnx','aerial':a.delivery/'models/hava_yolo11n_640.onnx'}
    expected={'v2':'2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811','v3':'300f8e113818d4d0ce5b4941460fa5461ea735193494c30f2dbba8035fbbe4cb','aerial':'2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70'}
    hashes={k:sha(v) for k,v in paths.items()}
    if hashes!=expected: raise ValueError('model hash mismatch '+str(hashes))
    models={k:OnnxVictimModel(v,640 if k=='aerial' else 320,threads=4) for k,v in paths.items()}
    results=[];seen=set()
    for row in join['samples']:
        with np.load(g/row['ground_file'],allow_pickle=False) as d: ground={k:d[k] for k in ('rgb','thermal','depth')}
        with np.load(ar/row['aerial_file'],allow_pickle=False) as d: aerial={k:d[k] for k in ('rgb','thermal','depth')}
        visual=tuple(hashlib.sha256(np.ascontiguousarray(d[k]).tobytes()).hexdigest() for d in (ground,aerial) for k in ('rgb','thermal','depth'))
        if visual in seen: continue
        seen.add(visual); img=Image.fromarray(ground['rgb']); configs={}
        for key,model,conf in [('v2_065','v2',.65),('v3_065','v3',.65),('v3_050','v3',.50)]:
            boxes=models[model](img,conf,.45); configs[key]={'confidence_threshold':conf,'nms_threshold':.45,'boxes':boxes,'fusion':evidence_v3(ground['depth'],ground['thermal'],boxes)}
        ab=models['aerial'](Image.fromarray(aerial['rgb']),.10,.30)
        assoc=associate(row['aerial_candidates'],ab)
        item={'aerial_stamp_ns':row['aerial_stamp_ns'],'ground_file':row['ground_file'],'aerial_file':row['aerial_file'],'ground':configs,'aerial':assoc,'safety_status':row['safety_status'],'expert_action_label':None,'motion_authorized':False}
        results.append(item)
        print('ARZU_FUSION_FRAME',json.dumps({'ground':{k:v['fusion']['status'] for k,v in configs.items()},'aerial_supported':assoc['supported_count'],'aerial_total':assoc['thermal_count'],'aerial_ious':[x['bbox_iou'] for x in assoc['candidates']],'rgb_only':len(assoc['rgb_only_boxes'])}),flush=True)
    if not results: raise ValueError('no matched samples')
    report={'status':'ARZU_FUSION_REPLAY_COMPLETE','matched_rows':len(join['samples']),'unique_visual_inputs':len(results),'model_sha256':hashes,'source_sha256':join['source_sha256'],'samples':results,'registration_validated':False,'localization_validated':False,'motion_authorized':False,'limitations':['offline stationary development replay; not an accuracy benchmark','visual duplicates excluded, not independent scenes','greedy one-to-one bbox IoU >= 0.30 is experimental; no registration proof','thermal hypotheses retained and RGB-only boxes separate; no semantic confirmation','no new tracking, navigation, safety authorization or training labels']}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False));print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)

if __name__=='__main__': main()
