#!/usr/bin/env python3
"""Read-only, same-frame fusion of geometry and Arzu aerial evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

MODEL_SHA = '2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70'

def load(p):
    return json.loads(p.read_text())

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def iou(a, b):
    a, b = [list(map(float, v)) for v in (a, b)]
    require(len(a)==len(b)==4 and all(math.isfinite(x) for x in a+b), 'Invalid bbox')
    area=lambda v: max(0.,v[2]-v[0])*max(0.,v[3]-v[1])
    overlap=area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    union=area(a)+area(b)-overlap
    return overlap/union if union>0 else 0.

def associate(raw, cands, min_iou=.5):
    # Geometry boxes use inclusive max pixel; runtime boxes use exclusive max.
    boxes = [[*c['bbox_uv'][:2],c['bbox_uv'][2]+1,c['bbox_uv'][3]+1] for c in raw]
    eligible=[c for c in cands if c.get('status')=='RGB_THERMAL_MATCHED' and all(c.get(k) is True for k in ('rgb_support','thermal_support','depth_valid')) and c.get('evidence',{}).get('thermal_bbox_xyxy') is not None]
    scores=[[iou(b,c['evidence']['thermal_bbox_xyxy']) for c in eligible] for b in boxes]
    matched=[]
    for i,row in enumerate(scores):
        options=[j for j,v in enumerate(row) if v>=min_iou]
        # Fail closed for ambiguous associations; no ordering-based identity.
        if len(options)!=1: matched.append(None); continue
        j=options[0]
        if sum(r[j]>=min_iou for r in scores)!=1: matched.append(None); continue
        matched.append((eligible[j],row[j]))
    return matched

def run(folder):
    cap=folder/'capture'
    a=load(cap/'AERIAL_CANDIDATES_V1.json'); r=load(folder/'ARZU_AERIAL_RUNTIME_REPORT.json')
    p=load(folder/'AERIAL_MAP_PREVIEW.json'); g=load(folder/'REGISTRATION_GEOMETRY_V1_REPORT.json'); check=load(folder/'SNAPSHOT_CHECK.json')
    require(a['status']=='AERIAL_CANDIDATES_COMPLETE' and r['status']=='AERIAL_RUNTIME_REPLAY_COMPLETE','Incomplete input')
    require(g['status']=='GEOMETRY_CANDIDATE' and p['status']=='PROVISIONAL_ONLY','Unusable geometry')
    require(g['ground_truth_used'] is False,'Ground truth flag')
    require(check['map_unchanged'] is True and check['clock_brackets_aerial'] is True and check['pose_endpoint_delta_m']<=.02 and check['pose_endpoint_delta_deg']<=1,'Snapshot check failed')
    for obj in (a,r,p,g,check):
        require(obj.get('motion_authorized') is False and obj.get('registration_validated') is False,'Unexpected validation or movement flag')
    samples=a['samples']; results=r['results']; n=len(samples)
    require(n==len(results)==a['completed']==r['frames']==check['aerial_frames']==5,'Frame count mismatch')
    by_stamp={x['stamp_ns']:x for x in results}
    require(len(by_stamp)==n,'Duplicate result timestamps')
    all_stamps=[x['stamps_ns']['rgb'] for x in samples]
    require(len(set(all_stamps))==n and all_stamps==sorted(all_stamps) and set(all_stamps)==set(by_stamp),'Capture/result stamps differ')
    stamp=p['aerial_stamp_ns']
    require(stamp==g['aerial_stamp_ns'] and stamp==all_stamps[0],'Geometry and replay timestamps differ')
    hashes=set(); matches=[]; first=None
    for s in samples:
        stamps=s['stamps_ns']; t=stamps['rgb']; rr=by_stamp[t]
        require(set(stamps)=={'rgb','thermal','depth'} and len(set(stamps.values()))==1 and s['skew_ms']==0,'Unsynchronized capture')
        require(rr['source']=='aerial' and rr['sensor_stamps_ns']==stamps and all(rr['sensor_status'].get(k)=='ok' for k in stamps),'Bad runtime sensor metadata')
        require(rr['model']['sha256']==MODEL_SHA,'Unexpected aerial model')
        h=hashlib.sha256()
        with np.load(cap/s['file'],allow_pickle=False) as z:
            for k in ('rgb','thermal','depth'): h.update(z[k].tobytes())
        hashes.add(h.hexdigest())
        assoc=associate(s['candidates'],rr['candidates'])
        matches.append({'stamp_ns':t,'geometry_candidates':len(assoc),'unambiguous_rgb_thermal_depth_matches':sum(x is not None for x in assoc)})
        if t==stamp: first=(s,assoc)
    require(len(hashes)==r['unique_sensor_contents'],'Content hash count mismatch')
    s,assoc=first
    require(len(p['candidates'])==len(s['candidates']),'Preview count differs')
    output=[]
    for i, (c, match) in enumerate(zip(s['candidates'],assoc)):
        # Bind by actual same-frame world XY, not by Arzu list order.
        corresponding=[v for v in p['candidates'] if np.allclose(v['world_xy_m'],c['visible_surface_world_m'][:2],atol=1e-7,rtol=0)]
        require(len(corresponding)==1,'Preview association ambiguous')
        v=corresponding[0]
        row=dict(v)
        row.update(status='RGB_THERMAL_DEPTH_SUPPORTED' if match else 'THERMAL_DEPTH_ONLY_OR_AMBIGUOUS',arzu_candidate_id=None,confidence=None,thermal_bbox_iou=None,semantic_confirmed=False,localization_validated=False,registration_validated=False,motion_authorized=False)
        if match:
            candidate, score=match
            row.update(arzu_candidate_id=candidate['candidate_id'],confidence=candidate['confidence'],thermal_bbox_iou=score,rgb_support=True,thermal_support=True,depth_valid=True)
        output.append(row)
    return {'status':'AERIAL_EVIDENCE_JOIN_COMPLETE','aerial_stamp_ns':stamp,'frames':n,'unique_sensor_contents':len(hashes),'frame_match_counts':matches,'candidates':output,'registration_validated':False,'localization_validated':False,'motion_authorized':False,'multi_observation_confirmed':False,'limitations':['Frame-local association only; no persistent target identity','IoU threshold 0.5 is a development heuristic','RGB confidence is not accuracy or ground confirmation','Repeated images are not independent viewpoints','No TF publication, navigation or motor commands']}

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run',required=True,type=Path); args=ap.parse_args()
    report=run(args.run)
    out=args.run/'AERIAL_EVIDENCE_JOIN_V1.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False)); print('JOIN_COMPLETE:',out)
if __name__=='__main__': main()
