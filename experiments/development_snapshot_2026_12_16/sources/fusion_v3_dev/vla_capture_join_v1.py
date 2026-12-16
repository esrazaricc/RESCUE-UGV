#!/usr/bin/env python3
"""Offline join of concurrently recorded stationary sensor reports; never produces action labels or commands."""
import argparse, json, hashlib
from pathlib import Path
from collections import Counter

MAX_DELTA_NS=500_000_000  # experimental, stationary development only

def read(path, status):
    raw=path.read_bytes(); r=json.loads(raw)
    if r.get('status')!=status or r.get('motion_authorized') is not False or r.get('completed')!=r.get('requested') or len(r['samples'])!=r['completed']:
        raise ValueError(f'incomplete or invalid report: {path}')
    return r,hashlib.sha256(raw).hexdigest()

def stamp(row): return row['stamps_ns']['rgb']
def prior(rows, t, getstamp):
    eligible=[r for r in rows if 0<=t-getstamp(r)<=MAX_DELTA_NS]
    return max(eligible,key=getstamp) if eligible else None

def join(a,g,s):
    out=[]; missing=Counter()
    for ar in sorted(a['samples'],key=stamp):
        t=stamp(ar)
        if ar.get('anchor_check') is not True or ar.get('skew_ms')!=0:
            missing['anchor_or_aerial_sync']+=1; continue
        gr=prior(g['samples'],t,stamp)
        sr=prior(s['samples'],t,lambda r:max(r['stamp_ns'],r['scan_stamp_ns']))
        if gr is None or sr is None:
            missing['no_prior_ground_or_safety_within_500ms']+=1; continue
        if gr.get('skew_ms')!=0 or sr.get('status')!='VETO_OBSTACLE_EVIDENCE' and not str(sr.get('status','')).startswith('HOLD_'):
            missing['invalid_source_sample']+=1; continue
        out.append({'aerial_stamp_ns':t,'ground_stamp_ns':stamp(gr),'safety_depth_stamp_ns':sr['stamp_ns'],'safety_scan_stamp_ns':sr['scan_stamp_ns'],'ground_delta_ms':(t-stamp(gr))/1e6,'safety_delta_ms':(t-max(sr['stamp_ns'],sr['scan_stamp_ns']))/1e6,'aerial_file':ar['file'],'ground_file':gr['file'],'aerial_candidates':ar['candidates'],'ground_boxes':gr['boxes'],'ground_evidence':gr['evidence'],'ground_track_id':gr.get('track_id'),'ground_view_surface_median_m':gr.get('view_surface_median_m'),'safety_status':sr['status'],'safety_depth':sr['depth'],'safety_scan':sr['scan'],'safety_proposed_action':sr['proposed_action'],'language_instruction':None,'expert_action_label':None,'motion_authorized':False,'registration_validated':False})
    return out,dict(missing)

def selftest():
    t=2_000_000_000
    a={'samples':[{'stamps_ns':{'rgb':t},'anchor_check':True,'skew_ms':0,'file':'a.npz','candidates':[]}]}
    g={'samples':[{'stamps_ns':{'rgb':t-100_000_000},'skew_ms':0,'file':'g.npz','boxes':[],'evidence':{}},{'stamps_ns':{'rgb':t+1},'skew_ms':0,'file':'future.npz','boxes':[],'evidence':{}}]}
    s={'samples':[{'stamp_ns':t-200_000_000,'scan_stamp_ns':t-100_000_000,'status':'VETO_OBSTACLE_EVIDENCE','depth':{},'scan':{},'proposed_action':'STOP'}]}
    rows,_=join(a,g,s); assert len(rows)==1 and rows[0]['ground_file']=='g.npz' and rows[0]['expert_action_label'] is None
    assert not join(a,{'samples':g['samples'][1:]},s)[0]
    assert not join(a,g,{'samples':[]})[0]
    a['samples'][0]['anchor_check']=False; assert not join(a,g,s)[0]
    print('VLA_JOIN_SELFTEST_PASS 4')

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--run',type=Path);p.add_argument('--same-stationary-session',action='store_true');a=p.parse_args()
    if a.self_test: selftest();return 0
    if a.run is None or not a.same_stationary_session:p.error('--run and --same-stationary-session required')
    root=a.run; paths=[root/'aerial/AERIAL_CANDIDATES_V1.json',root/'ground/LIVE_MULTIMODAL_V2.json',root/'safety.json']; statuses=['AERIAL_CANDIDATES_COMPLETE','LIVE_STREAM_PASS','SHADOW_COMPLETE']; data=[read(p,s) for p,s in zip(paths,statuses)]
    ar,gr,sr=[d[0] for d in data]; rows,missing=join(ar,gr,sr)
    for r in rows:
        for k,sub in [('aerial_file','aerial'),('ground_file','ground')]:
            name=r[k]
            if Path(name).name!=name or not (root/sub/name).is_file():raise ValueError(f'missing payload {name}')
    summary={'status':'VLA_CAPTURE_JOIN_COMPLETE' if rows else 'VLA_CAPTURE_NO_MATCH','matched_rows':len(rows),'source_counts':{'aerial':len(ar['samples']),'ground':len(gr['samples']),'safety':len(sr['samples'])},'skipped':missing,'max_ground_delta_ms':max((r['ground_delta_ms'] for r in rows),default=None),'max_safety_delta_ms':max((r['safety_delta_ms'] for r in rows),default=None),'expert_action_labels':0,'motion_authorized':False,'source_sha256':dict(zip(['aerial','ground','safety'],[d[1] for d in data])),'limitations':['operator asserted same stationary session, not independently verified','simulation timestamps only; not hardware synchronization','prior-only matching within 500ms; not proof of simultaneous exposure','safety decision is shadow recommendation, not expert action or executed stop','no training labels, no registration validation, no motion']}
    (root/'VLA_CAPTURE_V1.json').write_text(json.dumps({**summary,'samples':rows},indent=2,allow_nan=False)); print(summary['status'],json.dumps(summary),flush=True);return 0 if rows else 1
if __name__=='__main__':raise SystemExit(main())
