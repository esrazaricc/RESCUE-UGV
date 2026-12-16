#!/usr/bin/env python3
"""Stationary-only, causal target identity ledger and blank annotation manifest.
No ROS, no goal generation, no training, no clearance. IDs are provisional.
"""
import argparse, hashlib, json, math
from pathlib import Path
from vla_dataset_v1 import Capture
from vla_spatial_memory_v1 import build_row, replay_index, FEATURES

GATE=1.0
TTL_NS=5_000_000_000
RESET_GAP_NS=2_000_000_000

def check(ok,msg):
    if not ok: raise ValueError(msg)

def observation(x,meta):
    f=dict(zip(FEATURES,x.tolist()))
    return dict(air_xy=[30*f['air_x'],30*f['air_y']] if f['air_map_present'] else None,
                ground_xy=[30*f['ground_x'],30*f['ground_y']] if f['ground_map_present'] else None,
                association_ambiguous=meta['ambiguous'],
                air_id=meta['air_id'],ground_id=meta['ground_id'],
                rgb_observed=bool(f['air_rgb_observed']),rgb_supported=bool(f['air_rgb_supported']) if f['air_rgb_observed'] else None)

def compatible(a,b):
    ds=[math.dist(a[k],b[k]) for k in ('air_xy','ground_xy') if a[k] is not None and b[k] is not None]
    return bool(ds) and max(ds)<=GATE

class Ledger:
    def __init__(self,namespace):
        self.namespace=namespace; self.epoch=0; self.seq=0; self.last=None;self.tracks={}
    def update(self,t,observations):
        check(type(t) is int and t>=0,'bad timestamp')
        check(self.last is None or t>self.last,'nonmonotonic timestamp')
        reset=self.last is None or t-self.last>RESET_GAP_NS
        if reset:
            self.epoch+=1;self.tracks={}
        self.last=t
        expired=[k for k,v in self.tracks.items() if t-v['last_seen_ns']>TTL_NS]
        for k in expired:del self.tracks[k]
        ids=sorted(self.tracks)
        edges={i:[k for k in ids if compatible(o,self.tracks[k]['last_observation'])] for i,o in enumerate(observations)}
        slots=[];seen=set();unresolved=0
        for i,o in enumerate(observations):
            k=None; reason=''
            if o['association_ambiguous']:
                reason='source_ambiguous'
            elif o['air_xy'] is None and o['ground_xy'] is None:
                reason='no_map_coordinate'
            elif len(edges[i])==1 and sum(edges[i][0] in e for e in edges.values())==1:
                k=edges[i][0];reason='unique_provisional_match'
            elif edges[i]:
                reason='ambiguous_match'
            else:
                # If no shared modality, identity is unknowable; avoid duplicate IDs.
                incomparable=any(not any(o[f] is not None and self.tracks[j]['last_observation'][f] is not None for f in ('air_xy','ground_xy')) for j in ids)
                if incomparable:reason='incomparable_existing_track'
                else:
                    self.seq+=1;k=f'{self.namespace}-E{self.epoch:02}-T{self.seq:04}';reason='new_provisional_track'
                    self.tracks[k]={'first_seen_ns':t,'observations':0}
            if k is not None:
                v=self.tracks[k];v.update(last_seen_ns=t,last_observation=dict(o),observations=v['observations']+1);seen.add(k)
            else:unresolved+=1
            slots.append({'slot':i,'target_id':k,'reason':reason,'observation':dict(o)})
        retained=[dict(target_id=k,first_seen_ns=v['first_seen_ns'],last_seen_ns=v['last_seen_ns'],age_ms=(t-v['last_seen_ns'])/1e6,observations=v['observations'],visible_now=k in seen,last_observation=dict(v['last_observation']),motion_authorized=False) for k,v in sorted(self.tracks.items())]
        return dict(stamp_ns=t,epoch=self.epoch,reset=reset,current_slots=slots,retained=retained,expired_ids=expired,unresolved=unresolved,motion_authorized=False)

def self_test():
    def o(x,amb=False,mod='air_xy'):
        return dict(air_xy=None,ground_xy=None,association_ambiguous=amb,**{'rgb_observed':False,'rgb_supported':None}) | {mod:[x,0.]}
    tests=[]
    def test(n,p):check(p,n);tests.append(n)
    a=Ledger('synthetic');r=a.update(0,[o(0),o(10)]);ids=[s['target_id'] for s in r['current_slots']]
    test('new_ids',len(set(ids))==2 and None not in ids)
    r=a.update(1_000_000_000,[o(10.1),o(.1)]);test('permutation_identity',[s['target_id'] for s in r['current_slots']]==ids[::-1])
    r=a.update(2_000_000_000,[o(.2)]);test('disappearance_retained',len(r['retained'])==2 and sum(v['visible_now'] for v in r['retained'])==1)
    r=a.update(3_000_000_000,[o(10),o(.2)]);test('reappearance',[s['target_id'] for s in r['current_slots']]==ids[::-1])
    r=a.update(4_000_000_000,[o(0),o(.3)]);test('competing_observations',r['unresolved']==2 and all(s['target_id'] is None for s in r['current_slots']))
    r=a.update(5_000_000_000,[o(.1,True)]);test('source_ambiguity',r['unresolved']==1)
    r=a.update(6_000_000_000,[o(0,mod='ground_xy')]);test('no_cross_modal_guess',r['unresolved']==1)
    for t in (7,8,9):r=a.update(t*1_000_000_000,[])
    test('expiry',len(r['retained'])==0 and len(r['expired_ids'])==2)
    r=a.update(12_000_000_000,[o(0)]);test('gap_reset',r['reset'] and r['epoch']==2 and r['current_slots'][0]['target_id'] not in ids)
    try:a.update(12_000_000_000,[]); rejected=False
    except ValueError:rejected=True
    test('nonmonotonic_rejected',rejected)
    test('missing_rgb_not_negative',r['current_slots'][0]['observation']['rgb_supported'] is None)
    test('never_authorized',r['motion_authorized'] is False and not any(v['motion_authorized'] for v in r['retained']))
    print('VLA_TARGET_MEMORY_SELFTEST_PASS',len(tests))

def run(a):
    cap=Capture(a.capture);replay=replay_index(a.replay,cap)
    digest=hashlib.sha256(cap.read('VLA_CAPTURE_V1.json')).hexdigest();ledger=Ledger(digest[:16]);rows=[];labels=[]
    for row in cap.rows:
        check(row.get('motion_authorized') is False and row.get('registration_validated') is False,'Expected stationary unvalidated V1 source')
        x,mask,meta=build_row(cap,row,replay)
        obs=[observation(x[i],m) for i,m in enumerate(meta)]
        check(len(obs)==int(mask.sum()),'slot mismatch')
        r=ledger.update(row['aerial_stamp_ns'],obs);rows.append(r)
        labels.append(dict(stamp_ns=r['stamp_ns'],epoch=r['epoch'],ground_file=row['ground_file'],aerial_file=row['aerial_file'],available_target_ids=[s['target_id'] for s in r['current_slots'] if s['target_id'] is not None],language_instruction=None,expert_action=None,expert_target_id=None,expert_no_target=None,annotator=None,annotation_evidence=None,executed_action=None,execution_outcome=None))
    report=dict(status='VLA_TARGET_MEMORY_COMPLETE',capture_sha256=digest,source_sha256=cap.report['source_sha256'],rows=len(rows),replay_rows=len(replay),target_ids_created=ledger.seq,visible_per_row=[sum(v['visible_now'] for v in r['retained']) for r in rows],retained_per_row=[len(r['retained']) for r in rows],unresolved_per_row=[r['unresolved'] for r in rows],expert_labeled_rows=0,motion_authorized=False,registration_validated=False,gate_m=GATE,ttl_s=TTL_NS/1e9,reset_gap_s=RESET_GAP_NS/1e9,limitations=['stationary development only, no moving-frame registration or identity truth','same-modality position gate, ambiguity unresolved, not semantic re-identification','stale observations are historical only, never current target slots','RGB evidence only exact replay row, no propagation as fresh observation','blank annotation template not training data; no labels generated','no executed action, reachability or motor authorization'])
    out=Path(a.out);label=Path(a.labels)
    check(out.resolve()!=label.resolve(),'outputs must differ')
    # Refuse overwriting to preserve hand annotations and evidence.
    check(not out.exists() and not label.exists(),'output exists; use new names')
    out.write_text(json.dumps({**report,'samples':rows},indent=2,allow_nan=False),encoding='utf-8')
    label.write_text(json.dumps(dict(status='BLANK_EXPERT_ANNOTATION_TEMPLATE',capture_sha256=digest,memory_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),training_ready=False,motion_authorized=False,samples=labels),indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],json.dumps(report,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--capture');p.add_argument('--replay');p.add_argument('--out',default='VLA_TARGET_MEMORY_V1.json');p.add_argument('--labels',default='VLA_EXPERT_TEMPLATE_V1.json');a=p.parse_args()
    if a.self_test:self_test()
    else:
        if not a.capture:p.error('--capture required')
        run(a)
