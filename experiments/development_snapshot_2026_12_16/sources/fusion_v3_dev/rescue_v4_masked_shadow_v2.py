#!/usr/bin/env python3
"""Replay-only V4 -> masked ONNX VLA -> non-actuating decision review.
Persistent guard is reopened at every row in a fresh per-run directory.
No ROS, navigation subprocess, motor commands or deployment authorization.
"""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
from rescue_v4_memory_adapter_v1 import adapt, FEATURES, sha, require
from rescue_vla_masked_export_v2 import session, NAMES, OUT, verify
from rescue_persistent_shadow_guard_v1 import PersistentShadowGuard

MODEL_SHA='c504bc1adf775df5c444338e32d61fbc545ffe32f836eeaaf2cad724d7783427'
GROUND_SHA='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5'
AIR_SHA='6a53d8f2493ef89778b9167338286f93d7c77b81fafb989e5fdd46cc1e4dc47c'
REPLAY_SHA='5057cbe7866d9793d5c3112e681443eeb32ab708c93e178f51974c6887ea7a01'
ACTIONS=('EXPLORE','VERIFY','APPROACH','REPORT','STOP')

class ShadowGuard:
    """Offline example only; never a motion authority. STOP latch is process-local."""
    def __init__(self): self.latched=False
    def review(self, proposal, *, operator_stop, health_ok, target_verified, route_verified, reset_requested=False, stopped_confirmed=False):
        flags=(operator_stop,health_ok,target_verified,route_verified,reset_requested,stopped_confirmed)
        require(all(type(x) is bool for x in flags),'Explicit boolean flags required')
        if operator_stop or not health_ok or proposal=='STOP': self.latched=True
        elif self.latched and reset_requested and stopped_confirmed:
            self.latched=False
            return dict(status='RESET_REVIEW_ONLY',stop_latched=False,motion_authorized=False)
        if self.latched: status='STOP_REQUIRED'
        elif proposal not in ACTIONS: status='ABSTAIN'
        elif proposal=='REPORT' and not target_verified: status='BLOCK_UNVERIFIED_REPORT'
        elif proposal=='APPROACH' and not(target_verified and route_verified): status='BLOCK_UNVERIFIED_APPROACH'
        else: status='REVIEW_ONLY'
        return dict(status=status,stop_latched=self.latched,motion_authorized=False)

def validate(d,ref):
    require(set(d)==set(NAMES),'Input keys')
    for k in NAMES:
        x=d[k]; r=ref[k]
        require(isinstance(x,np.ndarray) and x.shape==r.shape and x.dtype==r.dtype,k+' shape/dtype')
        require(np.isfinite(x).all(),k+' nonfinite')
    require(((d['previous_executed']==-100)|((d['previous_executed']>=0)&(d['previous_executed']<len(ACTIONS)))).all(),'Previous action index')
    require(not (d['feature_valid'] & ~d['mm'][...,None]).any(),'Padding feature validity')
    # This runner intentionally uses one immutable, already verified tokenized instruction.
    require(np.array_equal(d['ids'],ref['ids']) and np.array_equal(d['lm'],ref['lm']),'Unexpected language tokens')
    require(d['reset'].all() and not d['hidden'].any() and (d['previous_executed']==-100).all(),'Replay-only reset contract')
    require(not d['state_mask'].any() and not d['state'].any(),'No verified state in this capture')

def self_test():
    def g(proposal='VERIFY',**kw):
        args=dict(operator_stop=False,health_ok=True,target_verified=False,route_verified=False);args.update(kw)
        return guard.review(proposal,**args)
    guard=ShadowGuard()
    assert g()['status']=='REVIEW_ONLY'
    assert g('APPROACH')['status']=='BLOCK_UNVERIFIED_APPROACH'
    assert g('REPORT')['status']=='BLOCK_UNVERIFIED_REPORT'
    assert g(None)['status']=='ABSTAIN'
    assert g(operator_stop=True)['status']=='STOP_REQUIRED'
    assert g()['status']=='STOP_REQUIRED'
    assert g(reset_requested=True)['status']=='STOP_REQUIRED'
    assert g(reset_requested=True,stopped_confirmed=True)['status']=='RESET_REVIEW_ONLY'
    assert g('STOP')['status']=='STOP_REQUIRED'
    assert g(health_ok=False,reset_requested=True,stopped_confirmed=True)['status']=='STOP_REQUIRED'
    assert not g()['motion_authorized']
    try:g(health_ok=1)
    except ValueError:pass
    else:raise AssertionError('Nonboolean health accepted')
    print('SHADOW_GUARD_SELFTEST_PASS 12',flush=True)

def run(a):
    self_test()
    from vla_dataset_v1 import Capture, encode, ACTIONS as DATA_ACTIONS
    require(tuple(DATA_ACTIONS)==ACTIONS,'Action order mismatch')
    runtime=Path(a.runtime).resolve();bundle=Path(a.bundle).resolve();air_model=Path(a.aerial_model).resolve()
    model=bundle/'rescue_vla_masked_initial_v2.onnx';replay=bundle/'masked_v2_board_replay.npz'
    export=json.loads((bundle/'EXPORT_REPORT.json').read_text())
    require(export['status']=='MASKED_V2_EXPORT_PASS' and sha(model)==export['model_sha256']==MODEL_SHA and sha(replay)==export['replay_sha256']==REPLAY_SHA,'Unverified bundle')
    require(sha(air_model)==AIR_SHA,'Aerial model digest')
    cfg=json.loads((runtime/'config.json').read_text());gp=(runtime/cfg['ground']['model']['path']).resolve()
    require(sha(gp)==GROUND_SHA,'Ground model digest');cfg['ground']['model']['path']=str(gp)
    cfg['aerial']['model'].update(name='FP32_320',path=str(air_model),sha256=AIR_SHA,imgsz=320)
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    config=out/'config.json';config.write_text(json.dumps(cfg,indent=2))
    sys.path.insert(0,str(runtime));from perception_runtime import PerceptionRuntime
    rt=PerceptionRuntime(config);info=rt.model_info()
    require(all(info[s]['providers']==['CPUExecutionProvider'] for s in ('ground','aerial')),'Perception provider')
    require(info['ground']['sha256']==GROUND_SHA and info['aerial']['sha256']==AIR_SHA,'Runtime digest')
    ss=session(model)
    with np.load(replay,allow_pickle=False) as z:
        base={k:z['v4_current__in__'+k].copy() for k in NAMES}
        verify(ss.run(OUT,base),[z['v4_current__out__'+k] for k in OUT])
    validate(base,base)
    for key,change in [('previous_executed',np.array([99],np.int64)),('state',np.full_like(base['state'],np.nan)),('feature_valid',np.ones_like(base['feature_valid']))]:
        try:validate(dict(base,**{key:change}),base)
        except ValueError:pass
        else:raise AssertionError('Bad input accepted: '+key)
    print('ONNX_INPUT_VALIDATION_PASS 3',flush=True)
    cap=Capture(a.capture);rows=[];unique=set();last=None
    guard_dir=out/'persistent_guard'
    gflags=dict(operator_stop=False,health_ok=False,target_verified=False,route_verified=False,reset_requested=False,stopped_confirmed=False)
    for i,r in enumerate(cap.rows):
        stamp=r['aerial_stamp_ns'];require(last is None or stamp>last,'Nonmonotonic timestamps');last=stamp
        raw={};stamps={};h=hashlib.sha256()
        for s in ('ground','aerial'):
            fn=r[s+'_file'];raw[s]=cap.raw(s,fn);stamps[s]=cap.indices[s][fn]['stamps_ns']
            require(all(stamps[s][k]==r[s+'_stamp_ns'] for k in ('rgb','thermal','depth')),'Modality timing')
            for k in ('rgb','thermal','depth'):h.update(raw[s][k].tobytes())
        digest=h.hexdigest();unique.add(digest);t=time.perf_counter()
        g=rt.infer('ground',r['ground_stamp_ns'],**raw['ground'],sensor_stamps_ns=stamps['ground']);t1=time.perf_counter()
        air=rt.infer('aerial',stamp,**raw['aerial'],sensor_stamps_ns=stamps['aerial']);t2=time.perf_counter()
        p=adapt(g,air);require(p['feature_names']==list(FEATURES),'Feature order')
        require(p['motion_authorized'] is False and p['registration_validated'] is False,'Packet scope')
        d=dict(base,ground=encode(raw['ground'])[None],aerial=encode(raw['aerial'])[None],features=np.array(p['features'],np.float32)[None],mm=np.array(p['mm'],bool)[None],feature_valid=np.array(p['feature_valid'],bool)[None],vision_mask=np.ones((1,6),bool))
        validate(d,base);t3=time.perf_counter();y=ss.run(OUT,d);t4=time.perf_counter()
        require(all(np.isfinite(x).all() for x in y),'Nonfinite output')
        available=bool(y[4].item());action=ACTIONS[int(np.argmax(y[0][0]))] if available else None
        require(not available or bool(y[2][0,np.argmax(y[0][0])]),'Invalid action mask')
        # No health telemetry or validated geometry is supplied by stationary replay.
        result=PersistentShadowGuard(guard_dir).review(action,**gflags)
        require(result['stop_latched'] and result['motion_authorized'] is False,'Replay must stay locked')
        t5=time.perf_counter()
        # Counterfactual operator STOP with otherwise healthy input; not an executed stop.
        stop=ShadowGuard().review(action,operator_stop=True,health_ok=True,target_verified=False,route_verified=False)
        summary=dict(row=i,stamp_ns=stamp,sensor_sha256=digest,active_slots=p['active_slots'],review_candidates=len(p['review_candidates']),proposal=action,action_logits=y[0][0].tolist(),guard=result,operator_stop_counterfactual=stop,ground_ms=(t1-t)*1000,aerial_ms=(t2-t1)*1000,adapter_encode_ms=(t3-t2)*1000,vla_ms=(t4-t3)*1000,persistent_guard_ms=(t5-t4)*1000,total_ms=(t5-t)*1000,motion_authorized=False)
        (out/f'row_{i:03d}.json').write_text(json.dumps(dict(summary=summary,packet=p),indent=2,allow_nan=False));rows.append(summary);print('SHADOW_ROW',json.dumps(summary),flush=True)
    require(rows,'No replay rows')
    times=[r['total_ms'] for r in rows];report=dict(status='V4_MASKED_PERSISTENT_SHADOW_COMPLETE',machine=platform.machine(),model_sha256=MODEL_SHA,models=info,capture_sha256=sha(a.capture),replay_rows=len(rows),unique_joint_inputs=len(unique),current_v4_candidates_condition_vla=True,mask_branch_trained=False,temporal_reset_each_row=True,registration_validated=False,target_selection_validated=False,health_telemetry_available=False,all_motion_blocked=True,persistent_guard_reopened_each_row=True,persistent_guard_state=json.loads((guard_dir/'stop_state.json').read_text()),live_stop_verified=False,deployment_ready=False,motion_authorized=False,p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),rows=rows)
    (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(report['status']);print('REPORT',out/'REPORT.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true')
    for k in ('runtime','bundle','capture','aerial-model','out'):p.add_argument('--'+k)
    a=p.parse_args()
    if a.self_test:self_test()
    else:
        if not all((a.runtime,a.bundle,a.capture,a.aerial_model,a.out)):p.error('runtime, bundle, capture, aerial-model, out required')
        run(a)
