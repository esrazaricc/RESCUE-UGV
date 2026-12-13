#!/usr/bin/env python3
"""V5 recorded snapshot -> conservative V4-layout masked VLA review. No ROS or motion."""
import argparse, copy, hashlib, json, time
from pathlib import Path
import numpy as np
from rescue_v4_memory_adapter_v1 import adapt, sha, require

KEYS = ('ground_rgb','ground_depth','ground_thermal','aerial_rgb','aerial_depth','aerial_thermal')
AIR640 = '2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70'

def adapt_v5(g, a):
    g,a=copy.deepcopy(g),copy.deepcopy(a)
    extra=[]
    for r in (g,a):
        require(r['motion_authorized'] is False and r['registration_validated'] is False,'not a shadow input')
        require(len(r['candidates'])==r['candidate_count'],'candidate count')
        require(len({c['candidate_id'] for c in r['candidates']})==r['candidate_count'],'duplicate candidate ID')
    keep=[]
    for c in a['candidates']:
        stage=(c.get('cascade') or {}).get('stage')
        if (stage in ('VERIFIED_640','NEW_FROM_640') and c.get('priority')==1
            and (c.get('cascade') or {}).get('verify_640_status')=='RGB_THERMAL_MATCHED'):
            keep.append(c)
        else:
            extra.append(dict(source='aerial',reason='unverified_cascade_stage',candidate=c))
    a['candidates']=keep;a['candidate_count']=len(keep)
    p=adapt(g,a)
    p['schema']='rescue_v5_memory_partial_v1'
    p['review_candidates'].extend(extra)
    for s in p['slots']:
        s['native_v5_candidate']=s.pop('native_v4_candidate')
    p['cascade_review_count']=len(extra)
    p['persistent_identity_validated']=False
    return p

def selftest():
    def r(source, cs):
        return dict(source=source,stamp_ns=100,candidates=cs,candidate_count=len(cs),motion_authorized=False,registration_validated=False,sensor_status=dict(rgb='ok',thermal='ok',depth='ok'))
    def c(i,stage):
        return dict(candidate_id=str(i),status='RGB_THERMAL_MATCHED',priority=1,confidence=.9,rgb_support=True,thermal_support=True,depth_valid=True,localization_ready=True,position_map_m=None,cascade=dict(stage=stage,verify_640_status='RGB_THERMAL_MATCHED'))
    g=r('ground',[]);a=r('aerial',[c(i,s) for i,s in enumerate(('VERIFIED_640','NEW_FROM_640','REJECTED_640','WEAKENED_640','SCAN_320_ONLY','UNKNOWN'))])
    p=adapt_v5(g,a)
    require(p['active_slots']==2 and len(p['review_candidates'])==4,'stage gate')
    require(len(a['candidates'])==6,'mutated source')
    require(all(s['map_position'] is None and s['persistent_target_id'] is None for s in p['slots']),'fabricated map/id')
    a['candidates'][0]['thermal_support']=False
    require(adapt_v5(g,a)['active_slots']==1,'missing thermal')
    a['candidates'][1]['cascade']['verify_640_status']=None
    require(adapt_v5(g,a)['active_slots']==0,'missing verify status')
    print('V5_ADAPTER_SELFTEST_PASS')

def run(a):
    from rescue_v4_masked_shadow_v2 import validate, MODEL_SHA, REPLAY_SHA, GROUND_SHA, AIR_SHA, ACTIONS
    from rescue_vla_masked_export_v2 import session, verify, NAMES, OUT
    from rescue_persistent_shadow_guard_v1 import PersistentShadowGuard
    from vla_dataset_v1 import encode
    cap, rp, bundle, out = map(Path,(a.capture,a.report,a.bundle,a.out))
    manifest=json.loads((cap/'CAPTURE.json').read_text());r=manifest['rows'][0]
    require(manifest['status']=='CAPTURE_COMPLETE' and len(manifest['rows'])==1,'one snapshot required')
    v5=json.loads(rp.read_text());t=r['stamp_ns']
    require(v5['status']=='V5_SNAPSHOT_COMPARISON_COMPLETE' and v5['stamp_ns']==t,'report stamp/status')
    require(v5['registration_validated'] is False and v5['motion_authorized'] is False,'report authority')
    with np.load(cap/r['file'],allow_pickle=False) as z: arrays={k:z[k].copy() for k in KEYS}
    h=hashlib.sha256()
    for k in KEYS:
        require(r['sensors'][k]['stamp_ns']==t,'stamp mismatch');h.update(arrays[k].tobytes())
    require(h.hexdigest()==r['sensor_sha256']==v5['sensor_sha256'],'snapshot hash mismatch')
    g,air=(v5['perception'][s] for s in ('ground','aerial'))
    require(g['stamp_ns']==air['stamp_ns']==t,'perception stamp')
    require(g['model']['sha256']==GROUND_SHA and air['cascade']['scan_sha256']==AIR_SHA and air['cascade']['verify_sha256']==AIR640,'model provenance')
    require(air['cascade']['verify_ran'] is True and air['model']['sha256']==AIR640,'expected 640 run')
    require(all(x['model']['provider']=='CPUExecutionProvider' for x in (g,air)),'provider')
    p=adapt_v5(g,air)
    model=bundle/'rescue_vla_masked_initial_v2.onnx';replay=bundle/'masked_v2_board_replay.npz'
    require(sha(model)==MODEL_SHA and sha(replay)==REPLAY_SHA,'VLA bundle hash')
    ss=session(model)
    with np.load(replay,allow_pickle=False) as z:
        base={k:z['v4_current__in__'+k].copy() for k in NAMES}
        verify(ss.run(OUT,base),[z['v4_current__out__'+k] for k in OUT])
    raw={s:{k:arrays[s+'_'+k] for k in ('rgb','thermal','depth')} for s in ('ground','aerial')}
    def inputs(packet):
        d=dict(base,ground=encode(raw['ground'])[None],aerial=encode(raw['aerial'])[None],features=np.array(packet['features'],np.float32)[None],mm=np.array(packet['mm'],bool)[None],feature_valid=np.array(packet['feature_valid'],bool)[None],vision_mask=np.ones((1,6),bool))
        validate(d,base);return d
    def infer(packet):
        d=inputs(packet);start=time.perf_counter();y=ss.run(OUT,d);ms=(time.perf_counter()-start)*1000
        require(all(np.isfinite(x).all() for x in y),'invalid output')
        idx=int(np.argmax(y[0][0]));available=bool(y[4].item());require(not available or bool(y[2][0,idx]),'invalid action mask')
        return dict(proposal=ACTIONS[idx] if available else None,action_logits=y[0][0].tolist(),active_slots=packet['active_slots'],review_candidates=len(packet['review_candidates']),vla_ms=ms)
    old=json.loads(Path(a.v4).read_text());require(old['summary']['stamp_ns']==t,'V4 timestamp')
    oldp=adapt(old['perception']['ground'],old['perception']['aerial'])
    b,new=infer(oldp),infer(p)
    out.mkdir(parents=True,exist_ok=False)
    guard=PersistentShadowGuard(out/'persistent_guard').review(new['proposal'],operator_stop=False,health_ok=False,target_verified=False,route_verified=False,reset_requested=False,stopped_confirmed=False)
    require(guard['stop_latched'] is True and guard['motion_authorized'] is False,'guard invariant')
    result=dict(status='V5_MASKED_SHADOW_COMPLETE',stamp_ns=t,sensor_sha256=h.hexdigest(),v5_report_sha256=sha(rp),v4=b,v5=new,guard=guard,registration_validated=False,persistent_identity_validated=False,target_selection_validated=False,health_telemetry_available=False,temporal_reset_each_row=True,motion_authorized=False,deployment_ready=False,packet=p)
    (out/'REPORT.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='packet'},indent=2,allow_nan=False))
    print('REPORT',out/'REPORT.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true')
    for k in ('capture','report','bundle','out','v4'):p.add_argument('--'+k)
    a=p.parse_args();selftest()
    if not a.self_test:
        require(all(getattr(a,k) for k in ('capture','report','bundle','out','v4')),'missing path');run(a)
