#!/usr/bin/env python3
"""Read-only V4 -> provisional spatial feature adapter. No actuation or VLA inference.
The old 27-column layout is retained, with a separate per-field validity mask.
That mask is NOT supported by the existing ONNX policy: do not feed this packet
into it as if it were a fully compatible training input.
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

FEATURES = ('air_present','ground_present','air_map_present','ground_map_present',
 'air_x','air_y','ground_x','ground_y','ground_z','air_extent_x','air_extent_y','air_extent_z',
 'air_warm_fraction','air_valid_fraction','air_rgb_observed','air_rgb_supported','air_rgb_conf','air_rgb_iou',
 'ground_rgb_conf','ground_warm_fraction','ground_valid_fraction','ground_local_continuity',
 'ground_depth','ground_age','air_ground_separation','association_ambiguous','association_provisional')
MAX_TARGETS = 16
MAX_AGE_NS = 500_000_000

def require(ok, msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def adapt(ground, aerial):
    gt, at = ground['stamp_ns'], aerial['stamp_ns']
    require(type(gt) is int and type(at) is int and 0 <= at-gt <= MAX_AGE_NS,'Invalid cross-source timing')
    features=np.zeros((MAX_TARGETS,len(FEATURES)),np.float32)
    valid=np.zeros_like(features,dtype=bool)
    mm=np.zeros(MAX_TARGETS,bool)
    slots=[]; review=[]
    for source,r in [('aerial',aerial),('ground',ground)]:
        require(r['source']==source and r['motion_authorized'] is False,'Source/authorization mismatch')
        require(r['registration_validated'] is False,'Unexpected registration state')
        require(r['candidate_count']==len(r['candidates']),'Candidate count mismatch')
        seen=set()
        for c in r['candidates']:
            cid=c['candidate_id'];require(cid not in seen,'Duplicate candidate ID');seen.add(cid)
            eligible=(c['status']==('RGB_THERMAL_MATCHED' if source=='aerial' else 'RGB_THERMAL_CANDIDATE') and all(c[k] is True for k in ('rgb_support','thermal_support','depth_valid','localization_ready')) and all(r['sensor_status'].get(k)=='ok' for k in ('rgb','thermal','depth')))
            if not eligible:
                review.append({'source':source,'reason':'not_multimodal_ready','candidate':c});continue
            require(len(slots)<MAX_TARGETS,'Target capacity exceeded; no silent truncation')
            i=len(slots);mm[i]=True
            def setv(name,v):
                require(math.isfinite(float(v)),f'Nonfinite {name}')
                j=FEATURES.index(name);features[i,j]=v;valid[i,j]=True
            def score(name,v):
                require(v is not None and 0<=float(v)<=1,f'Invalid {name}');setv(name,v)
            air=source=='aerial'
            setv('air_present',int(air));setv('ground_present',int(not air))
            # Map position is not certified by this V4 API. No cross-sensor merge.
            setv('air_map_present',0);setv('ground_map_present',0)
            setv('association_provisional',0)
            if air:
                setv('air_rgb_observed',1);setv('air_rgb_supported',1)
                score('air_rgb_conf',c['confidence'])
            else:
                score('ground_rgb_conf',c['confidence'])
                setv('ground_age',(at-gt)/MAX_AGE_NS)
            slots.append({'slot':i,'source':source,'candidate_id':cid,
              'persistent_target_id':None,'map_position':None,'association_status':'UNRESOLVED_NO_VALIDATED_MAP',
              'known_fields':[k for k,v in zip(FEATURES,valid[i]) if v],
              'unknown_fields':[k for k,v in zip(FEATURES,valid[i]) if not v],
              'native_v4_candidate':c,'motion_authorized':False})
    require(np.isfinite(features).all(),'Nonfinite features')
    return {'schema':'rescue_v4_memory_partial_v1','stamp_ns':at,'ground_stamp_ns':gt,
      'cross_source_age_ms':(at-gt)/1e6,'feature_names':list(FEATURES),'features':features.tolist(),
      'feature_valid':valid.tolist(),'mm':mm.tolist(),'active_slots':int(mm.sum()),
      'slots':slots,'review_candidates':review,'ground_thermal_hypotheses':ground.get('thermal_hypotheses'),
      'cross_sensor_links':0,'registration_validated':False,'legacy_vla_input_ready':False,
      'motion_authorized':False}

def self_test():
    def c(cid,status,ready=True):
        return dict(candidate_id=cid,status=status,confidence=.8,rgb_support=True,thermal_support=ready,depth_valid=ready,localization_ready=ready,position_map_m=None)
    def r(s,cs,t=100):
        return dict(source=s,stamp_ns=t,motion_authorized=False,registration_validated=False,candidate_count=len(cs),candidates=cs,sensor_status=dict(rgb='ok',thermal='ok',depth='ok'))
    g=r('ground',[c('g1','RGB_THERMAL_CANDIDATE')]);a=r('aerial',[c('a'+str(i),'RGB_THERMAL_MATCHED') for i in range(3)]+[c('a3','RGB_ONLY_CANDIDATE',False)])
    p=adapt(g,a);assert p['active_slots']==4 and len(p['review_candidates'])==1
    assert p['cross_sensor_links']==0 and not p['legacy_vla_input_ready']
    assert all(s['map_position'] is None for s in p['slots'])
    assert not any(v[FEATURES.index('air_x')] or v[FEATURES.index('ground_x')] for v in p['feature_valid'])
    assert not any(v[FEATURES.index('ground_warm_fraction')] for v in p['feature_valid'])
    assert p['features'][0][FEATURES.index('air_rgb_conf')]>0
    assert not any(any(row) for row in p['feature_valid'][4:])
    assert adapt(r('ground',[]),r('aerial',[]))['active_slots']==0
    for badg,bada in [(r('ground',[],101),a),(r('ground',[],0),r('aerial',[],MAX_AGE_NS+1)),(g,r('aerial',[c(str(i),'RGB_THERMAL_MATCHED') for i in range(17)]))]:
        try: adapt(badg,bada)
        except ValueError: pass
        else: raise AssertionError('unsafe input accepted')
    a['sensor_status']['thermal']='missing';assert adapt(g,a)['active_slots']==1
    print('ADAPTER_SELFTEST_PASS')

def run(a):
    runtime=Path(a.runtime).resolve();capture=Path(a.capture).resolve();alt=Path(a.aerial_model).resolve();out=Path(a.out).resolve()
    require(not out.exists(),'Output already exists');out.mkdir(parents=True)
    sys.path.insert(0,str(runtime))
    from perception_runtime import PerceptionRuntime
    from vla_dataset_v1 import Capture
    cfg=json.loads((runtime/'config.json').read_text())
    cfg['ground']['model']['path']=str((runtime/cfg['ground']['model']['path']).resolve())
    digest=sha(alt)
    require(digest=='6a53d8f2493ef89778b9167338286f93d7c77b81fafb989e5fdd46cc1e4dc47c','Unexpected aerial model hash')
    cfg['aerial']['model'].update(name='FP32_320',path=str(alt),sha256=digest,imgsz=320)
    config=out/'config.json';config.write_text(json.dumps(cfg,indent=2))
    cap=Capture(capture);rt=PerceptionRuntime(config)
    info=rt.model_info();require(all(m['providers']==['CPUExecutionProvider'] for m in info.values()),'Unexpected execution provider')
    rows=[];unique=set();last=None
    for idx,row in enumerate(cap.rows):
        t=row['aerial_stamp_ns'];require(last is None or t>last,'Nonmonotonic capture');last=t
        inputs={};stamps={};h=hashlib.sha256()
        for s in ('ground','aerial'):
            fn=row[s+'_file'];stamp=row[s+'_stamp_ns'];record=cap.indices[s][fn]
            raw=cap.raw(s,fn);ss=record['stamps_ns']
            require(all(ss[k]==stamp for k in ('rgb','thermal','depth')),'Non-exact modality sync')
            for k in ('rgb','thermal','depth'):h.update(raw[k].tobytes())
            inputs[s]=raw;stamps[s]=ss
        digest=h.hexdigest();unique.add(digest)
        start=time.perf_counter()
        g=rt.infer('ground',row['ground_stamp_ns'],**inputs['ground'],sensor_stamps_ns=stamps['ground'])
        air=rt.infer('aerial',t,**inputs['aerial'],sensor_stamps_ns=stamps['aerial'])
        p=adapt(g,air);p.update(row_index=idx,sensor_sha256=digest,ground_file=row['ground_file'],aerial_file=row['aerial_file'],elapsed_ms=(time.perf_counter()-start)*1000)
        (out/f'row_{idx:03d}.json').write_text(json.dumps({'packet':p,'ground':g,'aerial':air},indent=2,allow_nan=False))
        summary=dict(row=idx,ground_candidates=g['candidate_count'],aerial_candidates=air['candidate_count'],active_slots=p['active_slots'],review_candidates=len(p['review_candidates']),valid_fields_per_slot=[len(s['known_fields']) for s in p['slots']],cross_source_age_ms=p['cross_source_age_ms'],elapsed_ms=p['elapsed_ms'])
        rows.append(summary);print('ADAPTER_ROW',json.dumps(summary),flush=True)
    require(rows,'Empty capture')
    report=dict(status='V4_MEMORY_PARTIAL_ADAPTER_COMPLETE',models=info,capture_manifest_sha256=hashlib.sha256(cap.read('VLA_CAPTURE_V1.json')).hexdigest(),rows=len(rows),unique_joint_inputs=len(unique),rows_summary=rows,feature_names=list(FEATURES),legacy_vla_input_ready=False,registration_validated=False,independent_accuracy_validated=False,motion_authorized=False,limitations=['Partial old-layout projection only; per-feature validity mask not supported by current ONNX policy.','V4 native thermal/depth fractions retained in evidence, not substituted for legacy features.','No map projection, target identity, cross-source merge, training or execution.','Replay, not continuous live processing.'])
    (out/'REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(report['status']);print('REPORT',out/'REPORT.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--runtime');p.add_argument('--capture');p.add_argument('--aerial-model');p.add_argument('--out');a=p.parse_args()
    if a.self_test:self_test()
    else:
        if not all((a.runtime,a.capture,a.aerial_model,a.out)):p.error('runtime, capture, aerial-model and out are required')
        run(a)
