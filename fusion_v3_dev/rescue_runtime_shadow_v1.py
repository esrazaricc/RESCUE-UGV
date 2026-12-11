#!/usr/bin/env python3
"""Read-only offline adapter for the original ARZU_PERCEPTION_RUNTIME_V1.
No ROS, no motor outputs, no model or config changes on disk. No training.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

PINNED = {
    'perception_runtime.py':'17c77d7e0e95165e218627f64daa234628309d4a69995bb4a50cf3ea36317c88',
    'edge_pipeline.py':'3b7f25067e738904039519a1b62dfbcc98323e14dee5369d1717b180b33bc6ac',
    'config.json':'26d76415aff1bd1b3e640015b599646194e369298c0466a27cf1184454de2f61',
    'tools/reference/fusion_v3_esra.py':'56d3d987102cd2c70e62b5baf002b77301b9de99435dbdabda565a59086f36b3',
    'models/v4_kara_320.onnx':'97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5',
    'models/hava_yolo11n_640.onnx':'2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70',
}
SENSORS=('rgb','thermal','depth')

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def json_read(p): return json.loads(p.read_text(encoding='utf-8'))

def verify_package(root):
    for p,h in PINNED.items(): require(sha(root/p)==h,'PACKAGE_HASH_MISMATCH '+p)

def import_exact(root):
    verify_package(root)
    sys.path.insert(0,str(root))
    import perception_runtime as pr
    import edge_pipeline
    require(Path(pr.__file__).resolve()==root/'perception_runtime.py','wrong runtime import')
    require(Path(edge_pipeline.__file__).resolve()==root/'edge_pipeline.py','wrong edge import')
    spec=importlib.util.spec_from_file_location('shadow_old_fusion',root/'tools/reference/fusion_v3_esra.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    class ShadowRuntime(pr.PerceptionRuntime):
        def _ground(self,dets,T,D,cfg):
            self.raw_boxes=dets
            return super()._ground(dets,T,D,cfg)
        def _aerial(self,dets,T,D,cfg):
            self.raw_boxes=dets
            return super()._aerial(dets,T,D,cfg)
    return pr,old,ShadowRuntime

def iou(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    inter=float(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod())
    union=float(np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod())-inter
    return inter/union if union>0 else 0.

def box_compare(new,old):
    # Full-precision raw RGB boxes; no dependency on frame-local candidate IDs.
    if not new or not old:
        return {'new':len(new),'reference':len(old),'matched':0,'max_box_error_px':None,'max_conf_error':None,'within_tolerance':len(new)==len(old)}
    costs=np.array([[np.max(np.abs(np.array(a['xyxy'])-np.array(b['xyxy']))) for b in old] for a in new])
    ii,jj=linear_sum_assignment(costs)
    errors=[float(costs[i,j]) for i,j in zip(ii,jj)]
    ce=[abs(float(new[i]['confidence'])-float(old[j]['confidence'])) for i,j in zip(ii,jj)]
    return {'new':len(new),'reference':len(old),'matched':sum(x<=.1 and y<=.001 for x,y in zip(errors,ce)),
            'max_box_error_px':max(errors),'max_conf_error':max(ce),
            'within_tolerance':len(new)==len(old) and max(errors)<=.1 and max(ce)<=.001}

def validate_out(out):
    require(out['motion_authorized'] is False and out['registration_validated'] is False,'unsafe result flags')
    require(all(c['position_world_m'] is None and c['position_map_m'] is None for c in out['candidates']),'unexpected coordinates')
    json.dumps(out,allow_nan=False)

def read_capture(root,name,count):
    d=json_read(root/name)
    if name=='STATIONARY_CAPTURE.json':
        require(d['model_sha256']==PINNED['models/v4_kara_320.onnx'] and d['confidence']==.5 and d['nms_iou']==.45,'ground reference profile mismatch')
    require(d['completed']==count and len(d['samples'])==count,'capture count mismatch')
    stamps=set()
    for i,r in enumerate(d['samples']):
        stamp=r['stamps_ns']['rgb']
        require(stamp not in stamps and all(r['stamps_ns'][s]==stamp for s in SENSORS),'capture stamps invalid')
        stamps.add(stamp)
        f=root/r['file']; require(f.resolve().parent==root.resolve(),'capture path invalid')
        with np.load(f,allow_pickle=False) as z: a={s:z[s] for s in SENSORS}
        if 'rgb_sha256' in r: require(hashlib.sha256(a['rgb'].tobytes()).hexdigest()==r['rgb_sha256'],'RGB hash mismatch')
        yield r,a

def triplet_hash(a):
    h=hashlib.sha256()
    for s in SENSORS:
        x=a[s];h.update(str((x.shape,x.dtype)).encode());h.update(x.tobytes())
    return h.hexdigest()

def run_infer(rt,source,stamps,a,nms=None):
    cfg=rt.cfg[source]['rgb']; original=cfg['nms_iou']
    try:
        if nms is not None: cfg['nms_iou']=nms
        out=rt.infer(source,stamps['rgb'],sensor_stamps_ns=stamps,**a)
        validate_out(out)
        return out,list(rt.raw_boxes)
    finally: cfg['nms_iou']=original

def legacy_thermal(old,a,dets):
    ev=old.evidence_v3(a['depth'],a['thermal'],dets)
    require(len(dets)==len(ev['candidates']),'legacy evidence count')
    return [b for b,r in zip(dets,ev['candidates']) if r['warm_pixels_in_box']>=12 and r['warm_box_fraction']>=.03]

def ground_row(rt,old,r,a):
    default,_=run_infer(rt,'ground',r['stamps_ns'],a)
    compat,raw=run_infer(rt,'ground',r['stamps_ns'],a,.45)
    require(all(compat['sensor_status'][s]=='ok' for s in SENSORS),'unexpected ground sensor status')
    accepted=legacy_thermal(old,a,raw)
    # Runtime V1's native thermal rule stays unchanged even in the compatibility RGB run.
    # Only the separate legacy filter below defines the legacy thermal output.
    return {'stamp_ns':r['stamps_ns']['rgb'],'triplet_sha256':triplet_hash(a),'default':default,
            'compatibility_rgb_run':compat,'legacy_thermal_boxes':accepted,
            'rgb_comparison':box_compare(raw,r['rgb_boxes']),
            'thermal_comparison':box_compare(accepted,r['thermal_boxes']),
            'warm_pixels_300_318K':int(np.count_nonzero((a['thermal']>=30000)&(a['thermal']<=31800)))}

def aerial_row(rt,r,a,ref):
    out,raw=run_infer(rt,'aerial',r['stamps_ns'],a)
    require(all(out['sensor_status'][s]=='ok' for s in SENSORS),'unexpected aerial sensor status')
    reference=[c['rgb_box'] for c in ref['candidates'] if c['rgb_support']]+ref['rgb_only_boxes']
    actual=[c for c in out['candidates'] if c['status']=='RGB_THERMAL_MATCHED']
    refpairs=[c for c in ref['candidates'] if c['rgb_support']]
    pair_details=[]
    for c in refpairs:
        options=sorted([(iou(n['bbox_xyxy'],c['rgb_box']['xyxy']),n) for n in actual],key=lambda x:x[0],reverse=True)
        if options and options[0][0]>.5:
            overlap,n=options[0]
            pair_details.append({'reference_id':c['candidate_id'],'runtime_id':n['candidate_id'],
             'rgb_iou':overlap,'thermal_bbox_iou':iou(n['evidence']['thermal_bbox_xyxy'],c['bbox_uv']),
             'runtime_thermal_pixels':n['evidence']['thermal_pixels'],'reference_warm_pixels':c['warm_pixels'],
             'runtime_thermal_support':n['thermal_support'],'runtime_depth_valid':n['depth_valid']})
    pairs_ok=(len(actual)==len(refpairs)==len(pair_details) and len({p['runtime_id'] for p in pair_details})==len(actual)
              and all(p['thermal_bbox_iou']>=.5 for p in pair_details))
    return {'stamp_ns':r['stamps_ns']['rgb'],'triplet_sha256':triplet_hash(a),'runtime':out,
            'rgb_comparison':box_compare(raw,reference),'reference_pairs':ref['paired_count'],
            'runtime_pairs':len(actual),'pair_association_agrees':pairs_ok,'pair_details':pair_details}

def pilot_rows(rt,p):
    with zipfile.ZipFile(p) as z:
        records=[json.loads(x) for x in z.read('manifest.jsonl').splitlines() if x.strip()]
        require(len(records)==5,'expected pilot V2 with 5 rows')
        for r in records:
            a={s:np.load(io.BytesIO(z.read(r['modalities'][s]['file'])),allow_pickle=False) for s in SENSORS}
            stamps={s:r['modalities'][s]['stamp_ns'] for s in SENSORS}
            require(hashlib.sha256(str(a['rgb'].shape).encode()+a['rgb'].tobytes()).hexdigest()==r['modalities']['rgb']['image_sha256'],'pilot RGB hash')
            out,_=run_infer(rt,'ground',stamps,a)
            require(all((out['sensor_status'][s]=='stamp_mismatch')==(stamps[s]!=stamps['rgb']) for s in SENSORS),'pilot stamp status mismatch')
            yield {'episode':r['episode_id'],'sample_id':r['sample_id'],'expert_action':r['expert_action'],
                   'offset_ns':{s:stamps[s]-stamps['rgb'] for s in SENSORS},'runtime':out}

def selftest(pr,old,cls,root):
    # Pure CPU logic test, simulated detector outputs; not ONNX inference.
    class Fake:
        name='test';sha256='test';providers=['test']
        def __init__(self,boxes):self.boxes=boxes
        def detect(self,*args):return self.boxes
    rt=cls.__new__(cls);rt.cfg=json_read(root/'config.json')
    box={'xyxy':[10.,10.,30.,30.],'confidence':.9}
    rt.models={'ground':Fake([box]),'aerial':Fake([])}
    a={'rgb':np.zeros((240,320,3),np.uint8),'thermal':np.full((240,320),29315,np.uint16),'depth':np.ones((240,320),np.float32)}
    a['thermal'][10:14,10:14]=30500
    st=dict.fromkeys(SENSORS,100)
    default,_=run_infer(rt,'ground',st,a)
    assert default['candidates'][0]['thermal_support'] is False
    assert len(legacy_thermal(old,a,[box]))==1
    compat,_=run_infer(rt,'ground',st,a,.45)
    assert compat['thresholds']['nms_iou']==.45 and rt.cfg['ground']['rgb']['nms_iou']==.30
    stale=st|{'thermal':0};out,_=run_infer(rt,'ground',stale,a)
    assert out['sensor_status']['thermal']=='stamp_mismatch' and out['candidates'][0]['thermal_support'] is None
    assert box_compare([box],[box])['within_tolerance'] and not box_compare([], [box])['within_tolerance']
    assert not box_compare([box],[box|{'confidence':.8}])['within_tolerance']
    rt.models['ground']=Fake([]);out,_=run_infer(rt,'ground',st,a)
    assert out['candidate_count']==0 and np.any(a['thermal']>=30000)
    assert iou([0,0,10,10],[0,0,10,10])==1 and iou([0,0,1,1],[2,2,3,3])==0
    print('RUNTIME_SHADOW_LOGIC_SELFTEST_OK 8',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);p.add_argument('--ground',type=Path);p.add_argument('--aerial',type=Path);p.add_argument('--pilot',type=Path);p.add_argument('--out',type=Path);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    root=args.runtime.resolve();pr,old,cls=import_exact(root);selftest(pr,old,cls,root)
    if args.self_test:return
    require(all(x is not None for x in (args.ground,args.aerial,args.pilot,args.out)),'ground/aerial/pilot/out required')
    import onnxruntime as ort
    import scipy,PIL
    report={'status':'RUNTIME_SHADOW_REPLAY_COMPLETE','versions':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'pillow':PIL.__version__,'onnxruntime':ort.__version__},
            'package_hashes':PINNED,'motion_authorized':False,'registration_validated':False,'localization_validated':False,
            'limitations':['offline replay; no ROS or movement','ground compatibility output uses old thermal filter outside original runtime; V1 native thermal status remains unchanged','no independent accuracy labels or threshold tuning','aerial associations compared geometrically; not identical thermal grouping or identity proof','pilot exact source stamps preserved; not a training test','runtime localization_ready is local evidence only; not validated coordinates']}
    rt=cls(root/'config.json',sources=('ground',));report['ground_model']=rt.model_info()
    ground=list(ground_row(rt,old,r,a) for r,a in read_capture(args.ground,'STATIONARY_CAPTURE.json',20));report['ground']=ground
    pilot=list(pilot_rows(rt,args.pilot));report['pilot']=pilot
    print('GROUND_REPLAY',len(ground),'PILOT',len(pilot),flush=True);del rt
    rt=cls(root/'config.json',sources=('aerial',));report['aerial_model']=rt.model_info()
    ref=json_read(args.aerial/'AERIAL_RGB_REPLAY.json');require(ref['model_sha256']==PINNED['models/hava_yolo11n_640.onnx'] and ref['confidence']==.1 and ref['nms_iou']==.3,'reference model/profile mismatch')
    require(ref['source_sha256']==sha(args.aerial/'AERIAL_CANDIDATES_V1.json'),'aerial capture reference hash mismatch')
    refs={r['stamp_ns']:r for r in ref['samples']};require(len(refs)==5,'reference frame count')
    aerial=list(aerial_row(rt,r,a,refs[r['stamps_ns']['rgb']]) for r,a in read_capture(args.aerial,'AERIAL_CANDIDATES_V1.json',5));report['aerial']=aerial
    s={'ground_frames':len(ground),'ground_unique_triplets':len({r['triplet_sha256'] for r in ground}),
       'ground_rgb_agreement':sum(r['rgb_comparison']['within_tolerance'] for r in ground),'ground_legacy_thermal_agreement':sum(r['thermal_comparison']['within_tolerance'] for r in ground),
       'aerial_frames':len(aerial),'aerial_unique_triplets':len({r['triplet_sha256'] for r in aerial}),'aerial_rgb_agreement':sum(r['rgb_comparison']['within_tolerance'] for r in aerial),
       'aerial_pair_agreement':sum(r['pair_association_agrees'] for r in aerial),'aerial_pairs':sum(r['runtime_pairs'] for r in aerial),
       'pilot_frames':len(pilot),'pilot_thermal_stamp_mismatch':sum(r['runtime']['sensor_status']['thermal']=='stamp_mismatch' for r in pilot),
       'ground_default_median_total_ms':statistics.median(r['default']['latency_ms']['total'] for r in ground),
       'aerial_median_total_ms':statistics.median(r['runtime']['latency_ms']['total'] for r in aerial)}
    report['summary']=s
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(s,indent=2));print(report['status'],args.out,flush=True)

if __name__=='__main__': main()
