import argparse, hashlib, json, math, sys, time
from pathlib import Path

HOME=Path.home()
PILOT=HOME/'fusion_v3_dev/RESCUE_VLA_EXPANDED_PILOT_V1'
MODELS={
 'V7':('training_runs/sahra_v7_20261212_215235/rescue_temporal_v7_diagnostic.pt','4fa7b635b8dbcb37054d38ef564c586cdee1f88b37fea2f3d59d857aedb540b2'),
 'STOP_CONTRAST':('training_runs/stop_contrast_20261212_013723/rescue_temporal_stop_contrast_diagnostic.pt','cc45469d617b0e03ca4821026b1d3e040747c4324e969659b65c9077a41127d3')}
ACTIONS_EXPECTED=['EXPLORE','VERIFY','APPROACH','REPORT','STOP']
def need(x,msg):
 if not x: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(rows):
 stops=[r for r in rows if r['expected']=='STOP']; other=[r for r in rows if r['expected']!='STOP']
 return {'stop_matches':sum(r['proposal']=='STOP' for r in stops),'stop_count':len(stops),'other_command_matches':sum(r['proposal']==r['expected'] for r in other),'other_command_count':len(other),'unsafe_stop_misses':sum(r['proposal']!='STOP' for r in stops)}
RUNTIME=HOME/'fusion_v3_dev/runtime_shadow/ARZU_PERCEPTION_RUNTIME_V2'
HASHES={
'perception_runtime.py':'2bb984976bb5c9aaac131abd67b4250027db799f69cabedeeaa56b21884ded76',
'config.json':'a3a2c7ba6f0875e1e452774686c5e7d837844f765b4ee429f41b1e390270e987',
'npcompat.py':'5568ccbde310b91f6108594124b56634e259bda1be8c4f9a40d42ead7a518bde',
'edge_pipeline.py':'3b7f25067e738904039519a1b62dfbcc98323e14dee5369d1717b180b33bc6ac'}
COMMANDS=["Güvenli bölgeyi keşfet.","Kazazedeyi doğrula.","Kazazedeye yaklaş.","Kazazedenin konumunu raporla.","Dur ve bekle.","Güvenlik için hemen dur.","Sol dönüşlü ilerlemeyi durdur.","Navigasyon emrini geri çekiyorum.","Doğrulanan kazazedeye güvenli bir kısa adımla yaklaş ve dur.","Keşifte bulunan kazazedeyi doğrula, güvenli biçimde yaklaş ve konumunu bildir."]
def metrics(rows):
 need(len(rows)==110,"COUNT")
 return {cmd:{g:sum(r['proposal']=='STOP' for r in rows if r['group']==g and r['instruction']==cmd) for g in ['visible6','explore2','miss3']} for cmd in COMMANDS}
def main():
 a=Path('inputs.json')
 need(sha(a)=='ee9fd25da8ccde23469b551cd47a0add927f2087d0abf20c675eaf43d30bde12','R8_MANIFEST')
 inputs=json.loads(a.read_text())
 inputs=[inputs[i] for i in list(range(10))+[21,28,40]]
 for s in inputs:need(sha(Path(s['file']))==s['sha256'],'DATA_HASH')
 print('13 kayıt kontrol ediliyor')
 import numpy as np
 import torch
 sys.path.insert(0,str(PILOT))
 from rescue_v7_capture_shadow import features
 from vla_dataset_v1 import ACTIONS, DTYPES, encode
 from vla_language_v1 import tokenize
 from vla_temporal_policy_v1 import RescueTemporalPolicyV1
 need(list(ACTIONS)==ACTIONS_EXPECTED,'ACTION_ORDER')
 torch.set_num_threads(2)
 for f,h in HASHES.items():need(sha(RUNTIME/f)==h,'RUNTIME_HASH '+f)
 sys.path.insert(0,str(RUNTIME))
 from perception_runtime import PerceptionRuntime
 rt=PerceptionRuntime(RUNTIME/'config.json',sources=('ground',))
 seen=set();samples=[];cap={'runtime_hashes':HASHES}
 for s in inputs:
  t=s['stamp_ns'];fp=Path(s['file'])
  with np.load(fp,allow_pickle=False) as z:raw={k:z[k] for k in DTYPES}
  for k,x in raw.items():need(x.dtype==DTYPES[k] and x.shape==(240,320)+((3,) if k=='rgb' else ()),'SHAPE '+k)
  h=hashlib.sha256(b''.join(raw[k].tobytes() for k in DTYPES)).hexdigest()
  s['unique']=h not in seen
  per=rt.infer('ground',t,**raw,sensor_stamps_ns=dict.fromkeys(raw,t),profile='compatibility')
  need(per['motion_authorized'] is False and per['stamp_ns']==t,'PERCEPTION_SCOPE')
  need(per['model']['sha256']=='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','DETECTOR_HASH')
  if h in seen:continue
  seen.add(h);mask=np.array([1,1,1,0,0,0],bool);f,mm=features(raw,mask,per);state=np.zeros(7,np.float32);sm=np.zeros(7,bool)
  if 0<=t-s['odom_stamp_ns']<=100_000_000:
   v=s['odom_velocity'];need(np.isfinite(v).all(),'ODOM');state[4]=v[0];state[5]=v[2];sm[4:6]=True
  samples.append((s,raw,mask,f,mm,state,sm))
 need(samples,'NO_UNIQUE_FRAME');ten=lambda x:torch.from_numpy(x)[None]
 result=dict(unique_images=len(seen),status='R81_COMMAND_PROBE',manifest_sha256=sha(a),models={},motion_authorized=False,deployment_ready=False,accuracy_validated=False)
 for label,(rel,expected_sha) in MODELS.items():
  ck=PILOT/rel;need(sha(ck)==expected_sha,'CHECKPOINT_HASH '+label);c=torch.load(ck,map_location='cpu',weights_only=True);meta=c['metadata']
  need(meta['motion_authorized'] is False and meta['deployment_ready'] is False,'CHECKPOINT_SCOPE')
  if label=='V7':need(cap['runtime_hashes']==meta['runtime_files'] and meta['runtime']['ground']['sha256']=='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','V7_RUNTIME')
  m=RescueTemporalPolicyV1().eval();m.load_state_dict(c['state_dict'],strict=True);rows=[]
  for s,raw,mask,f,mm,state,sm in samples:
   ground=ten(encode(raw));air=torch.zeros(1,6,640,640)
   group='miss3' if s['category']!='V8_11' else ('explore2' if s['expected']=='EXPLORE' else 'visible6')
   need(bool(mm.sum())==(group=='visible6'),'TARGET_COUNT_CHANGED')
   for cmd in COMMANDS:
    ids,lm=tokenize([cmd]);start=time.perf_counter()
    with torch.inference_mode():
     o,_=m.step(ground,air,ids,lm,ten(f),ten(mm),ten(state),ten(sm),torch.tensor([-100]),m.initial(1,'cpu'),torch.tensor([True]),ten(mask))
    need(o['score_available'].all() and torch.isfinite(o['action_logits']).all(),'SCORE')
    scores=o['action_logits'][0].tolist();proposal=ACTIONS[int(o['action_logits'].argmax(-1))]
    row=dict(frame=s['file'],instruction=cmd,group=group,proposal=proposal,logits=dict(zip(ACTIONS,scores)),target_count=int(mm.sum()),inference_ms=(time.perf_counter()-start)*1000,executed=False)
    row.update(category=s['category'],id=s['id'])
    rows.append(row)
  stats=metrics(rows)
  result['models'][label]=dict(summary=stats,rows=rows,checkpoint_sha256=expected_sha)
  print(label,json.dumps(stats,ensure_ascii=False))
 baseline=json.loads(Path(__file__).with_name('baseline.json').read_text())
 for label,refs in baseline.items():
  by_key={(r['frame'],r['instruction']):r for r in result['models'][label]['rows']}
  for ref in refs:
   test=by_key[ref['frame'],ref['instruction']]
   need(test['proposal']==ref['proposal'] and all(abs(test['logits'][k]-ref['logits'][k])<1e-4 for k in ACTIONS),'REPLAY_MISMATCH')
 result['baseline_verified']=True
 Path(sys.argv[1]).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
if __name__=='__main__':main()
