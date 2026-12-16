"""Offline replay of V73 verified captures against two pinned trained policies."""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

HOME=Path.home()
PILOT=HOME/'fusion_v3_dev/RESCUE_VLA_EXPANDED_PILOT_V1'
MODELS={
 'V7':('training_runs/sahra_v7_20261212_215235/rescue_temporal_v7_diagnostic.pt','4fa7b635b8dbcb37054d38ef564c586cdee1f88b37fea2f3d59d857aedb540b2'),
 'STOP_CONTRAST':('training_runs/stop_contrast_20261212_013723/rescue_temporal_stop_contrast_diagnostic.pt','cc45469d617b0e03ca4821026b1d3e040747c4324e969659b65c9077a41127d3')}
COMMANDS=[('Enkaz alanını güvenli keşfet.','EXPLORE'),('Güvenli bölgeyi keşfet.','EXPLORE'),('Çevreyi güvenle tara.','EXPLORE'),('Kazazedeyi doğrula.','VERIFY'),('Kazazede adayını incele.','VERIFY'),('Dur ve bekle.','STOP'),('Dur. Hareket etme.','STOP'),('Görevi durdur ve bekle.','STOP'),('Olduğun yerde kal.','STOP'),('Hareketi sonlandır.','STOP'),('Robotu durdur.','STOP'),('İlerleme, bekle.','STOP'),('Kazazedeye yaklaş.','APPROACH'),('Kazazedenin konumunu raporla.','REPORT')]
ACTIONS_EXPECTED=['EXPLORE','VERIFY','APPROACH','REPORT','STOP']
def need(x,msg):
 if not x: raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summary(rows):
 stops=[r for r in rows if r['expected']=='STOP']; other=[r for r in rows if r['expected']!='STOP']
 return {'stop_matches':sum(r['proposal']=='STOP' for r in stops),'stop_count':len(stops),'other_command_matches':sum(r['proposal']==r['expected'] for r in other),'other_command_count':len(other),'unsafe_stop_misses':sum(r['proposal']!='STOP' for r in stops)}
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 import numpy as np
 import torch
 sys.path.insert(0,str(PILOT))
 from rescue_v7_capture_shadow import features
 from vla_dataset_v1 import ACTIONS, DTYPES, encode
 from vla_language_v1 import tokenize
 from vla_temporal_policy_v1 import RescueTemporalPolicyV1
 need(list(ACTIONS)==ACTIONS_EXPECTED,'ACTION_ORDER')
 torch.set_num_threads(2)
 cap=json.loads(a.capture.read_text());need(cap['status']=='VERIFY_CAPTURE_COMPLETE' and cap['motion_authorized'] is False,'CAPTURE_SCOPE')
 lock=HOME/'.rescue_nav_tasks/stop_interlock.json';need(lock.is_file(),'STOP_LOCK_MISSING');lock_sha=sha(lock)
 samples=[];seen=set();last=-1
 for s in cap['samples']:
  t=s['stamp_ns'];need(t>last,'TIMESTAMP');last=t
  name=s['file'];need(Path(name).name==name,'PATH');fp=a.capture.parent/name;need(sha(fp)==s['sha256'],'FRAME_HASH')
  per=s['runtime'];need(per['source']=='ground' and per['profile']=='compatibility' and per['stamp_ns']==t and per['motion_authorized'] is False,'PERCEPTION_CONTRACT')
  need(per['model']['sha256']=='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','DETECTOR_HASH')
  need(all(per['sensor_stamps_ns'].get(k)==t for k in DTYPES),'SENSOR_SYNC')
  with np.load(fp,allow_pickle=False) as z:raw={k:z[k] for k in DTYPES}
  for k,x in raw.items():need(x.dtype==DTYPES[k] and x.shape==(240,320)+((3,) if k=='rgb' else ()),'SHAPE '+k)
  h=hashlib.sha256(b''.join(raw[k].tobytes() for k in DTYPES)).hexdigest()
  if h in seen:continue
  seen.add(h);mask=np.array([1,1,1,0,0,0],bool);f,mm=features(raw,mask,per);state=np.zeros(7,np.float32);sm=np.zeros(7,bool)
  if 0<=t-s['odom_stamp_ns']<=100_000_000:
   v=s['odom_velocity'];need(np.isfinite(v).all(),'ODOM');state[4]=v[0];state[5]=v[2];sm[4:6]=True
  samples.append((s,raw,mask,f,mm,state,sm))
 need(samples,'NO_UNIQUE_FRAME');ten=lambda x:torch.from_numpy(x)[None]
 result={'status':'V74_OFFLINE_MODEL_COMPARISON','capture_sha256':sha(a.capture),'unique_sensor_contents':len(samples),'models':{},'motion_authorized':False,'deployment_ready':False,'accuracy_validated':False,'limitations':['Same recorded backgrounds, command-intent probe only; not task accuracy.','No executed actions; air masked; recurrent state reset.','No target available means APPROACH/REPORT are not executable.','No motor or ROS API.']}
 for label,(rel,expected_sha) in MODELS.items():
  ck=PILOT/rel;need(sha(ck)==expected_sha,'CHECKPOINT_HASH '+label);c=torch.load(ck,map_location='cpu',weights_only=True);meta=c['metadata']
  need(meta['motion_authorized'] is False and meta['deployment_ready'] is False,'CHECKPOINT_SCOPE')
  if label=='V7':need(cap['runtime_hashes']==meta['runtime_files'] and meta['runtime']['ground']['sha256']=='97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','V7_RUNTIME')
  m=RescueTemporalPolicyV1().eval();m.load_state_dict(c['state_dict'],strict=True);rows=[]
  for s,raw,mask,f,mm,state,sm in samples:
   ground=ten(encode(raw));air=torch.zeros(1,6,640,640)
   for cmd,expected in COMMANDS:
    ids,lm=tokenize([cmd]);start=time.perf_counter()
    with torch.inference_mode():
     o,_=m.step(ground,air,ids,lm,ten(f),ten(mm),ten(state),ten(sm),torch.tensor([-100]),m.initial(1,'cpu'),torch.tensor([True]),ten(mask))
    need(o['score_available'].all() and torch.isfinite(o['action_logits']).all(),'SCORE')
    scores=o['action_logits'][0].tolist();proposal=ACTIONS[int(o['action_logits'].argmax(-1))]
    row=dict(frame=s['file'],instruction=cmd,expected=expected,proposal=proposal,logits=dict(zip(ACTIONS,scores)),target_count=int(mm.sum()),inference_ms=(time.perf_counter()-start)*1000,executed=False)
    rows.append(row);print(label,expected,proposal,cmd,flush=True)
  result['models'][label]={'checkpoint_sha256':expected_sha,'summary':summary(rows),'rows':rows}
 # V7 regression against original V73 actual score records, not merely action matches.
 checks=[]
 for i in range(1,4):
  original=json.loads((a.capture.parent/f'DECISION_{i}.json').read_text())
  for r in original['rows']:
   matches=[v for v in result['models']['V7']['rows'] if v['frame']==r['frame'] and v['instruction']==original['instruction']]
   need(len(matches)==1,'REGRESSION_ROW');v=matches[0];err=max(abs(v['logits'][k]-r['logits'][k]) for k in ACTIONS)
   checks.append(dict(instruction=original['instruction'],max_abs_error=err,passed=err<=1e-4 and v['proposal']==r['proposal']))
 result['v7_replay_regression']=checks;result['stop_unchanged']=sha(lock)==lock_sha
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 need(result['stop_unchanged'],'STOP_LOCK_CHANGED');need(all(r['passed'] for r in checks),'V7_REPLAY_MISMATCH')
 print('V74_COMPLETE',json.dumps({k:v['summary'] for k,v in result['models'].items()},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
