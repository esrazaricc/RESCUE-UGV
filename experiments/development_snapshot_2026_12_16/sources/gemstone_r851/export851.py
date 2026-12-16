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
RUNTIME=HOME/'fusion_v3_dev/runtime_shadow/ARZU_PERCEPTION_RUNTIME_V2'
HASHES={
'perception_runtime.py':'2bb984976bb5c9aaac131abd67b4250027db799f69cabedeeaa56b21884ded76',
'config.json':'a3a2c7ba6f0875e1e452774686c5e7d837844f765b4ee429f41b1e390270e987',
'npcompat.py':'5568ccbde310b91f6108594124b56634e259bda1be8c4f9a40d42ead7a518bde',
'edge_pipeline.py':'3b7f25067e738904039519a1b62dfbcc98323e14dee5369d1717b180b33bc6ac'}
def main():
 a=Path('inputs.json')
 inputs=json.loads(a.read_text())
 need(sha(a)=='ee9fd25da8ccde23469b551cd47a0add927f2087d0abf20c675eaf43d30bde12','INPUT_MANIFEST')
 inputs=[inputs[i] for i in (0,2,3,4,10,21,28,40)]
 for s in inputs:need(sha(Path(s['file']))==s['sha256'],'DATA_HASH')
 print('8 kayıt kontrol ediliyor')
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
  seen.add(h);mask=np.array([1,1,1,0,0,0],bool);f,mm=features(raw,mask,per);state=np.zeros(7,np.float32);sm=np.zeros(7,bool)
  if 0<=t-s['odom_stamp_ns']<=100_000_000:
   v=s['odom_velocity'];need(np.isfinite(v).all(),'ODOM');state[4]=v[0];state[5]=v[2];sm[4:6]=True
  samples.append((s,raw,mask,f,mm,state,sm))
 need(samples,'NO_UNIQUE_FRAME');ten=lambda x:torch.from_numpy(x)[None]
 import onnxruntime as ort, onnx,inspect
 torch.backends.mha.set_fastpath_enabled(False)
 dest=Path(sys.argv[1])
 base=json.loads(Path(__file__).with_name('base.json').read_text())
 names='ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask'.split()
 class FixedPool(torch.nn.Module):
     def __init__(self,peak):super().__init__();self.peak=peak
     def forward(self,x):
         rows=[]
         for i in range(4):
             cols=[]
             for j in range(5):
                 z=x[:,:,(i*15)//4:((i+1)*15+3)//4,j*4:(j+1)*4]
                 cols.append(torch.amax(z,dim=(-2,-1),keepdim=True) if self.peak else torch.mean(z,dim=(-2,-1),keepdim=True))
             rows.append(torch.cat(cols,dim=3))
         return torch.cat(rows,dim=2)
 class Policy(torch.nn.Module):
  def __init__(self,m):
   super().__init__();self.m=m
  def forward(self,*args):
   return self.m.step(*args)[0]['action_logits']
 data={};manifest=dict(actions=ACTIONS_EXPECTED,cases=[],models={});cases=[]
 for i,(s,raw,mask,f,mm,state,sm) in enumerate(samples):
  ids,lm=tokenize([s['instruction']])
  args=(ten(encode(raw)),torch.zeros(1,6,640,640),ids,lm,ten(f),ten(mm),ten(state),ten(sm),torch.tensor([-100]),torch.zeros(1,64),torch.tensor([True]),ten(mask))
  for n,x in zip(names,args):data[str(i)+'_'+n]=x.detach().cpu().numpy()
  cases.append(args)
  manifest['cases'].append({k:s[k] for k in ('file','instruction','expected')})
 for label,(rel,h) in MODELS.items():
  ck=PILOT/rel;need(sha(ck)==h,'HASH '+label)
  c=torch.load(ck,map_location='cpu',weights_only=True)
  need(c['metadata']['motion_authorized'] is False and c['metadata']['deployment_ready'] is False,'SCOPE')
  m=RescueTemporalPolicyV1().eval();m.load_state_dict(c['state_dict'],strict=True)
  w=Policy(m).eval();path=dest/(label+'.onnx')
  with torch.no_grad():
   before=[w(*x).detach().clone() for x in cases]
   for branch in m.base.encoder.vision.ground.branches:
    branch.avg=FixedPool(False)
    branch.peak=FixedPool(True)
   for i,x in enumerate(cases):
    after=w(*x)
    need(torch.allclose(before[i],after,rtol=1e-4,atol=2e-4) and before[i].argmax()==after.argmax(),f'POOL_PARITY {label} {i}')
  print('POOL_PARITY_OK',label,len(cases))
  options={'dynamo':False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
  with torch.no_grad():
   torch.onnx.export(w,cases[2],str(path),input_names=names,output_names=['logits'],opset_version=17,**options)
  onnx.checker.check_model(str(path))
  sess=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
  for i,case in enumerate(manifest['cases']):
   ref=np.array([[base[label][case['file']][a] for a in ACTIONS_EXPECTED]],np.float32)
   got=sess.run(None,{x.name:data[str(i)+'_'+x.name] for x in sess.get_inputs()})[0]
   need(np.allclose(ref,got,atol=.0002,rtol=.0001) and got.argmax()==ref.argmax(),'WSL_PARITY '+label)
   data[str(i)+'_'+label]=ref
  manifest['models'][label]={'checkpoint':h,'onnx':sha(path)}
  print('WSL_PARITY_OK',label)
 np.savez_compressed(dest/'inputs.npz',**data)
 manifest['inputs']=sha(dest/'inputs.npz')
 (dest/'trained.json').write_text(json.dumps(manifest))
if __name__=='__main__':main()
