import json, numpy as np, onnxruntime as ort, re, hashlib
from pathlib import Path
A=['EXPLORE','VERIFY','APPROACH','REPORT','STOP']
def session(path):
 o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
 return ort.InferenceSession(path,sess_options=o,providers=['CPUExecutionProvider'])
def lang(text):
 s=' '+' '.join(re.findall(r'[a-zçğıöşü]+',text.replace('İ','i').replace('I','ı').lower()))+' '
 v=np.zeros(4096,np.float32)
 for n in (3,4,5):
  for i in range(len(s)-n+1):
   j=int.from_bytes(hashlib.blake2s(s[i:i+n].encode(),digest_size=4).digest(),'little')%len(v)
   v[j]=1
 return v/max(1,np.linalg.norm(v))
def encode(rgb,depth,thermal):
 valid=np.isfinite(depth)&(depth>0)
 d=np.zeros_like(depth,dtype=np.float32);d[valid]=np.log1p(np.minimum(depth[valid],100.))/np.log1p(100.)
 return np.ascontiguousarray(np.concatenate((rgb.transpose(2,0,1)/255.,thermal[None]/65535.,d[None],valid[None]))[None],np.float32)
def visual():
 sess=session('vision.onnx');out=[];hashes=[]
 with np.load('sensors.npz',allow_pickle=False) as d:
  for i in range(len(records())):
   x=encode(*(d[str(i)+k] for k in ['rgb','depth','thermal']))
   hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
   y=sess.run(None,{'ground':x})[0]
   out.append(y.reshape(-1))
 return np.stack(out),hashes
def records():return json.loads(Path('records.json').read_text())
def features(x,r,mean,prev=True,vision=True):
 v=x-mean
 v=v/max(1.,np.linalg.norm(v)) if vision else np.zeros_like(v)
 h=np.array([int(prev and r['prev']==a) for a in A],np.float32)
 return np.concatenate((v*.5,lang(r['text'])*2,h*1.6)).astype('float32')
