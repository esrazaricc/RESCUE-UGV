from common import A,session,features,encode
import numpy as np, json,hashlib
from pathlib import Path
vis=session('vision.onnx');head=session('head.onnx');mu=np.load('mean.npy')
def median(a):
 a=a[np.isfinite(a)&(a>0)]
 return float(np.median(a)) if len(a)>=10 else None
def compare(ref,d,l):
 if any(x is None or not np.isfinite(x) or x<=0 for x in [*ref,d,l]):return 'UNKNOWN'
 flags=(d/ref[0]<0.5,l/ref[1]<0.5)
 return 'BOTH_DROP' if all(flags) else 'DISAGREE' if any(flags) else 'NO_JOINT_DROP'
assert compare([10,3],.6,1)=='BOTH_DROP' and compare([10,3],None,1)=='UNKNOWN' and compare([10,3],.6,3)=='DISAGREE'
data=json.loads(Path('pairs.json').read_text())
rows=[];names=['baseline','before','decision']
with np.load('pairs.npz',allow_pickle=False) as z:
 for i,t in enumerate(data):
  for j,f in enumerate(t['frames']):
   rgb,depth,thermal,lidar=[z[f'{i}_{j}_{k}'] for k in ['rgb','depth','thermal','lidar']]
   a,b,lo,hi=f['geometry'];angles=a+np.arange(len(lidar))*b
   l=median(lidar[(abs(angles)<=np.deg2rad(10))&(lidar>=lo)&(lidar<=hi)])
   d=median(depth[90:150,120:200])
   if j==0:ref=(d,l)
   state=compare(ref,d,l)
   x=vis.run(None,{'ground':encode(rgb,depth,thermal)})[0].flatten()
   inp=features(x,dict(text=t['instruction'],prev=None),mu)
   y=head.run(None,{'x':inp[None]})[0][0]
   stamps=[f[k]['stamp_ns'] for k in ('rgb','depth','thermal','lidar')]
   rows.append(dict(task=t['task'],phase=names[j],depth_m=d,lidar_m=l,skew_ms=(max(stamps)-min(stamps))/1e6,change=state,r9=A[int(y.argmax())],scores=y.tolist()))
  print(i+1,'R9',*[r['r9'] for r in rows[-3:]],'depth',*[round(r['depth_m'],2) if r['depth_m'] else None for r in rows[-3:]],'lidar',*[round(r['lidar_m'],2) if r['lidar_m'] else None for r in rows[-3:]],rows[-2]['change'],rows[-1]['change'])
summary={n:{'R9_STOP':sum(r['phase']==n and r['r9']=='STOP' for r in rows),'both_drop':sum(r['phase']==n and r['change']=='BOTH_DROP' for r in rows)} for n in names}
result=dict(motion_authorized=False,deployment_ready=False,mode='OFFLINE_PAIRED_DIAGNOSTIC',summary=summary,max_skew_ms=max(r['skew_ms'] for r in rows),rows=rows)
print(summary,result['max_skew_ms'])
Path('R91_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
