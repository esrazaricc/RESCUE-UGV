from model import *
from collections import Counter
import onnxruntime as ort
obs,other=data()
assert len(obs)==14 and len(other)==35 and all(t['x'] is not None for t in obs)
X=np.array([t['x'] for t in obs]);y=np.array([t['label'] for t in obs])
ids=np.array([t['id'] for t in obs])
assert len(set(ids))==7
for g in sorted(set(ids)):
    keep=ids!=g
    assert keep.sum()==12 and sorted(y[~keep])==[0,1]
    w=models(X[keep],y[keep])
    for i in np.where(~keep)[0]:
        obs[i].update(result=diagnostic(w,X[i]),depth=score(w['depth'],X[i,:1]),lidar=score(w['lidar'],X[i,1:]),joint=score(w['joint'],X[i]))
    print(g,*[t['result'] for t in obs if t['id']==g])
weights=models(X,y)
for t in other:t['result']=diagnostic(weights,t['x'])
counts=dict(Counter(t['result'] for t in other))
ablation={name:sum((t[name]>=.5)==t['label'] for t in obs) for name in ['depth','lidar','joint']}
pairs=sum(all(t['result']==('CHANGE' if t['label'] else 'NO_CHANGE') for t in obs if t['id']==g) for g in set(ids))
print('Held-out pairs',pairs,'/7','Correct /14',ablation)
print('Other STOP scenarios (descriptive only)',counts)
missing=0
with np.load('samples.npz') as z:
    for i,r in enumerate(json.loads(Path('index.json').read_text())):
        for j,m in enumerate(r['frames']):
            for k in ('depth','lidar'):
                dx=None if k=='depth' else z[f'{i}_{j}_depth']
                lx=None if k=='lidar' else z[f'{i}_{j}_lidar']
                assert diagnostic(weights,change(np.ones(2),read_pair(dx,lx,m)))=='UNKNOWN'
                missing+=1
assert diagnostic(weights,[0,3])=='DISAGREE' and diagnostic(weights,[3,0])=='DISAGREE'
sess=ort.InferenceSession('change92.onnx',providers=['CPUExecutionProvider'])
M=np.array([t['x'] for t in obs+other if t['x'] is not None],dtype=np.float32)
expected=np.array([[score(weights['joint'],x),score(weights['depth'],x[:1]),score(weights['lidar'],x[1:])] for x in M])
pred=sess.run(None,{'features':M})[0]
err=float(np.max(abs(pred-expected)))
assert err<1e-5
print('Missing sensor checks',missing,'ONNX max error',err)
result=dict(motion_authorized=False,deployment_ready=False,held_out_pairs=pairs,held_out_correct=ablation,other_counts=counts,missing_checks=missing,onnx_error=err,fold_predictions=obs,other_events=other)
Path('R92_RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False))
