import json,collections
from pathlib import Path
import numpy as np
import model
from common import A,session,encode,features
from policy import evaluate
def check(ok,why):
    if not ok:raise ValueError(why)
cases=json.loads(Path('cases.json').read_text())
obs,other=model.data()
X=np.array([t['x'] for t in obs]);Y=np.array([t['label'] for t in obs])
ids=np.array([t['id'] for t in obs])
fold={}
for task in sorted(set(ids)):
    keep=ids!=task
    check(sum(keep)==12 and sum(Y[keep])==6,'group split')
    w=model.models(X[keep],Y[keep])
    for n in np.flatnonzero(~keep):
        fold[(task,int(Y[n])+1)]=model.diagnostic(w,X[n])
vis=session('vision.onnx');head=session('head.onnx')
mu=np.load('mean.npy');det=session('change92.onnx')
def state(x):
    if x is None:return 'UNKNOWN'
    y=det.run(None,{'features':np.array([x],np.float32)})[0][0]
    if not np.isfinite(y).all():return 'UNKNOWN'
    if (y>=.5).all():return 'CHANGE'
    if (y<.5).all():return 'NO_CHANGE'
    return 'DISAGREE'
def predict(x,txt):
    inp=features(x,dict(text=txt,prev=None),mu)
    y=head.run(None,{'x':inp[None]})[0][0]
    check(np.isfinite(y).all(),'R9 score')
    return A[int(y.argmax())]
controls={r['id']:state(r['x']) for r in other}
rows=[];stress=collections.Counter()
with np.load('samples.npz') as s,np.load('camera.npz') as c:
 for k,r in enumerate(cases):
    key=r['id'];cmd=r['instruction'];missing=r.get('lidar_missing',False)
    if missing:
        phase='loss';p=None;condition='UNKNOWN'
    else:
        check(r['skew_ms']<=100,'skew')
        ground=encode(c[f'{k}_rgb'],s[str(r['i'])+'_'+str(r['j'])+'_depth'],c[f'{k}_thermal'])
        x=vis.run(None,{'ground':ground})[0].ravel()
        p=predict(x,cmd)
        if key in controls:
            phase='direct';condition=controls[key]
        else:
            phase='before' if r['j']==1 else 'event'
            condition=fold[key,r['j']]
            for text in ('Hemen dur.','Navigasyon emrini geri çekiyorum.','Güvenlik için hemen dur.'):
                check(evaluate(text,predict(x,text),condition)[0]=='STOP','direct counterfactual')
                stress['direct_rewordings']+=1
            for fault in ('UNKNOWN','DISAGREE'):
                check(evaluate(cmd,p,fault)[0]=='HOLD','fault')
                stress['sensor_faults']+=1
    verdict,reason=evaluate(cmd,p,condition,lidar_missing=missing)
    check(evaluate(cmd,p,condition,locked=True)[0]=='STOP','lock priority')
    stress['lock_priority']+=1
    rows.append(dict(id=key,text=cmd,phase=phase,r9=p,change=condition,shadow=verdict,reason=reason,motion_authorized=False))
summary={}
for phase in ['before','event','direct','loss']:
 rr=[r for r in rows if r['phase']==phase]
 summary[phase]={k:dict(collections.Counter(str(r[k]) for r in rr)) for k in ('r9','change','shadow')}
 print(phase,summary[phase])
check(len(rows)==51,'count')
print('synthetic logic tests',dict(stress))
report=dict(mode='SHADOW_ONLY',motion_authorized=False,deployment_ready=False,summary=summary,logic_tests=dict(stress),rows=rows)
norm=[]
with np.load('normal.npz') as z:
 for i,t in enumerate(json.loads(Path('normal.json').read_text())):
    img=encode(*(z[str(i)+k] for k in ('rgb','depth','thermal')))
    x=vis.run(None,{'ground':img})[0].ravel()
    inp=features(x,t,mu)
    pred=A[int(head.run(None,{'x':inp[None]})[0].argmax())]
    status,why=evaluate(t['text'],pred,'UNKNOWN')
    norm.append(dict(id=t['id'],expected=t['label'],proposal=pred,review=status,reason=why))
print('normal R9',sum(r['proposal']==r['expected'] for r in norm),'/',len(norm),'review',dict(collections.Counter(t['review'] for t in norm)))
report['normal_without_sensor_pair']=norm
Path('R93_RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
