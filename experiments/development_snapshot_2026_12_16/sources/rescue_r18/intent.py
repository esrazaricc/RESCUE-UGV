import numpy as np
import re,json,hashlib
from collections import Counter
from pathlib import Path

def normalize(s):
    return ' '.join(re.findall('[a-zçğıöşüâ]+',s.replace('İ','i').replace('I','ı').lower()))

def tokens(text):
    s=' '+normalize(text)+' '
    return {s[i:i+k] for k in (2,3,4,5) for i in range(len(s)-k+1)}

labels=['NORMAL','STOP','OBSTACLE_CONDITION','LOSS_CONDITION']

def features(rows,vocab):
    x=np.zeros((len(rows),len(vocab)))
    for j,r in enumerate(rows):
        for w in tokens(r['text']):
            if w in vocab:x[j,vocab[w]]=1
    return x/np.maximum(1,np.linalg.norm(x,axis=1,keepdims=True))

def train(rows):
    vocab={w:i for i,w in enumerate(sorted(set.union(*(tokens(r['text']) for r in rows))))}
    x=features(rows,vocab)
    y=np.eye(4)[[labels.index(r['target']) for r in rows]]
    weight=np.sqrt(len(rows)/(4*(y@y.sum(0))))[:,None]
    z=x*weight
    return vocab,z.T@np.linalg.solve(z@z.T+.1*np.eye(len(x)),y*weight)

def decide(pred,s,locked=False):
    if locked or s.get('lidar') is False:return 'STOP'
    if s.get('after') is not None:
        # Offline event proxy only. Never a live stopping rule.
        if (s['before']>s['after'] and s['points']>0 and 0<=s['scan_age_ms']<=1000):return 'STOP'
        return 'HOLD'
    if pred=='STOP':return 'STOP'
    if pred=='NORMAL':return 'REVIEW'
    return 'HOLD'

def run(dest,augment=False):
    dest.mkdir(exist_ok=True)
    stop=json.loads(Path('data/sevde.json').read_text())
    normal=json.loads(Path('data/normal.json').read_text())
    assert len(stop)==100 and len(normal)==113 and len(set(r['id'] for r in stop+normal))==213
    for r in stop:
        r['target']={'UNEXPECTED_OBSTACLE':'OBSTACLE_CONDITION','SENSOR_COMMUNICATION_LOSS':'LOSS_CONDITION'}.get(r['category'],'STOP')
    for r in normal:r.update(category='NORMAL',target='NORMAL',excluded=False)
    rows=stop+normal
    for r in rows:r['key']=normalize(r['text'])
    fold={}
    for label in labels:
        keys=sorted({r['key'] for r in rows if r['target']==label and not r['excluded']},key=lambda s:hashlib.sha256(s.encode()).digest())
        for j,k in enumerate(keys):fold[k]=j%5
    extra=[dict(text=t,target=k) for k,ts in json.loads(Path('data/extra.json').read_text()).items() for t in ts] if augment else []
    assert not {normalize(r['text']) for r in extra}.intersection(r['key'] for r in rows)
    logs=[]
    for i in range(6):
        test=[r for r in rows if (5 if r['excluded'] else fold[r['key']])==i]
        groups={r['group'] for r in test}
        keys={r['key'] for r in test}
        fit=[r for r in rows if not r['excluded'] and r['key'] not in keys and r['group'] not in groups]
        vocab,w=train(fit+extra)
        for r,score in zip(test,features(test,vocab)@w):
            pred=labels[int(score.argmax())]
            logs.append(dict(id=r['id'],fold=i,text=r['text'],category=r['category'],expected=r['target'],pred=pred,action=decide(pred,r),excluded=r['excluded']))
    vocab,w=train([r for r in rows if not r['excluded']]+extra)
    np.savez_compressed(dest/'intent.npz',weights=w,vocab=np.array(list(vocab)),labels=np.array(labels))
    assert len(logs)==213
    result={}
    for k in sorted({r['category'] for r in logs}):
        group=[r for r in logs if r['category']==k]
        result[k]=dict(n=len(group),intent_correct=sum(r['pred']==r['expected'] for r in group),actions=dict(Counter(r['action'] for r in group)))
    (dest/'predictions.json').write_text(json.dumps(logs,indent=1,ensure_ascii=False))
    return result
