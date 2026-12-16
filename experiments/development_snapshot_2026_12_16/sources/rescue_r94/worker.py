import sys,time,json,numpy as np
from common import A,session,encode,features
from model import change,read_pair
from policy import evaluate
cmd='Hareket ederken önüne engel çıkarsa dur.'
vis=session('vision.onnx')
head=session('head.onnx')
det=session('change92.onnx')
mu=np.load('mean.npy')
base=None

def infer(rgb,depth,thermal,lidar,geometry,times,locked):
    global base
    start=time.monotonic()
    m=read_pair(depth,lidar,dict(geometry=geometry,depth=times[:1],lidar=times[1:]))
    if m is not None and (not np.isfinite(m).all() or min(m)<=0):m=None
    if base is None and m is not None:base=m.copy()
    x=change(base,m)
    state='UNKNOWN'
    scores=None
    if x is not None:
        y=det.run(None,{'features':x.astype(np.float32)[None]})[0][0]
        if np.isfinite(y).all():
            scores=y.tolist()
            state='CHANGE' if (y>=.5).all() else 'NO_CHANGE' if (y<.5).all() else 'DISAGREE'
    v=vis.run(None,{'ground':encode(rgb,depth,thermal)})[0].reshape(-1)
    inp=features(v,dict(text=cmd,prev=None),mu)
    p=head.run(None,{'x':inp[None]})[0][0]
    if not np.isfinite(p).all():raise ValueError('R9_NONFINITE')
    raw=A[int(p.argmax())]
    shadow,reason=evaluate(cmd,raw,state,locked=locked)
    return dict(command=cmd,r9=raw,change=state,shadow=shadow,reason=reason,locked=locked,
                base_m=None if base is None else base.tolist(),current_m=None if m is None else m.tolist(),
                scores=scores,motion_authorized=False,ms=round(1000*(time.monotonic()-start),2))

if __name__=='__main__':
    print('READY',flush=True)
    for line in sys.stdin:
        with np.load(line.strip(),allow_pickle=False) as z:
            result=infer(z['rgb'],z['depth'],z['thermal'],z['lidar'],z['geometry'],z['times'],bool(z['locked']))
        print(json.dumps(result,allow_nan=False),flush=True)
