"""Passive recording only. Do not infer identity from frame counts."""
def select(images,stop,now):
    return sorted(t for t,r in images.items() if set(r)=={'rgb','thermal','depth'} and stop-14500000000<=t<=now)
def ready(times,stop):
    return len([t for t in times if t>stop])>=3 and times[-1]-stop>=600000000
def save(images,times,stop,pose,convert,out):
    import numpy as np
    import hashlib
    rows=[]
    for t in times:
        coords=pose(t)
        if coords is None:continue
        a={k:convert(images[t][k],k) for k in ['rgb','thermal','depth']}
        for k,shape,typ in [('rgb',(240,320,3),'uint8'),('thermal',(240,320),'uint16'),('depth',(240,320),'float32')]:
            if a[k].shape!=shape or a[k].dtype!=typ:raise ValueError('IMAGE_FORMAT '+k)
        name=f'frame_{t}.npz'
        np.savez_compressed(out/name,**a)
        rows.append(dict(file=name,stamp_ns=t,after_stop=t>stop,**coords,
            sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in a.items()}))
    return rows
