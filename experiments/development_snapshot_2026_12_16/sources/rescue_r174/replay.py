import sys,json,math,platform,time
from pathlib import Path
import numpy as np
from modelpath import runtime

def focus(net,a,info,name):
    from perception_runtime import _validate
    cfg=net.profile_cfg['validation']['ground']
    t=info['stamp_ns']
    _,_,_,rgb,T,D,_=_validate('ground',t,a['rgb'],a['thermal'],a['depth'],dict.fromkeys(a,t),tuple(cfg['image_hw']),0)
    if any(v is None for v in (rgb,T,D)):return []
    y,x=np.where((a['thermal']>=30000)&(a['thermal']<=31800)&np.isfinite(D)&(D>.1)&(D<30))
    if not len(x):return []
    rows=[]
    for size in (160,96):
        u=int(np.clip(round(float(np.median(x)))-size//2,0,320-size))
        v=int(np.clip(round(float(np.median(y)))-size//2,0,240-size))
        latency={}
        boxes=net.models['ground'].detect(rgb[v:v+size,u:u+size],cfg['rgb']['conf'],cfg['rgb']['nms_iou'],latency)
        for b in boxes:b['xyxy']=[float(i+j) for i,j in zip(b['xyxy'],[u,v,u,v])]
        cands=net._ground(boxes,T,D,cfg)
        hits=sum(bool(c['thermal_support'] and c['depth_valid']) for c in cands)
        print(name,'CROP',size,'RGB',len(cands),'RGB_T_D',hits)
        rows.append(dict(roi_xywh=[u,v,size,size],candidates=cands,supported=hits,latency_ms=latency))
    return rows

def compare(net):
    rows={}
    for n in ('h033','h060','h090','h120'):
        with np.load('replay/'+n+'.npz',allow_pickle=False) as f:
            a={k:f[k] for k in ['rgb','thermal','depth']}
        deg=40 if n=='zoom' else 80
        if deg==40:
            for profile in net.profile_cfg.values():profile['ground']['depth']['hfov_rad']=math.radians(40)
        t=600000000
        start=time.perf_counter()
        info=net.infer(source='ground',stamp_ns=t,sensor_stamps_ns=dict.fromkeys(a,t),**a)
        print(n,'FULL_RGB',len(info['candidates']),'THERMAL_DEPTH',info['thermal_hypothesis_count'])
        trials=focus(net,a,info,n)
        from review174 import review,state174
        evidence=review([info]+trials,a['depth'],a['thermal'])
        state=state174([dict(review=evidence)],'NO_SUPPORTED_RGB')
        print(n,state)
        rows[n]=dict(state=state,review=evidence,hfov_deg=deg,result=info,roi_trials=trials,total_ms=(time.perf_counter()-start)*1000)
    return dict(machine=platform.machine(),views=rows,mode='OFFLINE_REPLAY',motion_authorized=False,confirmed_people=0)
if __name__=='__main__':
    result=compare(runtime())
    (Path(sys.argv[1])/'replay.json').write_text(json.dumps(result,indent=2,allow_nan=False))
