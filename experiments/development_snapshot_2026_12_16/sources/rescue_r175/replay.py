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

