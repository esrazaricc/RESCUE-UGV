import math
import numpy as np
def review(rows,depth,thermal):
    result=[]
    for row in rows:
        for c in row['candidates']:
            a,b,x,y=c['bbox_xyxy']
            sl=np.s_[max(0,int(b)):math.ceil(y),max(0,int(a)):math.ceil(x)]
            d=depth[sl]
            t=thermal[sl]
            valid=np.isfinite(d)&(d>.1)&(d<30)
            warm=(t>=30000)&(t<=31800)
            hot=d[warm&valid]
            other=d[~warm&valid]
            result.append(dict(crop=row.get('roi_xywh'),box=c['bbox_xyxy'],confidence=c['confidence'],
                support=bool(c['rgb_support'] and c['thermal_support'] and c['depth_valid']),
                ready=bool(c['localization_ready']),reasons=c['reasons'],
                warm_n=len(hot),warm_m=float(np.median(hot)) if len(hot) else None,
                other_n=len(other),other_under4=int((other<4).sum()),front_m=c['evidence'].get('depth_front_m')))
    return result

def state174(records,old):
    if old=='INCOMPLETE':return old
    supported=[c for r in records for c in r['review'] if c['support']]
    if any(c['ready'] for c in supported):return 'LOCALIZATION_CANDIDATE'
    if any('depth_inconsistent' in c['reasons'] for c in supported):return 'DEPTH_CONFLICT'
    return 'REVIEW_ONLY' if supported else old
