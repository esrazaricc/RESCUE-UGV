"""Experimental candidate evidence only; no positioning or movement authorization."""
import numpy as np


def evidence_v3(depth, thermal, boxes):
    if depth.shape != (240,320) or thermal.shape != (240,320):
        raise ValueError('bad sensor shape')
    if depth.dtype != np.float32 or thermal.dtype != np.uint16:
        raise ValueError('bad sensor dtype')
    warm = (thermal >= 30000) & (thermal <= 31800)
    out = dict(status='NO_RGB_CANDIDATE' if not boxes else 'NO_RGB_THERMAL_DEPTH_SUPPORT',
               registration_validated=False, motion_authorized=False, candidates=[])
    for b in boxes:
        xy = np.asarray(b['xyxy'], dtype=float)
        if xy.shape != (4,) or not np.isfinite(xy).all():
            raise ValueError('invalid bbox')
        x0,y0,x1,y1 = np.clip([np.floor(xy[0]),np.floor(xy[1]),np.ceil(xy[2]),np.ceil(xy[3])],0,[320,240,320,240]).astype(int)
        if x1<=x0 or y1<=y0: continue
        w=warm[y0:y1,x0:x1]; d=depth[y0:y1,x0:x1]
        n=int(w.sum()); v=w & np.isfinite(d) & (d>.1) & (d<30); nv=int(v.sum())
        r=dict(bbox=xy.tolist(),confidence=float(b['confidence']),warm_pixels_in_box=n,warm_box_fraction=n/w.size,valid_warm_depth_fraction=nv/max(n,1),status='NO_WARM_SUPPORT')
        out['candidates'].append(r)
        if n<12 or n/w.size<.03: continue
        r['status']='INSUFFICIENT_DEPTH'
        if nv<12 or nv/n<.5: continue
        vals=d[v]; spread=float(np.percentile(vals,90)-np.percentile(vals,10))
        r.update(depth_median_m=float(np.median(vals)),depth_spread_m=spread,global_spread_flag=spread>.5, localization_validated=False)
        # Count adjacent valid warm pixels only; do not subtract invalid depths.
        h=v[:,1:] & v[:,:-1]; q=v[1:,:] & v[:-1,:]
        dh=np.abs(d[:,1:][h]-d[:,:-1][h]); dq=np.abs(d[1:,:][q]-d[:-1,:][q])
        goodh=np.zeros_like(h); goodq=np.zeros_like(q)
        goodh[h]=dh<=.05; goodq[q]=dq<=.05
        pairs=len(dh)+len(dq); good=int(goodh.sum()+goodq.sum())
        support=np.zeros_like(v); support[:,1:] |= goodh; support[:,:-1] |= goodh; support[1:,:] |= goodq; support[:-1,:] |= goodq
        ratio=good/max(pairs,1); coverage=int(support.sum())/nv
        r.update(neighbor_pairs=pairs,local_continuity=ratio,local_pixel_coverage=coverage,status='LOCAL_DEPTH_DISCONTINUITY')
        # Development thresholds, not calibrated for real hardware.
        if pairs>=12 and ratio>=.90 and coverage>=.70:
            r['status']='RGB_THERMAL_DEPTH_CANDIDATE'; out['status']=r['status']
    return out
