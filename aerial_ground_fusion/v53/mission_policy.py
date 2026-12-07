"""Offline-testable stage completion policy, no ROS calls."""
import numpy as np

def final_verified(rows):
    if len(rows)!=4:return False,None
    try:
        pts=np.asarray([r['world_xy'] for r in rows],dtype=float)
        center=np.median(pts[:3],axis=0)
        spread=float(np.max(np.linalg.norm(pts-center,axis=1)))
        good=pts.shape==(4,2) and bool(np.isfinite(pts).all()) and spread<=.05
        for key in ('stamp_ns','global_stamp_ns','local_stamp_ns'):
            good=good and all(a[key]<b[key] for a,b in zip(rows,rows[1:]))
        for r in rows:
            good=good and bool(np.isfinite([r['distance_m'],r['aerial_clearance_m'],r['latest_tf_age_sim_s'],r['global_age_sim_s'],r['local_age_sim_s'],r['global_map']['clearance_m'],r['local_map']['clearance_m']]).all())
            good=good and r['safe_and_in_region'] is True and 0<=r['distance_m']<=.20 and r['aerial_clearance_m']>=1.27
            good=good and -.3<=r['latest_tf_age_sim_s']<=.5 and -.2<=r['global_age_sim_s']<=2 and -.2<=r['local_age_sim_s']<=2
            for key in ('global_map','local_map'):
                good=good and r[key]['known'] is True and r[key]['stop_ok'] is True and r[key]['clearance_m']>=1.15
        return bool(good),spread
    except (KeyError,TypeError,ValueError,IndexError):return False,None
