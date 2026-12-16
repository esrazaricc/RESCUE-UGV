#!/usr/bin/env python3
"""Sensor-only provisional report; does not authorize motion or approve labels."""
import argparse,json,math
from pathlib import Path
import numpy as np
from rescue_standoff_step_v1 import read_view,load_pair,match,nearest,yawdiff,require,MIN_SURFACE,bounded

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();base=a.run
    report=base/'after/VERIFY_LOCALIZE_REPORT.json';out=base/'PROVISIONAL_TARGET_REPORT.json'
    r={'status':'PROVISIONAL_REPORT_BLOCKED','motion_authorized':False,'semantic_confirmed':False,'registration_validated':False,'localization_validated':False,'approved_training_samples':0,'scope':'controlled static fixture; observed surface, not person center'}
    try:
        s,cloud,overlap,pair=load_pair(report);m=json.loads((report.parent/'STANDOFF_EXECUTE.json').read_text())
        require(m['status']=='STANDOFF_MOVE_SUCCEEDED' and m['terminal_verified'] and m['odometry_stopped_verified'] and m['final_action_status']==4,'STANDOFF_NOT_VERIFIED')
        post,p,ov,_,rr=read_view(base/'post/VERIFY_LOCALIZE_REPORT.json')
        require(s['stamp_ns']<m['goal_request_stamp_ns']<rr['samples'][0]['stamp_ns'],'POST_ORDER')
        require(np.linalg.norm(np.asarray(post['map_pose'][:2])-m['final_pose'][:2])<=.025 and yawdiff(post['map_pose'][2],m['final_pose'][2])<=math.radians(1),'POST_POSE_LINK')
        require(bounded(post['map_pose'],s['map_pose'],cloud) and nearest(post['map_pose'],p)>=MIN_SURFACE,'SURFACE_CLEARANCE')
        require(nearest(s['map_pose'],cloud)-nearest(post['map_pose'],cloud)>=.15,'DISTANCE_REDUCTION')
        # A newly visible surface is allowed only if it is still consistent with the pair.
        metrics=match(cloud,p)
        vox=np.unique(np.floor(np.vstack((cloud,p))/.025).astype(int),axis=0)
        r.update(status='PROVISIONAL_RGB_THERMAL_TARGET_REPORT',frame='map',surface_median_m=np.median((vox+.5)*.025,axis=0).tolist(),surface_voxels=len(vox),post_stamp_ns=post['stamp_ns'],post_rgb_confidence=post['runtime']['candidates'][0]['confidence'],post_overlap=ov,observed_surface_clearance_m=nearest(post['map_pose'],p),distance_reduction_m=nearest(s['map_pose'],cloud)-nearest(post['map_pose'],cloud),post_pair_match=metrics,legacy_depth_gate_passed=rr['stationary_surface_summary']['depth_quality_all'],review_action_candidates=['VERIFY','APPROACH','REPORT'])
    except (Exception,KeyboardInterrupt) as e:r['error']=repr(e)
    out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(r['status'],json.dumps(r,allow_nan=False),flush=True)
    return 0 if r['status']=='PROVISIONAL_RGB_THERMAL_TARGET_REPORT' else 2
if __name__=='__main__':raise SystemExit(main())
