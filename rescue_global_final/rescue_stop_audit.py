#!/usr/bin/env python3
"""Offline inspection of a failed persistent mission and new stationary snapshot."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M
from rescue_mission_runtime import path_distance

def inspect(snapshot,p,goal,path):
    cap=snapshot/'capture'
    with np.load(cap/'SLAM_MAP.npz',allow_pickle=False) as z:
        g=MapGuard(z['grid'],float(z['resolution']),z['origin_xyz'][:2],float(Rotation.from_quat(z['origin_quaternion']).as_euler('xyz')[2]))
    meta=json.loads((cap/'MAP_REPORT.json').read_text());rows=json.loads((snapshot/'AERIAL_MAP_PREVIEW.json').read_text())['candidates'];targets=[r['candidate_map_xy_m'] for r in rows]
    measured=meta['map_chassis_xyz'][:2]
    return {'snapshot':str(snapshot),'map_stamp_ns':meta['stamp_ns'],'recorded_final':point_report(g,p,targets),'planned_goal':point_report(g,goal,targets),'planned_goal_region':point_report(g,goal,targets,STOP_MARGIN_M),'current_snapshot_pose':point_report(g,measured,targets),'pose_difference_from_recorded_m':math.dist(measured,p[:2]),'recorded_path_deviation_m':path_distance(p,path)[0],'current_pose_path_deviation_m':path_distance(measured,path)[0]}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mission',required=True,type=Path);ap.add_argument('--snapshot',required=True,type=Path);a=ap.parse_args()
    m=json.loads(a.mission.read_text());r=m['segments'][-1];assert r['status']=='FINAL_STOP_ZONE_UNVERIFIED'
    p=r['final_pose'];g=r['goal'];q=[g['x'],g['y']];path=r['checked_path_xy']
    o={'status':'READ_ONLY_STOP_AUDIT','motion_authorized':False,'previous_result':{k:r.get(k) for k in ('status','action_status','action_error_code','final_idle_verified','final_stop_zone_verified','final_path_deviation_m','final_pose','final_odom_pose','endpoint_error_m')},'before_move':inspect(Path(r['snapshot']),p,q,path),'after_move':inspect(a.snapshot,p,q,path)}
    print(json.dumps(o,indent=2,allow_nan=False));(a.snapshot/'STOP_AUDIT.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
