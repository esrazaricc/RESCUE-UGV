"""Offline replay on recorded A6 maps. No ROS or actuation."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from mission_graph_policy import graph_plans,world_xy
from mission_partial_policy import migrate_a6

def read(p):return json.loads(p.read_text())
def replay(p):
    m=read(p/'MISSION_REPORT.json');state=read(p/'STATE.json');last=m['segments'][-1];meta=read(p/'snapshot_07/capture/MAP_REPORT.json');migr=migrate_a6(m,state,meta)
    out=[]
    for i,r in enumerate(m['segments']):
        s=p/f'snapshot_{i:02d}';z=np.load(s/'capture/SLAM_MAP.npz');g=z['grid'];res=float(z['resolution']);org=z['origin_xyz'][:2];rot=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2];reg=read(s/'REGISTRATION_GEOMETRY_V1_REPORT.json');rows=read(s/'AERIAL_MAP_PREVIEW.json')['candidates'];pose=r['start_pose'];h=[x['final_world_xy'] for x in m['segments'][:i] if 'final_world_xy' in x and x.get('net_odom_motion_m',0)>=.3];h.append(world_xy(pose,reg));ss=dict(visited_world_xy=h);t=time.monotonic();plans,d=graph_plans(g,res,org,rot,pose,rows,reg,ss);out.append(dict(snapshot=i,pose=pose,seconds=round(time.monotonic()-t,3),diagnostic=d,plans=plans))
    # Previous last map, final stopped pose, actual migrated history. Map precedes movement.
    s=p/'snapshot_07';z=np.load(s/'capture/SLAM_MAP.npz');reg=read(s/'REGISTRATION_GEOMETRY_V1_REPORT.json');rows=read(s/'AERIAL_MAP_PREVIEW.json')['candidates'];pose=migr['resume_guard']['pose'];t=time.monotonic();plans,d=graph_plans(z['grid'],float(z['resolution']),z['origin_xyz'][:2],Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2],pose,rows,reg,migr);out.append(dict(snapshot='07_poststop',pose=pose,seconds=round(time.monotonic()-t,3),diagnostic=d,plans=plans))
    return dict(status='OFFLINE_REPLAY',motion_authorized=False,source=p.name,limitations=['A6 real recorded grid, A7 last grid not supplied','poststop last pose on pre-motion map','proposals only, no live Nav2/ROS or arrival','all prefixes pass independent existing MapGuard, stop region and standoff checks'],results=out)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--mission-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();d=replay(v.mission_dir);v.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print(json.dumps([dict(snapshot=r['snapshot'],seconds=r['seconds'],diagnostic=r['diagnostic'],goals=sum(len(p['goals']) for p in r['plans']),first=r['plans'][0]['id'] if r['plans'] else None) for r in d['results']],indent=2))
