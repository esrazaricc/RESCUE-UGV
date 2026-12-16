#!/usr/bin/env python3
"""Offline replay of a saved A3 mission. No ROS, no motion authorization."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import dijkstra
from rescue_prefix_alternatives_a3 import alternatives
from rescue_heading_prefix_a3 import plans
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M
from rescue_mission_runtime_a4 import world,repeat,standoff
from rescue_mission_plan import graph,clearance
from mission_target_policy import ordered_plans,migrate_blocked

def replay(p):
    load=lambda p:json.loads(p.read_text());s=p/'snapshot_01';reg=load(s/'REGISTRATION_GEOMETRY_V1_REPORT.json');rows=load(s/'AERIAL_MAP_PREVIEW.json')['candidates'];state=load(p/'STATE.json');meta=load(s/'capture/MAP_REPORT.json');migration=migrate_blocked(load(p/'MISSION_REPORT.json'),state,meta)
    z=np.load(s/'capture/SLAM_MAP.npz');g=z['grid'];res=float(z['resolution']);org=z['origin_xyz'][:2];rot=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2];pose=migration['resume_guard']['pose'];vis=migration['visited_world_xy'];guard=MapGuard(g,res,org,math.atan2(rot[1,0],rot[0,0]));t=[v['candidate_map_xy_m'] for v in rows]
    ranked=ordered_plans(plans(g,res,org,rot,pose,load(s/'HEADING_REPORT.json'),lambda q:point_report(guard,q,t,STOP_MARGIN_M)['verified'] and not repeat(world(q,reg),vis+[world(pose,reg)])),rows,migration['anchor_world_xy'])
    yy,xx=np.indices(g.shape);xy=(np.stack((xx,yy),axis=-1)+.5)*res@rot.T+org;mask=(g==0)&(clearance(g==0,res)>=.85)&(clearance(g<=0,res)>=1)&(np.min(np.linalg.norm(xy[:,:,None,:]-np.array(t)[None,None,:,:],axis=-1),axis=-1)>=1.8);st=tuple(np.floor((np.array(pose[:2])-org)@rot/res).astype(int)[::-1]);di,pr=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape),return_predecessors=True)
    for a in ranked:
        row=next(v for v in rows if v['frame_local_id']==a['id']);alts,diag=alternatives(s,reg,g,res,org,rot,pose,rows,row,vis);a['alternative_goals']=alts;a['alternative_diagnostic']=diag
        for c in a['goals']:
            q=[c['x'],c['y']];idx=np.ravel_multi_index(tuple(np.floor((np.array(q)-org)@rot/res).astype(int)[::-1]),g.shape);path=[q];cur=idx
            while pr[cur]>=0:cur=int(pr[cur]);path.append(xy[np.unravel_index(cur,g.shape)].tolist())
            pts=[pose[:2]]+path[::-1];c['offline_grid_path_guard']=bool(guard.check(pts) and standoff(pts,t));c['offline_grid_route_length_m']=float(di[idx]);c['terminal_region']=point_report(guard,q,t,STOP_MARGIN_M)
    return {'status':'OFFLINE_REPLAY_ONLY','motion_authorized':False,'arrived_count':0,'source':p.name,'map_stamp_ns':meta['stamp_ns'],'current_stop':point_report(guard,pose,t),'migration':migration,'ranked':ranked,'limitations':['saved SLAM, not current live map','grid paths are not Nav2 paths','hypotheses not semantically confirmed','A4 still stops for independent near-ground verification']}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mission-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.write_text(json.dumps(replay(a.mission_dir),indent=2,allow_nan=False)+'\n')
