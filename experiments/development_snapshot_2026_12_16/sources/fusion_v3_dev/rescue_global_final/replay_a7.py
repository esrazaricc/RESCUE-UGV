"""Replay all A6 snapshots; last pose uses saved post-motion pose but pre-motion map."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import dijkstra
from mission_exploration_policy import conservative_plans,frontier_plans
from mission_partial_policy import migrate_a6
from mission_transit_policy import epoch_history
from rescue_mission_runtime_a7 import world,repeat,standoff
from rescue_local_policy import MapGuard
from stop_region_policy import point_report,STOP_MARGIN_M
from rescue_mission_plan import graph,clearance

def load(p):return json.loads(p.read_text())
def replay(p):
    m=load(p/'MISSION_REPORT.json');r=m['segments'][-1];snap=p/'snapshot_07';meta=load(snap/'capture/MAP_REPORT.json');state=migrate_a6(m,load(p/'STATE.json'),meta);pose=state['resume_guard']['pose'];reg=load(snap/'REGISTRATION_GEOMETRY_V1_REPORT.json');rows=load(snap/'AERIAL_MAP_PREVIEW.json')['candidates'];targets=[v['candidate_map_xy_m'] for v in rows];z=np.load(snap/'capture/SLAM_MAP.npz');g=z['grid'];res=float(z['resolution']);org=z['origin_xyz'][:2];rot=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2];guard=MapGuard(g,res,org,math.atan2(rot[1,0],rot[0,0]));wp=world(pose,reg)
    ranked=conservative_plans(g,res,org,rot,pose,load(snap/'HEADING_REPORT.json'),lambda tid,q:point_report(guard,q,targets,STOP_MARGIN_M)['verified'] and not repeat(world(q,reg),epoch_history(state,next(v['world_xy_m'] for v in rows if v['frame_local_id']==tid),wp)+[wp]))
    tr=reg['world_from_map'];a=math.radians(tr['yaw_deg']);R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]);vis=[(np.asarray(v)-tr['xy_m'])@R for v in state['visited_world_xy']];fr,diag=frontier_plans(g,res,org,rot,pose,rows,vis)
    yy,xx=np.indices(g.shape);xy=(np.stack((xx,yy),axis=-1)+.5)*res@rot.T+org;mask=(g==0)&(clearance(g==0,res)>=.85)&(clearance(g<=0,res)>=1)&(np.min(np.linalg.norm(xy[:,:,None,:]-np.array(targets)[None,None,:,:],axis=-1),axis=-1)>=1.8);st=tuple(np.floor((np.array(pose[:2])-org)@rot/res).astype(int)[::-1]);di,pr=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape),return_predecessors=True)
    for a in ranked+fr:
        for c in a['goals']:
            q=[c['x'],c['y']];idx=np.ravel_multi_index(tuple(np.floor((np.array(q)-org)@rot/res).astype(int)[::-1]),g.shape);path=[q];cur=idx
            while pr[cur]>=0:cur=int(pr[cur]);path.append(xy[np.unravel_index(cur,g.shape)].tolist())
            pts=[pose[:2]]+path[::-1];c['offline_grid_path_guard']=bool(guard.check(pts) and standoff(pts,targets));c['offline_grid_route_length_m']=float(di[idx]);c['terminal_region']=point_report(guard,q,targets,STOP_MARGIN_M)
    return dict(status='OFFLINE_ONLY',motion_authorized=False,source=p.name,migration=state,conservative=ranked,frontier=fr,frontier_diagnostic=diag,limitations=['last saved map precedes final short motion, no live map or Nav2','ray-count prediction, not measured information gain','no geometry or safety threshold change','no ground confirmation or arrival'])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--mission-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();v.out.write_text(json.dumps(replay(v.mission_dir),indent=2,allow_nan=False)+'\n')
