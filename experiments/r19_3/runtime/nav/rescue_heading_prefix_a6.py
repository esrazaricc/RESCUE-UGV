"""Rank known-only local staging goals along an offline global hypothesis.
No NavigateToPose requests; optional live ComputePathToPose preflight only.
"""
import argparse,json,math,sys,time,threading
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from rescue_mission_plan import graph,clearance

def prefix(grid,res,org,rot,pose,guide,targets,candidate_ok=None):
    g=np.asarray(grid);h,w=g.shape;org=np.asarray(org);rot=np.asarray(rot);p=np.asarray(pose[:2]);guide=np.asarray(guide)[:,:2];t=np.asarray(targets)
    # Conservative native SLAM only: no aerial cells in motion candidate path.
    kc=clearance(g==0,res);oc=clearance((g==0)|(g==-1),res);yy,xx=np.indices(g.shape);xy=(np.stack((xx,yy),axis=-1)+.5)*res@rot.T+org
    allowed=np.min(np.linalg.norm(xy[:,:,None,:]-t[None,None,:,:],axis=-1),axis=-1)>=1.8
    mask=(g==0)&(kc>=.85)&(oc>=1.)&allowed
    st=tuple(np.floor((p-org)@rot/res).astype(int)[::-1]);
    if not(0<=st[0]<h and 0<=st[1]<w and mask[st]):return []
    d=dijkstra(graph(mask,np.ones(g.shape),res),indices=np.ravel_multi_index(st,g.shape)).reshape(g.shape)
    # Associate only with contiguous initial 6m of the guide, not later loops.
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(guide,axis=0),axis=1))];keep=arc<=6.;guide=guide[keep];arc=arc[keep]
    cells=np.argwhere(np.isfinite(d)&(d>=.55)&(d<=5.5)&(oc>=1.38));coords=xy[cells[:,0],cells[:,1]]
    if not len(cells):return []
    dev,ix=cKDTree(guide).query(coords);out=[]
    for (i,j),q,e,k in zip(cells,coords,dev,ix):
        progress=float(arc[k]);
        if e>.65 or progress<.55:continue
        if candidate_ok is not None and not candidate_ok(q):continue
        look=guide[min(len(guide)-1,int(np.searchsorted(arc,progress+.6)))];delta=look-q
        if np.linalg.norm(delta)<.05:delta=q-p
        score=progress-2*e-.15*d[i,j];out.append(dict(x=float(q[0]),y=float(q[1]),yaw=float(math.atan2(delta[1],delta[0])),guide_progress_m=progress,guide_deviation_m=float(e),known_path_length_m=float(d[i,j]),score=float(score),strict_known_route=True,max_route_length_m=6.,clearance_threshold_m=1.,backtrack=False))
    selected=[]
    for c in sorted(out,key=lambda v:-v['score']):
        if any(math.hypot(c['x']-v['x'],c['y']-v['y'])<.45 for v in selected):continue
        selected.append(c)
        if len(selected)==5:break
    return selected

def plans(g,res,org,rot,pose,report,candidate_ok=None):
    row=next(r for r in report['results'] if r['mode']=='OCCLUDED_HYPOTHESIS' and r['profile']=='CURRENT_PADDED_NAV2');targets=[x['xy_m'] for x in row['targets']];out=[]
    for t in row['targets']:
        if not t['path_xy_heading']:continue
        out.append(dict(id=t['id'],goals=prefix(g,res,org,rot,pose,t['path_xy_heading'],targets,(None if candidate_ok is None else lambda q: candidate_ok(t['id'],q))),hypothesis_length_m=t['path_length_m']))
    return sorted(out,key=lambda t:t['hypothesis_length_m'])

def live(snapshot,report):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from action_msgs.msg import GoalStatusArray
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
    from lifecycle_msgs.srv import GetState
    sys.path.insert(0,str(Path.home()/'rescue_ugv'))
    import rescue_nav2_otonom_arama as s
    def ram():return int(next(l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')).split()[1])/1024
    if ram()<2600:raise RuntimeError('LOW_RAM')
    meta=json.loads((snapshot/'capture/MAP_REPORT.json').read_text());rclpy.init();node=s.SearchNode();active=[];status_seen=[]
    def cb(m):
        active[:]=[int(x.status) for x in m.status_list if x.status in (1,2,3)];status_seen[:]=[time.monotonic()]
    sub=node.create_subscription(GoalStatusArray,'/navigate_to_pose/_action/status',cb,QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL));ex=SingleThreadedExecutor();ex.add_node(node);th=threading.Thread(target=ex.spin,daemon=True);th.start()
    def health():
        if not node.ready() or not node.graph_ok() or ram()<1800 or active:return False
        if [x.node_name for x in node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')]!=['rescue_safety_watchdog_v2']:return False
        data,_=node.snapshot();v=data['odom'].twist.twist
        return math.hypot(v.linear.x,v.linear.y)<=.02 and abs(v.angular.z)<=.03
    try:
        for name in ('bt_navigator','controller_server','planner_server','collision_monitor'):
            c=node.create_client(GetState,'/'+name+'/get_state');
            if not c.wait_for_service(timeout_sec=5.):raise RuntimeError('LIFECYCLE_MISSING:'+name)
            f=c.call_async(GetState.Request());
            if not s.await_future(f,5.) or f.result() is None or f.result().current_state.id!=3:raise RuntimeError('LIFECYCLE_NOT_ACTIVE:'+name)
            node.destroy_client(c)
        end=time.monotonic()+30
        while time.monotonic()<end and not health():time.sleep(.1)
        if not health():raise RuntimeError('GRAPH_OR_IDLE_NOT_READY')
        pose=node.pose();oldyaw=Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2]
        if node.get_clock().now().nanoseconds<int(meta['stamp_ns']) or math.dist(pose[:2],meta['map_chassis_xyz'][:2])>.25 or abs(s.angle_of(pose[2]-oldyaw))>math.radians(10):raise RuntimeError('SNAPSHOT_ANCHOR_CHANGED')
        data,_=node.snapshot();m=data['map'];info=m.info;g=np.asarray(m.data).reshape(info.height,info.width);org=[info.origin.position.x,info.origin.position.y];yaw=s.yaw_of(info.origin.orientation);rot=[[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]]
        ranked=plans(g,info.resolution,org,rot,pose,report);checks=[]
        for t in ranked:
            for goal in t['goals']:
                if not health():raise RuntimeError('HEALTH_CHANGED')
                ok,reason=s.preflight_path(node,goal);checks.append(dict(id=t['id'],goal=goal,accepted=bool(ok),reason=reason));
                if ok:
                    if not health():raise RuntimeError('HEALTH_CHANGED')
                    return dict(status='KNOWN_PREFIX_PREFLIGHT_OK',checks=checks,ranked=ranked,motion_authorized=False)
        return dict(status='NO_VERIFIED_PREFIX',checks=checks,ranked=ranked,motion_authorized=False)
    finally:
        ex.shutdown();th.join(timeout=3);node.destroy_node();rclpy.shutdown()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--live-preflight',action='store_true');a=ap.parse_args();r=json.loads(a.report.read_text());assert r['source']==a.snapshot.name and r['motion_authorized'] is False
    if a.live_preflight:out=live(a.snapshot,r)
    else:
        z=np.load(a.snapshot/'capture/SLAM_MAP.npz');rot=Rotation.from_quat(z['origin_quaternion']).as_matrix()[:2,:2];out=dict(status='OFFLINE_PREFIX_ONLY',ranked=plans(z['grid'],float(z['resolution']),z['origin_xyz'][:2],rot,r['pose_xy_m'],r),motion_authorized=False)
    print(json.dumps(out,indent=2,allow_nan=False))
