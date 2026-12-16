#!/usr/bin/env python3
"""One fresh, bounded Gazebo observation goal. No direct motor or TF publication.
Uses the existing V1 Nav2 execution/cancellation/route guards and V3 evidence checks.
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

BASE=Path(__file__).resolve().parent

def read(p): return json.loads(Path(p).read_text())
def dist(a,b): return math.hypot(float(a[0])-float(b[0]),float(a[1])-float(b[1]))
def require(cond,msg):
    if not cond: raise RuntimeError(msg)

def ranked(report,pose,hint):
    require(report.get('status')=='OFFLINE_VIEWPOINT_CANDIDATES','NO_VIEWPOINTS')
    require(all(report.get(k) is False for k in ('registration_validated','localization_validated','motion_authorized')),'VIEWPOINT_FLAGS_INVALID')
    require(report['target_id']==hint['id'] and dist(report['target_xy_m'],hint['xy_m'])<.02,'VIEWPOINT_HINT_MISMATCH')
    require(dist(report['pose_xy_m'],pose)<=.10,'VIEWPOINT_POSE_CHANGED')
    out=[]
    for v in report['viewpoints']:
        x,y=map(float,v['xy_m']); clearance=float(v['clearance_m']); length=float(v['grid_path_length_m']); block=float(v['aerial_ray_blocked_fraction']); unseen=float(v['aerial_ray_unobserved_fraction']); score=float(v['score'])
        if not all(map(math.isfinite,[x,y,clearance,length,block,unseen,score])):continue
        r=dist((x,y),hint['xy_m']); travel=dist((x,y),pose)
        if not (.85<=clearance and .4<=length<=6 and .35<=travel<=6 and 1.5<=r<=8 and 0<=block<=1 and 0<=unseen<=1 and dist(pose,hint['xy_m'])-r>=.20):continue
        yaw=math.atan2(hint['xy_m'][1]-y,hint['xy_m'][0]-x)
        out.append(dict(x=x,y=y,yaw=yaw,travel_yaw=math.atan2(y-pose[1],x-pose[0]),euclidean_m=travel,obstacle_clearance_m=clearance,clearance_threshold_m=.85,backtrack=False,is_frontier_cell=False,goal_yaw_selects_camera_view=True,score=-score,view_score=1-block,unknown_gain=0.,visual_gain=0.,aerial_hint_id=hint['id'],aerial_hint_distance_m=r,aerial_hint_progress_m=dist(pose,hint['xy_m'])-r,aerial_hint_view_error_deg=0.,aerial_selection_mode='TARGET_FRONTIER',frontier_ray_hits=int(v['frontier_ray_hits']),viewpoint_rank=int(v['rank']),aerial_ray_blocked_fraction=block,aerial_ray_unobserved_fraction=unseen,strict_known_route=True,max_route_length_m=6.))
    return out

def worker(args,reportpath):
    import rescue_aerial_guided_once_v1 as nav
    import rescue_aerial_guided_loop_v3 as v3
    original=nav.rank_toward_hint
    report=read(reportpath)
    nav.load_hint=v3.fresh_hint
    def rank(c,p,h):
        if h.get('usage')!='EXPLORATION_RANK_ONLY':return original(c,p,h)
        result=ranked(report,p,h)
        print('VIEWPOINT_RANKED',json.dumps(result),flush=True)
        return result
    nav.rank_toward_hint=rank
    sys.argv=[sys.argv[0],*args]
    return nav.main()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-nav',type=Path,required=True);p.add_argument('--initial-evidence',type=Path,required=True);p.add_argument('--target-id',default='A03');p.add_argument('--execute-sim',action='store_true');a=p.parse_args()
    mem=next(int(x.split()[1])/1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    print('RAM_PRECHECK_MIB',round(mem),flush=True)
    require(mem>=2200,'LOW_RAM_BEFORE_SNAPSHOT: close GUI; need 2200 MiB before computation')
    import rescue_aerial_guided_loop_v3 as v3
    ref=a.reference_nav.resolve(); require(v3.stopped(read(ref)),'REFERENCE_NAV_NOT_VERIFIED')
    e=read(a.initial_evidence); require(e['status']=='AERIAL_EVIDENCE_JOIN_COMPLETE','INITIAL_EVIDENCE_INVALID')
    c=[c for c in e['candidates'] if c['frame_local_id']==a.target_id and c['status']=='RGB_THERMAL_DEPTH_SUPPORTED'];require(len(c)==1,'INITIAL_TARGET_INVALID')
    world=c[0]['world_xy_m'];root=BASE/'viewpoint_once_v4'/time.strftime('%Y%m%d_%H%M%S');root.mkdir(parents=True,exist_ok=False)
    def call(*args,check=True): return subprocess.run([sys.executable,'-u',*map(str,args)],cwd=BASE,check=check,env=dict(os.environ,RESCUE_SIM_ROUTE_V63='0',RESCUE_SIM_ESCAPE_V64='0'))
    for i in range(1,4):
        run=root/f'snapshot_{i:02d}';rc=call(BASE/'registration_snapshot_v1.py','--out',run,check=False).returncode
        if rc==0:break
        check=read(run/'SNAPSHOT_CHECK.json')
        require(check.get('map_unchanged') is False and check.get('clock_brackets_aerial') is True and check.get('aerial_frames')==5 and check['pose_endpoint_delta_m']<=.02 and check['pose_endpoint_delta_deg']<=1,'SNAPSHOT_FAILURE_NOT_MAP_UPDATE')
        print('SNAPSHOT_RETRY_MAP_UPDATE',i,flush=True);time.sleep(2)
    else:raise RuntimeError('MAP_STILL_CHANGING_NO_GOAL')
    call(BASE/'rescue_aerial_guided_loop_v3.py','--replay',run);call(BASE/'aerial_evidence_join_v1.py','--run',run)
    ep=run/'AERIAL_EVIDENCE_JOIN_V1.json'; target=v3.choose_target(read(ep),world)
    require(dist(target['candidate_map_xy_m'],c[0]['candidate_map_xy_m'])<=.5,'MAP_HINT_SHIFT_TOO_LARGE')
    view=root/'viewpoints';call(BASE/'rescue_target_frontier_v4.py','--capture',run/'capture','--geometry',run/'REGISTRATION_GEOMETRY_V1_REPORT.json','--target-id',target['frame_local_id'],'--out',view)
    reportpath=view/'VIEWPOINT_REPORT.json';require(read(reportpath)['status']=='OFFLINE_VIEWPOINT_CANDIDATES','NO_REACHABLE_VIEWPOINT')
    print('VIEWPOINT_RUN',root,flush=True)
    mem=next(int(x.split()[1])/1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    print('RAM_BEFORE_WORKER_MIB',round(mem),flush=True)
    require(mem>=2050,'LOW_RAM_BEFORE_WORKER: navigation not started')
    args=['--worker',reportpath,'--aerial-evidence',ep,'--reference-nav',ref,'--target-id',target['frame_local_id'],'--same-session']
    if a.execute_sim:args.append('--execute-sim')
    try:return call(Path(__file__).resolve(),*args,check=False).returncode
    except KeyboardInterrupt:
        print('STOP_SESSION_REQUIRED: interrupted; run rescue_durdur.sh',flush=True);return 2

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--worker':raise SystemExit(worker(sys.argv[3:],sys.argv[2]))
    raise SystemExit(main())
