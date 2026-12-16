#!/usr/bin/env python3
"""Bounded simulation-only aerial-directed frontier exploration. Existing Nav2 executor owns motion."""
import argparse, json, math, os, re, subprocess, sys, time
from pathlib import Path
BASE=Path(__file__).resolve().parent

def read(p): return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n'); tmp.replace(p)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def dist(a,b): return math.hypot(float(a[0])-float(b[0]),float(a[1])-float(b[1]))
def mem(): return next(int(s.split()[1])/1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
def clear_memory():
    m=mem(); print('RAM_PRECHECK_MIB',round(m),flush=True); require(m>=2200,'LOW_RAM_BEFORE_SNAPSHOT')

def plan(capture,geometry,target_id,visited,out):
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    import registration_geometry_v1 as geo
    from rescue_viewpoint_diagnostic_v1 import graph
    row,depth,g,res,org,rot=geo.load_capture(capture); r=read(geometry)
    require(r['status']=='GEOMETRY_CANDIDATE' and r['ground_truth_used'] is False and r['aerial_stamp_ns']==row['stamps_ns']['rgb'],'GEOMETRY_INVALID')
    pose=np.asarray(read(capture/'MAP_REPORT.json')['map_chassis_xyz'][:2],float)
    idx=int(target_id.removeprefix('A'))-1; require(0<=idx<len(row['candidates']),'TARGET_INVALID')
    shift=np.asarray(r['world_from_map']['xy_m']); theta=math.radians(r['world_from_map']['yaw_deg'])
    target=geo.rotate(np.asarray(row['candidates'][idx]['visible_surface_world_m'][:2])-shift,-theta)
    require(np.isfinite(np.r_[pose,target,res]).all() and res>0,'INVALID_INPUT')
    h,w=g.shape
    def xy(c): return ((np.asarray(c)[...,::-1]+.5)*res)@rot.T+org
    def cell(p): return np.floor(((np.asarray(p)-org)@rot)/res).astype(int)[...,::-1]
    known_clear=distance_transform_edt(np.pad(g==0,1,constant_values=False))[1:-1,1:-1]*res-res/math.sqrt(2)
    # Unknown is never driveable. Separate obstacle clearance at goal from route disk clearance.
    obs_clear=distance_transform_edt(np.pad((g==0)|(g==-1),1,constant_values=True))[1:-1,1:-1]*res-res/math.sqrt(2)
    start=tuple(cell(pose)); local,_=graph((g==0)&(known_clear>=.85),start,res)
    cam=row['cameras']['depth']; fx,fy,cx,cy=cam['intrinsics']; v,u=np.where(np.isfinite(depth)&(depth>.1)&(depth<60)); z=depth[v,u]
    pts=Rotation.from_quat(cam['target_from_optical_quaternion_xyzw']).apply(np.c_[(u-cx)*z/fx,(v-cy)*z/fy,z])+cam['target_from_optical_translation_m']
    aerial_obs=cKDTree(geo.rotate(pts[pts[:,2]>.35,:2]-shift,-theta)); coverage=cKDTree(geo.rotate(pts[:,:2]-shift,-theta))
    initial=dist(pose,target); stride=max(1,round(.24/res)); directions=np.linspace(-math.pi,math.pi,72,endpoint=False); vec=np.c_[np.cos(directions),np.sin(directions)]; ranges=np.arange(.36,5.01,res/2)
    choices=[]; n_detour=0
    for c in np.argwhere(np.isfinite(local)&(local>=.4)&(local<=5.5)&(obs_clear>=1.38)):
        if c[0]%stride or c[1]%stride: continue
        p=xy(c); travel=dist(p,pose); rr=dist(p,target)
        if not (.4<=travel<=6 and rr>=1.5):continue
        if any(dist(p,v)<.70 for v in visited):continue
        # First unknown along each ray is a potential frontier observation, not a motion goal.
        rc=cell(p+vec[:,None,:]*ranges[None,:,None]); valid=(rc[...,0]>=0)&(rc[...,0]<h)&(rc[...,1]>=0)&(rc[...,1]<w)
        vals=np.full(valid.shape,-1,dtype=int); vals[valid]=g[rc[...,0][valid],rc[...,1][valid]]
        nonfree=vals!=0; ids=np.flatnonzero(nonfree.any(axis=1)); hits=[]
        for i in ids:
            j=int(np.argmax(nonfree[i]));
            if vals[i,j]!=-1:continue
            k=tuple(rc[i,j]); q=p+vec[i]*ranges[j]; hits.append((int(i),k,q))
        # Aerial geometry soft preference for a potentially open continuation beyond the frontier.
        # Never changes local occupancy or authorizes a path through unseen cells.
        best=None
        if hits:
            qs=np.array([hit[2] for hit in hits]); inds=np.array([hit[0] for hit in hits]); continuation=qs[:,None,:]+vec[inds,None,:]*np.array([.25,.5,.75,1.0])[None,:,None]
            openfrac=((aerial_obs.query(continuation)[0]>.22)&(coverage.query(continuation)[0]<.25)).mean(axis=1)
            toward=np.array([dist(q,target) for q in qs]); weights=1.0+.9*openfrac+.8*np.exp(-toward/6)
            for i in range(72):
                keep=np.minimum(abs(inds-i),72-abs(inds-i))<=7
                if not keep.any():continue
                unique=len({hits[j][1] for j in np.flatnonzero(keep)})
                value=float(weights[keep].mean())*min(unique,12)
                # Slight preference to target-facing directions, but side/rear headings allowed.
                yaw=float(directions[i]); bearing=math.atan2(target[1]-p[1],target[0]-p[0]); value+=.5*math.cos(yaw-bearing)
                if best is None or value>best[0]:best=(value,yaw,unique,float(openfrac[keep].mean()))
        gain=initial-rr
        if best is None:
            if gain<.25:continue
            best=(0.,math.atan2(target[1]-p[1],target[0]-p[0]),0,0.)
        # Allow detours only when they expose a frontier. Prefer information and shorter paths.
        if gain<.20 and best[2]==0:continue
        length=float(local[tuple(c)]); score=1.0*gain+.20*best[0]-.16*length+.25*best[3]
        mode='DIRECT' if gain>=.20 else 'DETOUR'; n_detour+=mode=='DETOUR'
        choices.append(dict(x=float(p[0]),y=float(p[1]),yaw=best[1],clearance=float(obs_clear[tuple(c)]),known_clearance=float(known_clear[tuple(c)]),length=length,score=float(score),hits=best[2],aerial_open_fraction=best[3],mode=mode,progress_m=gain))
    top=[]
    # Prefer informative frontiers regardless of progress sign; reserve slots for safe approach fallback.
    def add(pool,limit):
        for c in sorted(pool,key=lambda c:-c['score']):
            if len(top)>=limit:break
            if any(dist((c['x'],c['y']),(t['x'],t['y']))<.55 for t in top):continue
            top.append(c)
    add([c for c in choices if c['hits']>0],9);add([c for c in choices if c['mode']=='DIRECT'],12);add(choices,12)
    result=dict(status='PLAN_READY' if top else 'NO_NEW_SAFE_FRONTIER',pose_xy_m=pose.tolist(),target_xy_m=target.tolist(),target_id=target_id,candidate_count=len(choices),detour_count=n_detour,viewpoints=top,registration_validated=False,localization_validated=False,motion_authorized=False)
    save(out,result);print('CORRIDOR_PLAN',json.dumps(result),flush=True);return result

def ranked(report,pose,hint):
    require(report['status']=='PLAN_READY' and all(report.get(k) is False for k in ('registration_validated','localization_validated','motion_authorized')),'PLAN_INVALID')
    require(report['target_id']==hint['id'] and dist(report['target_xy_m'],hint['xy_m'])<.02 and dist(report['pose_xy_m'],pose)<=.10,'PLAN_POSE_OR_TARGET_CHANGED')
    out=[]
    for v in report['viewpoints']:
        x,y,yaw=v['x'],v['y'],v['yaw']; rr=dist((x,y),hint['xy_m']); travel=dist((x,y),pose)
        if not all(math.isfinite(float(v[k])) for k in ('x','y','yaw','clearance','known_clearance','length','score','aerial_open_fraction')):continue
        if not (v['clearance']>=1.38 and v['known_clearance']>=.85 and .4<=v['length']<=5.5 and .35<=travel<=6 and rr>=1.5):continue
        progress=dist(pose,hint['xy_m'])-rr
        if progress<.20 and v['hits']<=0:continue
        out.append(dict(x=x,y=y,yaw=yaw,travel_yaw=math.atan2(y-pose[1],x-pose[0]),euclidean_m=travel,obstacle_clearance_m=v['clearance'],clearance_threshold_m=.85,backtrack=False,is_frontier_cell=False,goal_yaw_selects_camera_view=True,score=v['score'],view_score=v['aerial_open_fraction'],unknown_gain=0.,visual_gain=0.,aerial_hint_id=hint['id'],aerial_hint_distance_m=rr,aerial_hint_progress_m=progress,aerial_hint_view_error_deg=math.degrees(abs(math.atan2(math.sin(yaw-math.atan2(hint['xy_m'][1]-y,hint['xy_m'][0]-x)),math.cos(yaw-math.atan2(hint['xy_m'][1]-y,hint['xy_m'][0]-x))))),aerial_selection_mode='DIRECT' if progress>=.20 else 'DETOUR',frontier_ray_hits=v['hits'],strict_known_route=True,max_route_length_m=6.))
    return out

def worker(path,args):
    import rescue_aerial_guided_once_v1 as nav
    import rescue_aerial_guided_loop_v3 as v3
    original=nav.rank_toward_hint; report=read(path); nav.load_hint=v3.fresh_hint
    def rank(c,p,h):
        if h.get('usage')!='EXPLORATION_RANK_ONLY':return original(c,p,h)
        result=ranked(report,p,h);print('CORRIDOR_RANKED',json.dumps(result),flush=True);return result
    nav.rank_toward_hint=rank;sys.argv=[sys.argv[0],*args];return nav.main()

def main():
    import rescue_aerial_guided_loop_v3 as v3
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--reference-nav',type=Path,required=True);ap.add_argument('--initial-evidence',type=Path,required=True);ap.add_argument('--target-id',default='A03');ap.add_argument('--max-goals',type=int,default=10,choices=range(1,16));ap.add_argument('--execute-sim',action='store_true');a=ap.parse_args();require(a.execute_sim,'EXPLICIT_SIM_ONLY_REQUIRED')
    clear_memory();ref=a.reference_nav.resolve(); prev=read(ref);require(v3.stopped(prev),'REFERENCE_NAV_NOT_VERIFIED');require(not any(prev.get('post_stop_thermal_candidate',[])),'EXISTING_GROUND_CANDIDATE_VERIFY_FIRST')
    e=read(a.initial_evidence);require(e['status']=='AERIAL_EVIDENCE_JOIN_COMPLETE','INITIAL_EVIDENCE_INVALID');m=[c for c in e['candidates'] if c['frame_local_id']==a.target_id and c['status']=='RGB_THERMAL_DEPTH_SUPPORTED'];require(len(m)==1,'INITIAL_TARGET_INVALID');world=m[0]['world_xy_m'];prior=m[0]['candidate_map_xy_m']
    root=BASE/'corridor_loop_v5'/time.strftime('%Y%m%d_%H%M%S');root.mkdir(parents=True,exist_ok=False); report=dict(status='STARTED',steps=[],target_world_hint=world,registration_validated=False,localization_validated=False,motion_authorized_by_perception=False);visited=[prev['final_pose']]; start=time.monotonic()
    env=dict(os.environ,RESCUE_SIM_ROUTE_V63='0',RESCUE_SIM_ESCAPE_V64='0');script=Path(__file__).resolve()
    def call(*args,check=True):return subprocess.run([sys.executable,'-u',*map(str,args)],cwd=BASE,env=env,check=check).returncode
    try:
        for i in range(1,a.max_goals+1):
            if time.monotonic()-start>900:report['status']='MISSION_TIME_LIMIT';break
            clear_memory(); print('CORRIDOR_STEP',i,flush=True)
            for attempt in range(1,4):
                run=root/f'step_{i:02d}_snapshot_{attempt}';rc=call(BASE/'registration_snapshot_v1.py','--out',run,check=False)
                if rc==0:break
                check=read(run/'SNAPSHOT_CHECK.json');require(check.get('map_unchanged') is False and check.get('clock_brackets_aerial') is True and check.get('aerial_frames')==5 and check['pose_endpoint_delta_m']<=.02 and check['pose_endpoint_delta_deg']<=1,'SNAPSHOT_FAILURE_NOT_MAP_UPDATE');clear_memory();time.sleep(2)
            else:raise RuntimeError('MAP_STILL_CHANGING')
            call(BASE/'rescue_aerial_guided_loop_v3.py','--replay',run);call(BASE/'aerial_evidence_join_v1.py','--run',run);ep=run/'AERIAL_EVIDENCE_JOIN_V1.json';c=v3.choose_target(read(ep),world);xy=c['candidate_map_xy_m'];require(dist(xy,prior)<=.5,'MAP_HINT_SHIFT_TOO_LARGE');prior=xy
            before=dist(prev['final_pose'],xy)
            if before<=1.5:report['status']='WITHIN_HINT_STANDOFF_NO_GROUND_CONFIRMATION';break
            vp=run/'CORRIDOR_PLAN.json';call(script,'--plan',run/'capture',run/'REGISTRATION_GEOMETRY_V1_REPORT.json',c['frame_local_id'],json.dumps(visited),vp)
            if read(vp)['status']!='PLAN_READY':report['status']='NO_NEW_SAFE_FRONTIER';break
            if time.monotonic()-start>900:report['status']='MISSION_TIME_LIMIT';break
            require(mem()>=2050,'LOW_RAM_BEFORE_WORKER');cmd=[sys.executable,'-u',str(script),'--worker',str(vp),'--aerial-evidence',str(ep),'--reference-nav',str(ref),'--target-id',c['frame_local_id'],'--same-session','--execute-sim']
            proc=subprocess.Popen(cmd,cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1);path=None;unresolved=False
            for line in proc.stdout:
                print(line,end='',flush=True)
                if 'STOP_SESSION_REQUIRED' in line:unresolved=True
                match=re.match(r'SEARCH_ONCE_RESULT (\S+) REPORT_DIR (.+)',line.strip())
                if match:path=Path(match[2])/'REPORT.json'
            rc=proc.wait();require(path is not None and not unresolved,'STOP_SESSION_REQUIRED: missing or unresolved report');r=read(path);status=r['status'];step=dict(step=i,nav_report=str(path),snapshot=str(run),status=status,distance_before_m=before);report['steps'].append(step);save(root/'LOOP_REPORT.json',report)
            if status=='CANDIDATE_BEFORE_MOTION' and rc==0:
                report['status']='GROUND_CANDIDATE_STOP_VERIFY';break
            if (status=='CANDIDATE_DURING_MOTION' or any(r.get('post_stop_thermal_candidate',[]))) and rc==0:
                require(r.get('cancel_terminal_verified') is True and r.get('odometry_stopped_verified') is True,'STOP_SESSION_REQUIRED: candidate stop unverified');report['status']='GROUND_CANDIDATE_STOP_VERIFY';break
            if rc!=0 or not v3.stopped(r):report['status']='STOP_'+status;break
            after=dist(r['final_pose'],xy);step.update(distance_after_m=after,actual_progress_m=before-after,selection_mode=r.get('goal',{}).get('aerial_selection_mode'));print('CORRIDOR_PROGRESS',json.dumps(step),flush=True)
            if any(dist(r['final_pose'],v)<.35 for v in visited):report['status']='REVISITED_POSE';break
            visited.append(r['final_pose']);ref=path;prev=r;save(root/'LOOP_REPORT.json',report)
        else:report['status']='BOUNDED_GOAL_LIMIT_REACHED'
    except KeyboardInterrupt:report['status']='STOP_SESSION_REQUIRED';print('STOP_SESSION_REQUIRED: interrupted; run rescue_durdur.sh',flush=True)
    except Exception as exc:report['status']='LOOP_STOPPED';report['error']=str(exc);print('LOOP_STOPPED',exc,flush=True)
    finally:save(root/'LOOP_REPORT.json',report);print('CORRIDOR_RESULT',json.dumps(report),flush=True);print('LOOP_REPORT',root/'LOOP_REPORT.json',flush=True)
    return 2 if report['status'].startswith(('STOP','LOOP_STOPPED')) else 0

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--plan':
        _,_,cap,geo,target,visited,out=sys.argv;plan(Path(cap),Path(geo),target,json.loads(visited),Path(out))
    elif len(sys.argv)>1 and sys.argv[1]=='--worker':raise SystemExit(worker(sys.argv[2],sys.argv[3:]))
    else:raise SystemExit(main())
