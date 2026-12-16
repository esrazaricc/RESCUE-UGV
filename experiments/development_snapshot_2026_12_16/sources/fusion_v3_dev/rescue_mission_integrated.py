#!/usr/bin/env python3
"""Bounded Gazebo mission: choose all supported aerial candidates; global guidance; existing verified Nav2 executor."""
import argparse, json, math, os, re, subprocess, sys, time
from pathlib import Path
import rescue_mission_plan as plan
BASE=Path(__file__).resolve().parent

def emit(tag,obj):print(tag,json.dumps(obj,allow_nan=False),flush=True)
def available():return next(int(l.split()[1])/1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
def require(ok,msg):plan.require(ok,msg)
def save(path,r):
    tmp=path.with_suffix('.tmp');plan.write(tmp,r);tmp.replace(path)
def invoke(args):subprocess.run([sys.executable,'-u',*map(str,args)],cwd=BASE,check=True)

def worker(path,argv):
    import rescue_aerial_guided_once_integrated as nav
    import rescue_aerial_guided_loop_v3 as v3
    r=plan.read(path);original=nav.rank_toward_hint;nav.load_hint=v3.fresh_hint
    def rank(c,pose,h):
        if h.get('usage')!='EXPLORATION_RANK_ONLY':return original(c,pose,h)
        require(r['status']=='PLAN_READY' and all(r[k] is False for k in ('registration_validated','localization_validated','motion_authorized')),'PLAN_INVALID')
        require(plan.dist(pose,r['pose_xy_m'])<=.10,'PLAN_POSE_CHANGED')
        matches=[p for p in r['targets'] if p['id']==h['id'] and plan.dist(p['xy_m'],h['xy_m'])<.02];require(len(matches)==1,'PLAN_TARGET_CHANGED')
        out=[]
        for v in matches[0]['goals']:
            require(all(math.isfinite(float(v[k])) for k in ('x','y','yaw','obstacle_clearance_m','local_length_m','global_cost_gain')),'NONFINITE_GOAL')
            require(v['obstacle_clearance_m']>=1.38 and .45<=v['local_length_m']<=5.5 and v['global_cost_gain']>=.35 and .4<=plan.dist((v['x'],v['y']),pose)<=6 and plan.dist((v['x'],v['y']),h['xy_m'])>=1.5,'GOAL_GEOMETRY_INVALID')
            require(v['strict_known_route'] is True and v['clearance_threshold_m']==1.0 and v['max_route_length_m']==6.0,'GOAL_POLICY_INVALID')
            out.append(v)
        emit('MISSION_RANKED',out);return out
    nav.rank_toward_hint=rank;sys.argv=[sys.argv[0],*argv];return nav.main()

def run_child(args,log):
    path=None;unresolved=False
    with log.open('w') as f:
        proc=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=BASE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                f.write(line);f.flush()
                if not line.startswith('LIVE_V4'):print(line,end='',flush=True)
                if 'STOP_SESSION_REQUIRED' in line:unresolved=True
                m=re.match(r'SEARCH_ONCE_RESULT (\S+) REPORT_DIR (.+)',line.strip())
                if m:path=Path(m[2])/'REPORT.json'
            rc=proc.wait()
        except KeyboardInterrupt:
            # Terminal SIGINT reaches child as well. Do not launch any further action.
            print('STOP_SESSION_REQUIRED: interrupted; use rescue_durdur.sh before another task',flush=True)
            raise
    require(path is not None and not unresolved,'STOP_SESSION_REQUIRED: missing or unresolved nav report')
    return rc,path,plan.read(path)

def choose_live(e,tracks):
    candidates=plan.supported(e);used=set();result=[]
    for c in candidates:
        found=[t for t in tracks if plan.dist(t['world_xy_m'],c['world_xy_m'])<=.5]
        require(len(found)<=1,'AMBIGUOUS_TARGET_ASSOCIATION')
        if found:t=found[0]
        else:
            t=dict(track_id=f'T{len(tracks)+1:03d}',world_xy_m=c['world_xy_m'],observations=0,status='PENDING');tracks.append(t)
        require(t['track_id'] not in used,'AMBIGUOUS_TARGET_ASSOCIATION');used.add(t['track_id']);t['observations']+=1;t['last_frame_id']=c['frame_local_id'];t['last_map_xy_m']=c['candidate_map_xy_m'];result.append(c)
    return result

def main():
    import rescue_aerial_guided_loop_v3 as v3
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--reference-nav',type=Path,required=True);ap.add_argument('--same-session',action='store_true');ap.add_argument('--execute-sim',action='store_true');ap.add_argument('--max-goals',type=int,choices=range(1,21),default=10);a=ap.parse_args()
    require(a.execute_sim and a.same_session,'EXPLICIT_SAME_SIM_SESSION_REQUIRED')
    os.environ['RESCUE_SIM_ROUTE_V63']='0';os.environ['RESCUE_SIM_ESCAPE_V64']='0'
    ref=a.reference_nav.resolve();prev=plan.read(ref);require(v3.stopped(prev),'REFERENCE_NAV_NOT_VERIFIED');require(not any(prev.get('post_stop_thermal_candidate',[])),'EXISTING_GROUND_CANDIDATE_VERIFY_FIRST')
    root=BASE/'mission_runs'/time.strftime('%Y%m%d_%H%M%S');root.mkdir(parents=True,exist_ok=False)
    report=dict(status='STARTED',steps=[],tracks=[],confirmed_victims=0,sensor_confirmed_victims=0,registration_validated=False,localization_validated=False,motion_authorized_by_perception=False,trained_vla_used=False,limitations=['Active multi-view verification at first RGB+thermal ground candidate; no ground-truth confirmation claim','No full-route guarantee; partial global guide is exploratory','No SDF or OBJ input','Bounded same-session simulation only']);visited=[prev['final_pose']];preferred=None
    save(root/'MISSION_REPORT.json',report);print('MISSION_DIR',root,flush=True)
    try:
        for step in range(1,a.max_goals+1):
            require(available()>=2200,'LOW_RAM_BEFORE_SNAPSHOT');run=root/f'step_{step:02d}';print('MISSION_STEP',step,'RAM_MIB',round(available()),flush=True)
            # Each movement uses fresh stationary snapshot; no stale cross-world map or hardcoded target.
            invoke([BASE/'registration_snapshot_v1.py','--out',run]);invoke([BASE/'rescue_aerial_guided_loop_v3.py','--replay',run]);invoke([BASE/'aerial_evidence_join_v1.py','--run',run]);ep=run/'AERIAL_EVIDENCE_JOIN_V1.json';e=plan.read(ep)
            targets=choose_live(e,report['tracks']);require(targets,'NO_SUPPORTED_AERIAL_TARGETS')
            save(root/'MISSION_REPORT.json',report)
            require(available()>=2200,'LOW_RAM_BEFORE_PLAN');rp=run/'MISSION_PLAN.json';p=plan.plan(run/'capture',run/'REGISTRATION_GEOMETRY_V1_REPORT.json',targets,visited,preferred);save(rp,p)
            emit('MISSION_PLAN',dict(order=p['order'],targets=[{k:v for k,v in t.items() if k not in ('goals','guide_xy_m')}|{'candidate_goals':len(t['goals'])} for t in p['targets']]))
            if not p['order']:report['status']='NO_GLOBAL_SEGMENT';break
            moved=False;terminal=False
            for n,tid in enumerate(p['order'],1):
                require(available()>=2050,'LOW_RAM_BEFORE_WORKER')
                t=next(t for t in p['targets'] if t['id']==tid);emit('MISSION_TARGET',dict(id=tid,world_xy_m=t['world_xy_m'],remaining_cost=t['remaining_cost'],full_hypothesis=t['full_hypothesis']))
                cmd=[Path(__file__).resolve(),'--worker',rp,'--aerial-evidence',ep,'--reference-nav',ref,'--target-id',tid,'--same-session','--execute-sim']
                rc,path,r=run_child(cmd,root/f'step_{step:02d}_attempt_{n:02d}.log');status=r['status'];entry=dict(step=step,target_id=tid,nav_report=str(path),status=status,full_hypothesis=t['full_hypothesis']);report['steps'].append(entry);save(root/'MISSION_REPORT.json',report)
                candidate=status in ('CANDIDATE_BEFORE_MOTION','CANDIDATE_DURING_MOTION') or any(r.get('post_stop_thermal_candidate',[]))
                if candidate:
                    require(rc==0,'CANDIDATE_STOP_UNCERTAIN')
                    if status!='CANDIDATE_BEFORE_MOTION':require(r.get('cancel_terminal_verified') is True and r.get('odometry_stopped_verified') is True,'STOP_SESSION_REQUIRED: candidate stop unverified')
                    report['status']='GROUND_CANDIDATE_STOP_VERIFY';report['candidate_nav_report']=str(path);terminal=True
                    check=root/'active_verification'
                    if available()>=2600:
                        rc2=subprocess.run([sys.executable,'-u',str(BASE/'rescue_verify_candidate.py'),'--reference-nav',str(path),'--same-session','--execute-sim','--out',str(check)],cwd=BASE).returncode
                        vr=check/'VERIFY_REPORT.json'
                        if vr.is_file():
                            result=plan.read(vr);report['ground_evidence']=str(vr);report['status']=result['status'];report['sensor_confirmed_victims']=int(result['sensor_confirmed_count']);report['confirmed_track']=result.get('confirmed_track')
                        else:report['status']='VERIFICATION_REPORT_MISSING'
                    else:report['status']='GROUND_CANDIDATE_EVIDENCE_INCOMPLETE';report['error']='LOW_RAM_BEFORE_ACTIVE_VERIFICATION'
                    break
                if status in ('NO_VERIFIED_ROUTE','NO_PROGRESS_TOWARD_AERIAL_HINT') and rc==2 and 'goal' not in r and not any(v.get('accepted') for v in r.get('route_checks',[])):
                    # No action dispatched; try another target using same fresh pose/evidence, V3 freshness guard still mandatory.
                    continue
                require(rc==0 and v3.stopped(r),'STOP_'+status)
                require(not any(plan.dist(r['final_pose'],v)<.35 for v in visited),'REVISITED_POSE')
                visited.append(r['final_pose']);ref=path;prev=r;preferred=t['world_xy_m'];entry['final_pose']=r['final_pose'];entry['planned_global_cost_gain']=r.get('goal',{}).get('global_cost_gain');moved=True;save(root/'MISSION_REPORT.json',report);emit('MISSION_PROGRESS',entry);break
            if terminal:break
            if not moved:report['status']='NO_TARGET_WITH_VERIFIED_ROUTE';break
        else:report['status']='BOUNDED_GOAL_LIMIT_REACHED'
    except KeyboardInterrupt:report['status']='STOP_SESSION_REQUIRED';report['error']='interrupted';print('STOP_SESSION_REQUIRED: run rescue_durdur.sh',flush=True)
    except Exception as exc:report['error']=str(exc);report['status']='MISSION_STOPPED' if report['status']!='GROUND_CANDIDATE_STOP_VERIFY' else report['status'];print('MISSION_ERROR',exc,flush=True)
    finally:save(root/'MISSION_REPORT.json',report);emit('MISSION_RESULT',dict(status=report['status'],confirmed_victims=report['confirmed_victims'],sensor_confirmed_victims=report['sensor_confirmed_victims'],attempts=len(report['steps']),report=str(root/'MISSION_REPORT.json')))
    return 0 if report['status']=='SENSOR_MULTI_VIEW_CONFIRMED' else 2

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--worker':raise SystemExit(worker(sys.argv[2],sys.argv[3:]))
    raise SystemExit(main())
