#!/usr/bin/env python3
"""Bounded Gazebo-only loop V3 with limited detours using existing snapshot, Arzu replay, join and V1 navigation.
No motor/TF publication here. Stop on any uncertain registration or navigation result.
"""
import argparse, hashlib, json, math, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
BASE=Path.home()/'fusion_v3_dev'
MODELBASE=Path.home()/'arzu_runtime_v3_review/ARZU_PERCEPTION_RUNTIME_V3'

def read(p): return json.loads(Path(p).read_text())
def save(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def distance(a,b): return math.hypot(float(a[0])-float(b[0]),float(a[1])-float(b[1]))
def angle(a,b): return abs(math.atan2(math.sin(a-b),math.cos(a-b)))
def stopped(r):
    return r.get('status')=='NAV2_SUCCEEDED' and r.get('odometry_stopped_verified') is True and r.get('cancel_terminal_verified') is True and len(r.get('final_pose',[]))==3

def replay(run):
    sys.path.insert(0,str(MODELBASE))
    from perception_runtime import PerceptionRuntime
    runtime=PerceptionRuntime(config=MODELBASE/'config.json',sources=('aerial',))
    cap=run/'capture'; report=read(cap/'AERIAL_CANDIDATES_V1.json'); results=[]; hashes=set()
    for sample in report['samples']:
        with np.load(cap/sample['file'],allow_pickle=False) as z:
            rgb,thermal,depth=(z[k].copy() for k in ('rgb','thermal','depth'))
        h=hashlib.sha256()
        for arr in (rgb,thermal,depth): h.update(arr.tobytes())
        hashes.add(h.hexdigest()); stamps=sample['stamps_ns']
        results.append(runtime.infer(source='aerial',stamp_ns=stamps['rgb'],rgb=rgb,thermal=thermal,depth=depth,sensor_stamps_ns=stamps))
    save(run/'ARZU_AERIAL_RUNTIME_REPORT.json',dict(status='AERIAL_RUNTIME_REPLAY_COMPLETE',frames=len(results),unique_sensor_contents=len(hashes),registration_validated=False,localization_validated=False,motion_authorized=False,results=results))

def fresh_hint(path, reference, pose, now_ns, target_id=None):
    # V1 accepts only aerial data preceding the reference navigation. Here the
    # reference ended BEFORE the fresh stationary snapshot, so validate that order.
    path=Path(path); e=read(path); n=read(reference); folder=path.parent
    before=read(folder/'MAP_BEFORE.json'); after=read(folder/'MAP_AFTER.json'); check=read(folder/'SNAPSHOT_CHECK.json'); g=read(folder/'REGISTRATION_GEOMETRY_V1_REPORT.json')
    require(stopped(n),'REFERENCE_NAV_NOT_VERIFIED')
    require(e.get('status')=='AERIAL_EVIDENCE_JOIN_COMPLETE' and g.get('status')=='GEOMETRY_CANDIDATE' and g.get('ground_truth_used') is False,'GEOMETRY_UNCERTAIN')
    require(all(e.get(k) is False for k in ('registration_validated','localization_validated','motion_authorized')),'EVIDENCE_FLAGS_INVALID')
    require(check.get('map_unchanged') is True and check.get('clock_brackets_aerial') is True and check['pose_endpoint_delta_m']<=.02 and check['pose_endpoint_delta_deg']<=1,'SNAPSHOT_UNCERTAIN')
    stamp=int(e['aerial_stamp_ns']); navlast=max(int(s['stamp_ns']) for s in n['samples']); age=(now_ns-stamp)/1e9
    require(0<navlast<=before['receipt_clock_ns']<=stamp<=after['receipt_clock_ns']<=now_ns and 0<=age<=120,'FRESHNESS_OR_SESSION_CLOCK_FAILED')
    from scipy.spatial.transform import Rotation
    snap_yaw=float(Rotation.from_quat(after['map_chassis_quat']).as_euler('xyz')[2])
    require(distance(pose,n['final_pose'])<=.25 and angle(pose[2],n['final_pose'][2])<=math.radians(10) and distance(pose,after['map_chassis_xyz'])<=.10 and angle(pose[2],snap_yaw)<=math.radians(5),'REFERENCE_OR_SNAPSHOT_POSE_CHANGED')
    choices=[]
    for c in e['candidates']:
        if c.get('status')!='RGB_THERMAL_DEPTH_SUPPORTED' or not all(c.get(k) is True for k in ('rgb_support','thermal_support','depth_valid')):continue
        if any(c.get(k) is not False for k in ('registration_validated','localization_validated','motion_authorized')):continue
        xy=c['candidate_map_xy_m']; conf=float(c['confidence']); iou=float(c['thermal_bbox_iou'])
        if len(xy)!=2 or not all(math.isfinite(float(v)) for v in xy) or not 0<=conf<=1 or not .5<=iou<=1:continue
        if target_id and c['frame_local_id']!=target_id:continue
        choices.append(dict(id=c['frame_local_id'],xy_m=list(map(float,xy)),confidence=conf,distance_m=distance(pose,xy)))
    require(bool(choices),'NO_SUPPORTED_AERIAL_HINT')
    hint=min(choices,key=lambda x:(x['distance_m'],-x['confidence']))
    hint.update(aerial_stamp_ns=stamp,age_sim_s=age,reference_pose_delta_m=distance(pose,n['final_pose']),registration_validated=False,motion_authorized=False,usage='EXPLORATION_RANK_ONLY')
    return hint

def choose_target(e,world):
    eligible=[c for c in e['candidates'] if c.get('status')=='RGB_THERMAL_DEPTH_SUPPORTED' and distance(c['world_xy_m'],world)<=.5]
    require(len(eligible)==1,'TARGET_ASSOCIATION_UNCERTAIN')
    return eligible[0]

def rank_with_detours(candidates, pose, hint, visited, allow_detour):
    """Only rank existing planner goals. No synthetic poses or relaxed path checks."""
    tx,ty=map(float,hint['xy_m']); initial=distance(pose,(tx,ty))
    direct=[]; detours=[]; rejected={}
    def reject(reason): rejected[reason]=rejected.get(reason,0)+1
    for raw in candidates[:12]:
        c=dict(raw); x,y,yaw=map(float,(c['x'],c['y'],c['yaw']))
        if not all(math.isfinite(v) for v in (x,y,yaw)): reject('nonfinite'); continue
        d=distance((x,y),(tx,ty)); gain=initial-d
        if d<1.5: reject('standoff'); continue
        if any(distance((x,y),v)<.60 for v in visited): reject('visited'); continue
        view=math.degrees(angle(math.atan2(ty-y,tx-x),yaw))
        c.update(aerial_hint_id=hint['id'],aerial_hint_distance_m=round(d,4),aerial_hint_progress_m=round(gain,4),aerial_hint_view_error_deg=round(view,3),aerial_selection_mode='DIRECT' if gain>=.20 else 'DETOUR')
        if gain>=.20: direct.append(c)
        elif allow_detour and gain>=-2.0: detours.append(c)
        else: reject('detour_limit')
    direct.sort(key=lambda c:(c['aerial_hint_view_error_deg']>30,-c['aerial_hint_progress_m'],c['aerial_hint_view_error_deg']))
    detours.sort(key=lambda c:(-float(c.get('unknown_gain',0)), -float(c.get('visual_gain',0)), -c['aerial_hint_progress_m'],c['aerial_hint_view_error_deg']))
    print('AERIAL_RANK_DIAGNOSTIC',json.dumps(dict(raw=len(candidates),direct=len(direct),detour=len(detours),rejected=rejected)),flush=True)
    return direct+detours


def selftest_v3():
    pose=(0.,0.,0.); hint={'id':'A03','xy_m':[0.,-5.]}
    def c(x,y): return dict(x=x,y=y,yaw=0.,unknown_gain=.2,visual_gain=.3)
    raw=[c(0,-2),c(2,0),c(0,3),c(0,-4.5)]
    r=rank_with_detours(raw,pose,hint,[pose],True)
    assert [x['aerial_selection_mode'] for x in r]==['DIRECT','DETOUR']
    assert len(rank_with_detours(raw,pose,hint,[pose],False))==1
    assert not rank_with_detours([c(2,0)],pose,hint,[pose,(2,0)],True)
    assert not rank_with_detours([],pose,hint,[pose],True)
    assert raw[0]['yaw']==r[0]['yaw'] and 'aerial_selection_mode' not in raw[0]
    print('DETOUR_SELFTEST_OK 5',flush=True)


def worker(args):
    import rescue_aerial_guided_once_v1 as nav
    nav.load_hint=fresh_hint
    original=nav.rank_toward_hint
    visited=json.loads(os.environ['RESCUE_V3_VISITED'])
    allow_detour=os.environ['RESCUE_V3_DETOUR']=='1'
    def rank(c,p,h):
        # Preserve V1's built-in unit tests; apply V3 only to validated live hints.
        if h.get('usage')!='EXPLORATION_RANK_ONLY': return original(c,p,h)
        return rank_with_detours(c,p,h,visited,allow_detour)
    nav.rank_toward_hint=rank
    sys.argv=[sys.argv[0],*args]
    return nav.main()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--reference-nav',type=Path,required=True); p.add_argument('--initial-evidence',type=Path,required=True); p.add_argument('--target-id',default='A03'); p.add_argument('--max-goals',type=int,default=4,choices=range(1,7)); p.add_argument('--execute-sim',action='store_true'); a=p.parse_args()
    require(a.execute_sim,'Explicit --execute-sim required')
    ref=a.reference_nav.resolve(); prev=read(ref); require(stopped(prev),'REFERENCE_NAV_NOT_VERIFIED')
    initial=read(a.initial_evidence); require(initial['status']=='AERIAL_EVIDENCE_JOIN_COMPLETE','INITIAL_EVIDENCE_INVALID')
    matches=[c for c in initial['candidates'] if c['frame_local_id']==a.target_id and c.get('status')=='RGB_THERMAL_DEPTH_SUPPORTED']; require(len(matches)==1,'INITIAL_TARGET_INVALID'); world=matches[0]['world_xy_m']; prior_xy=matches[0]['candidate_map_xy_m']
    root=BASE/'aerial_guided_loop_v3'/time.strftime('%Y%m%d_%H%M%S'); root.mkdir(parents=True,exist_ok=False)
    result={'status':'STARTED','steps':[],'target_world_hint':world,'registration_validated':False,'localization_validated':False,'motion_authorized_by_perception':False}
    visited=[prev['final_pose']]; detours_used=0
    def call(args): subprocess.run([sys.executable,'-u',*map(str,args)],cwd=BASE,check=True)
    try:
        for i in range(1,a.max_goals+1):
            run=root/f'step_{i:02d}'; print('LOOP_STEP',i,flush=True)
            call([BASE/'registration_snapshot_v1.py','--out',run]); call([Path(__file__).resolve(),'--replay',run]); call([BASE/'aerial_evidence_join_v1.py','--run',run])
            ep=run/'AERIAL_EVIDENCE_JOIN_V1.json'; e=read(ep); c=choose_target(e,world); xy=c['candidate_map_xy_m']
            require(distance(xy,prior_xy)<=.5,'MAP_HINT_SHIFT_TOO_LARGE'); prior_xy=xy
            before=distance(prev['final_pose'],xy)
            if before<=1.5: result['status']='WITHIN_HINT_STANDOFF_NO_FURTHER_MOTION'; break
            # V1 child prints its actual report directory. No independent goal sender.
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--aerial-evidence',str(ep),'--reference-nav',str(ref),'--target-id',c['frame_local_id'],'--same-session','--execute-sim']
            env=dict(os.environ,RESCUE_V3_VISITED=json.dumps(visited),RESCUE_V3_DETOUR='1' if detours_used<2 else '0')
            proc=subprocess.Popen(cmd,cwd=BASE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            line_report=None; unresolved=False
            try:
                for line in proc.stdout:
                    print(line,end='',flush=True)
                    if 'STOP_SESSION_REQUIRED' in line: unresolved=True
                    m=re.match(r'SEARCH_ONCE_RESULT (\S+) REPORT_DIR (.+)',line.strip())
                    if m: line_report=Path(m.group(2))/'REPORT.json'
                rc=proc.wait()
            except KeyboardInterrupt:
                # Do not launch another goal; stop the entire simulation session.
                print('STOP_SESSION_REQUIRED: interrupted; run rescue_durdur.sh',flush=True); raise
            require(not unresolved and line_report is not None,'STOP_SESSION_REQUIRED: missing or unresolved navigation report')
            r=read(line_report); status=r['status']; step={'step':i,'nav_report':str(line_report),'status':status,'distance_before_m':before,'snapshot':str(run)}; result['steps'].append(step); save(root/'LOOP_REPORT.json',result)
            if status in ('CANDIDATE_BEFORE_MOTION','CANDIDATE_DURING_MOTION'):
                result['status']=status; break
            if rc!=0 or not stopped(r): result['status']='STOP_'+status; break
            after=distance(r['final_pose'],xy); step.update(distance_after_m=after,actual_progress_m=before-after); print('ACTUAL_HINT_PROGRESS',json.dumps(step),flush=True)
            actual=before-after
            mode=r.get('goal',{}).get('aerial_selection_mode')
            step['selection_mode']=mode
            require(mode in ('DIRECT','DETOUR'),'UNKNOWN_SELECTION_MODE')
            if mode=='DETOUR': detours_used+=1
            if mode=='DIRECT' and actual<.10: result['status']='INSUFFICIENT_ACTUAL_PROGRESS'; break
            if actual< -2.25: result['status']='ACTUAL_DETOUR_LIMIT_EXCEEDED'; break
            if any(distance(r['final_pose'],v)<.35 for v in visited): result['status']='REVISITED_POSE'; break
            visited.append(r['final_pose']); result['detours_used']=detours_used
            ref=line_report; prev=r
        else: result['status']='BOUNDED_GOAL_LIMIT_REACHED'
    except (Exception,KeyboardInterrupt) as exc:
        result['status']='LOOP_STOPPED'; result['error']=f'{type(exc).__name__}: {exc}'; print('LOOP_STOPPED',result['error'],flush=True)
    finally:
        save(root/'LOOP_REPORT.json',result); print('LOOP_RESULT',json.dumps(result),flush=True); print('LOOP_REPORT',root/'LOOP_REPORT.json',flush=True)
    return 2 if result['status']=='LOOP_STOPPED' or result['status'].startswith('STOP_') else 0

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']: selftest_v3(); raise SystemExit(0)
    if len(sys.argv)>1 and sys.argv[1]=='--worker': raise SystemExit(worker(sys.argv[2:]))
    if len(sys.argv)>1 and sys.argv[1]=='--replay': replay(Path(sys.argv[2])); raise SystemExit(0)
    raise SystemExit(main())
