"""V68 read-only evidence gate. Never issues movement or modifies STOP locks."""
import json, math, statistics, argparse
from pathlib import Path

def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]

def finite_vector(x,n):
    return isinstance(x,list) and len(x)==n and all(type(v) in (float,int) and math.isfinite(v) for v in x)

def confirmed(row,target):
    im=target.get('image') or {}; pos=target.get('position',{}).get('estimated_center',{}).get('odom') or {}
    return (row.get('duplicate') is False and target.get('observed_this_frame') is True
            and target.get('state')=='MULTI_OBSERVATION_CONFIRMED' and target.get('verification',{}).get('confirmed') is True
            and im.get('stamp_ns')==row.get('stamp_ns') and im.get('thermal_support') is True
            and im.get('rgb_confidence') is not None and 'depth' in im.get('sensors',[])
            and pos.get('frame_id')=='rescue_ugv/odom' and pos.get('measured_this_frame') is True
            and pos.get('stamp_ns')==row.get('stamp_ns') and finite_vector(pos.get('xyz_m'),3)
            and target.get('identity',{}).get('status')=='STABLE')

def evaluate(records, cutoff_ns, now_ns=None):
    stamps=[r['stamp_ns'] for r in records]
    if any(type(t) is not int for t in stamps) or any(b<=a for a,b in zip(stamps,stamps[1:])):
        raise ValueError('CLOCK_RESET_OR_NONMONOTONIC')
    now=now_ns if now_ns is not None else (stamps[-1] if stamps else cutoff_ns)
    if now<cutoff_ns or (stamps and now<stamps[-1]):raise ValueError('CLOCK_RESET_OR_FUTURE_FRAME')
    groups={}; hist={}; latest={}
    for r in records:
        for x in r.get('targets',[]):
            tid=x['target_id']; latest[tid]=x
            if not confirmed(r,x):continue
            hist.setdefault(tid,[]).append((r['stamp_ns'],x))
            if cutoff_ns<r['stamp_ns']<=now and now-r['stamp_ns']<=2_000_000_000:
                groups.setdefault(tid,[]).append((r['stamp_ns'],x))
    tracks=[]
    for tid in sorted(latest):
        xs=groups.get(tid,[]); old=hist.get(tid,[]); last=latest[tid]
        pts=[x['position']['estimated_center']['odom']['xyz_m'] for _,x in xs]
        center=[statistics.median(c) for c in zip(*pts)] if pts else None
        consistent=bool(pts and max(math.dist(p,center) for p in pts)<=.35)
        current=bool(xs and last.get('observed_this_frame') is True and last.get('state')=='MULTI_OBSERVATION_CONFIRMED'
                     and last.get('image',{}).get('stamp_ns')==xs[-1][0])
        verified=len({t for t,_ in xs})>=2 and consistent and current
        map_ok=verified and all((x.get('position_map_m') or {}).get('map_status')=='VALID'
                    and (x.get('position_map_m') or {}).get('reliable') is True
                    and (x.get('position_map_m') or {}).get('validation',{}).get('validated') is True for _,x in xs)
        state=('LOCALIZATION_REVIEW_REQUIRED' if not map_ok else 'SUPERVISOR_PLAN_REVIEW_REQUIRED') if verified else 'REOBSERVE_REQUIRED'
        tracks.append(dict(track_id=tid, state=state,last_tracker_state=last.get('state'),historical_confirmed_frames=len(old),
                      last_confirmed_age_s=round((now-old[-1][0])/1e9,3) if old else None,
                      fresh_confirmed_frames=len(xs),fresh_odom_center=center,consistent=consistent,current=current,
                      map_reliable=bool(map_ok),motion_authorized=False,arrival_verified=False,person_count_confirmed=False))
    return dict(processed=len(records),duplicate_frames=sum(r.get('duplicate') is True for r in records),cutoff_ns=cutoff_ns,
                now_ns=now,tracks=tracks,confirmed_arrivals=0,motion_authorized=False,search_complete=False)

def replay(folder):
    events=rows(folder/'events.jsonl'); records=rows(folder/'tracks.jsonl')
    stop=next(e for e in reversed(events) if e['status']=='CHECK_STOP')
    stage=next(e for e in reversed(events) if e['status']=='STAGE_RESULT')
    if stage.get('idle') is not True or stage.get('stop_lock') is not True:raise ValueError('STOP_NOT_VERIFIED_IN_LOG')
    result=evaluate(records,stop['stamp_ns']); result['cutoff_kind']='CHECK_STOP_LOG_CONSERVATIVE'; result['live_stop_verified']=False
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
    print(json.dumps(replay(a.folder),indent=2,allow_nan=False))
