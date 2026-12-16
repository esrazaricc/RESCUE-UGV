#!/usr/bin/env python3
"""Offline, stationary-session association. No ROS, motion, or localization authorization."""
import argparse, json, math, hashlib
from pathlib import Path

HASH='2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811'

def xy(v):
    if not isinstance(v,list) or len(v)<2 or not all(math.isfinite(float(x)) for x in v[:2]):
        raise ValueError('invalid coordinate')
    return [float(x) for x in v[:2]]

def distance(a,b): return math.dist(a,b)

def read(p):
    raw=p.read_bytes(); return json.loads(raw),hashlib.sha256(raw).hexdigest()

def associate(air,ground,gate=1.0):
    # Only unambiguous one-to-one links. Never average surfaces or authorize movement.
    edges={(i,j):distance(a['map_xy_m'],g['map_xy_m']) for i,a in enumerate(air) for j,g in enumerate(ground)}
    eligible={(i,j) for (i,j),d in edges.items() if d<=gate}
    links={i:j for i,j in eligible if sum(k==i for k,l in eligible)==1 and sum(l==j for k,l in eligible)==1}
    rows=[]
    for i,a in enumerate(air):
        j=links.get(i); near=sorted((d,ground[k]['track_id']) for (l,k),d in edges.items() if l==i)
        rows.append(dict(candidate_id=f'A{i+1:02}',aerial=a,ground=ground[j] if j is not None else None,
            status='CROSS_SENSOR_ASSOCIATED_PROVISIONAL' if j is not None else 'AMBIGUOUS' if any(k==i for k,l in eligible) else 'AERIAL_ONLY_UNVERIFIED',
            separation_m=edges[i,j] if j is not None else None,nearest_ground_distance_m=near[0][0] if near else None,
            semantic_confirmed=False,localization_validated=False,motion_authorized=False))
    return rows,[g for j,g in enumerate(ground) if j not in links.values()]

def build(a,g,gate):
    if a.get('status')!='AERIAL_CANDIDATES_COMPLETE' or g.get('status')!='LIVE_STREAM_PASS' or g.get('model_sha256')!=HASH: raise ValueError('incomplete or unexpected source report')
    for r in (a,g):
        if r.get('motion_authorized') is not False or r.get('completed')!=r.get('requested') or len(r['samples'])!=r['completed']: raise ValueError('source gate failed')
    valid=[r for r in a['samples'] if r.get('anchor_check') is True and r.get('skew_ms')==0 and all(c.get('provisional_map_xy_m') is not None for c in r['candidates'])]
    if not valid: raise ValueError('no aerial sample with stationary anchor')
    last=valid[-1]; air=[]
    for c in last['candidates']:
        if c.get('status')!='THERMAL_DEPTH_HYPOTHESIS' or c.get('motion_authorized') is not False: raise ValueError('unexpected aerial candidate')
        air.append(dict(map_xy_m=xy(c['provisional_map_xy_m']),world_surface_m=c['visible_surface_world_m'],warm_pixels=c['warm_pixels'],components=c['components'],stamp_ns=last['stamps_ns']['rgb']))
    # For a stable ID ordering across this stationary replay only.
    air.sort(key=lambda c:(c['map_xy_m'][0],c['map_xy_m'][1]))
    ground=[]
    for t in g['tracks']:
        if t.get('motion_authorized') is not False: raise ValueError('unexpected ground track')
        hits=[s for s in g['samples'] if s.get('track_id')==t['track_id'] and s.get('evidence',{}).get('status')=='RGB_THERMAL_DEPTH_CANDIDATE']
        if not hits: raise ValueError('ground track has no supported observation')
        ground.append(dict(track_id=t['track_id'],map_xy_m=xy(t['observed_surface_center_map_m']),surface_center_map_m=t['observed_surface_center_map_m'],frames=t['frames'],last_stamp_ns=hits[-1]['stamps_ns']['rgb']))
    if len({t['track_id'] for t in ground})!=len(ground): raise ValueError('duplicate track ID')
    rows,unmatched=associate(air,ground,gate)
    return dict(status='OFFLINE_ASSOCIATION_COMPLETE',gate_m=gate,aerial_samples_with_anchor=len(valid),aerial_candidates=len(air),ground_tracks=len(ground),associated=sum(r['ground'] is not None for r in rows),targets=rows,unmatched_ground=unmatched,semantic_confirmed=False,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['operator asserts same stationary simulation session; not machine verified','sequential archived reports, not cross-source timestamp synchronization or live tracking','last valid aerial frame and accumulated ground surface center; no uncertainty fusion','heuristic distance gate, no independent ground truth, no navigation','aerial IDs are local to this replay, not persistent across sessions'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--aerial',type=Path,required=True);p.add_argument('--ground',type=Path,required=True);p.add_argument('--same-stationary-session',action='store_true');p.add_argument('--out',type=Path,default=Path('AIR_GROUND_MEMORY_V1.json'));a=p.parse_args()
    if not a.same_stationary_session: p.error('explicit same stationary session assertion required')
    ar,ah=read(a.aerial);gr,gh=read(a.ground);r=build(ar,gr,1.0);r['source_sha256']={'aerial':ah,'ground':gh};a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
    for t in r['targets']: print('TARGET',json.dumps(t,allow_nan=False))
    print('AIR_GROUND_MEMORY_COMPLETE',json.dumps({k:v for k,v in r.items() if k not in ('targets','unmatched_ground')}))
if __name__=='__main__':main()
