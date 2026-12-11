#!/usr/bin/env python3
"""Offline target evidence registry; no ROS, commands, training or validated identity.
Reads archived capture, shadow and RGB replay. Historical hints never become active targets.
"""
import argparse, hashlib, io, json, math, tarfile
from pathlib import Path
import numpy as np
from scipy.ndimage import label

TTL_NS=5_000_000_000  # development policy, not a validated tracking parameter
PAIR_NS=500_000_000
GATE_M=1.0

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def read_json(p): return json.loads(p.read_bytes())
def triplet(a):
    h=hashlib.sha256()
    for s in ('rgb','thermal','depth'):
        x=a[s]; h.update(str((x.shape,x.dtype)).encode()); h.update(x.tobytes())
    return h.hexdigest()
def xy_transform(world,map_pose,point):
    yaw=math.radians(map_pose[3]-world[3]); c,s=math.cos(yaw),math.sin(yaw)
    x,y=point[0]-world[0],point[1]-world[1]
    return [map_pose[0]+c*x-s*y,map_pose[1]+s*x+c*y]
def rotation(q):
    q=np.asarray(q,float); require(q.shape==(4,) and np.isfinite(q).all() and abs(np.linalg.norm(q)-1)<1e-5,'bad quaternion')
    x,y,z,w=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def ground_hypotheses(a,row):
    T,D=a['thermal'],a['depth']; cams=row['cameras']; d,t=cams['depth'],cams['thermal']; stamp=row['stamps_ns']['rgb']
    require(row['target_frame']=='map' and all(cams[s]['stamp_ns']==stamp for s in cams),'camera timestamp/frame mismatch')
    require(T.dtype==np.uint16 and D.dtype==np.float32 and T.shape==D.shape==a['rgb'].shape[:2],'sensor format')
    for k in ('intrinsics','target_from_optical_translation_m'):
        require(np.allclose(d[k],t[k],atol=1e-6,rtol=0),'camera metadata differs '+k)
    R=rotation(d['target_from_optical_quaternion_xyzw']); require(np.allclose(R,rotation(t['target_from_optical_quaternion_xyzw']),atol=1e-6,rtol=0),'camera rotation differs')
    fx,fy,cx,cy=d['intrinsics']; require(fx>0 and fy>0,'bad intrinsics')
    cc,n=label((T>=30000)&(T<=31800),structure=np.ones((3,3),int)); out=[]
    for i in range(1,n+1):
        v,u=np.where(cc==i); z=D[v,u]; valid=np.isfinite(z)&(z>=.1)&(z<=60)
        if valid.sum()<12 or valid.mean()<.5: continue
        z=z[valid].astype(float); p=np.stack([(u[valid]-cx)*z/fx,(v[valid]-cy)*z/fy,z],axis=1)@R.T+np.asarray(d['target_from_optical_translation_m'])
        out.append(dict(status='THERMAL_DEPTH_HYPOTHESIS',warm_pixels=len(u),valid_depth_pixels=int(valid.sum()),depth_median_m=float(np.median(z)),depth_span_m=float(np.ptp(z)),surface_map_m=np.median(p,axis=0).tolist(),extent_m=np.ptp(p,axis=0).tolist(),bbox_uv=[int(u.min()),int(v.min()),int(u.max()),int(v.max())],rgb_support=False,semantic_confirmed=False,motion_authorized=False))
    return out

def relation(a,g,registered=False):
    delta=abs(a['last_stamp_ns']-g['last_stamp_ns']); dist=math.dist(a['provisional_map_xy_m'],g['surface_map_m'][:2]); blockers=[]
    if delta>PAIR_NS: blockers.append('CROSS_SOURCE_TIME_GAP')
    if not registered: blockers.append('REGISTRATION_UNVALIDATED')
    if dist>GATE_M: blockers.append('DISTANCE_GATE')
    # This offline module never certifies identity or issues a target.
    return dict(aerial_id=a['archive_id'],ground_id=g['archive_id'],separation_m=dist,time_gap_s=delta/1e9,within_development_distance_gate=dist<=GATE_M,blockers=blockers,live_merge_allowed=False,identity_confirmed=False,motion_authorized=False)

def selftest():
    n=0
    def test(ok):
        nonlocal n
        require(ok,'self-test '+str(n+1)); n+=1
    test(np.allclose(xy_transform([1,2,0,0],[0,0,0,90],[2,2]),[0,1]))
    test(np.allclose(rotation([0,0,0,1]),np.eye(3)))
    a={'archive_id':'a','provisional_map_xy_m':[0,0],'last_stamp_ns':10_000_000_000};g={'archive_id':'g','surface_map_m':[.5,0,0],'last_stamp_ns':0}
    r=relation(a,g);test(r['within_development_distance_gate'] and 'CROSS_SOURCE_TIME_GAP' in r['blockers']);test('REGISTRATION_UNVALIDATED' in r['blockers'] and not r['live_merge_allowed'])
    test('DISTANCE_GATE' in relation(a,g|{'surface_map_m':[3,0,0]})['blockers'])
    test(not relation(a,g|{'last_stamp_ns':a['last_stamp_ns']},True)['live_merge_allowed'])
    test(len({triplet(dict(rgb=np.zeros((1,1,3),np.uint8),thermal=np.zeros((1,1),np.uint16),depth=np.ones((1,1),np.float32))) for _ in range(3)})==1)
    print('TARGET_EVIDENCE_SELFTEST_OK',n)

def build(archive,shadow_path,replay_path):
    sh=read_json(shadow_path); rp=read_json(replay_path)
    require(sh['status']=='RUNTIME_SHADOW_REPLAY_COMPLETE' and rp['status']=='AERIAL_RGB_REPLAY_COMPLETE','source status')
    for x in (sh,rp): require(all(x[k] is False for k in ('motion_authorized','registration_validated','localization_validated')),'source flags')
    with tarfile.open(archive,'r:gz') as tar:
        members={m.name:m for m in tar.getmembers() if m.isfile()}
        def get(name): return tar.extractfile(members[name]).read()
        def suffix(name):
            found=[k for k in members if k.endswith('/'+name)];require(len(found)==1,'missing or ambiguous '+name);return found[0]
        gn,an,pn=map(suffix,('STATIONARY_CAPTURE.json','AERIAL_CANDIDATES_V1.json','pose_audit.jsonl'))
        gr,ar=json.loads(get(gn)),json.loads(get(an)); poses=[json.loads(x) for x in get(pn).splitlines() if x.strip()]
        require(sha(get(an))==rp['source_sha256'],'aerial report hash mismatch')
        require(gr['model_sha256']==sh['package_hashes']['models/v4_kara_320.onnx'] and rp['model_sha256']==sh['package_hashes']['models/hava_yolo11n_640.onnx'],'model hash mismatch')
        require(gr['status']=='STATIONARY_CAPTURE_COMPLETE' and ar['status']=='AERIAL_CANDIDATES_COMPLETE','capture status')
        for x in (gr,ar):require(all(x[k] is False for k in ('motion_authorized','registration_validated','localization_validated')),'capture flags')
        def frames(cap,name,rows):
            require(cap['completed']==cap['requested']==len(cap['samples'])==len(rows),'capture length')
            ix={x['stamp_ns']:x for x in rows};require(len(ix)==len(rows),'duplicate stamps'); last=-1
            for row in cap['samples']:
                st=row['stamps_ns']['rgb'];require(st>last and all(x==st for x in row['stamps_ns'].values()),'capture timestamps'); last=st
                fn=row['file'];require(Path(fn).name==fn,'bad frame path')
                with np.load(io.BytesIO(get(str(Path(name).parent/fn))),allow_pickle=False) as z:a={k:z[k] for k in ('rgb','thermal','depth')}
                r=ix[st];require(triplet(a)==r['triplet_sha256'],'raw frame hash mismatch')
                yield row,a,r
        gs=[]; gh=set(); ast=[]; ah=set()
        for row,a,r in frames(gr,gn,sh['ground']):
            require(not r['default']['candidates'] and not row['rgb_boxes'],'expected RGB-negative stationary fixture')
            gh.add(r['triplet_sha256']);gs.append((row,ground_hypotheses(a,row)))
        refs={x['stamp_ns']:x for x in rp['samples']}; require(len(refs)==len(ar['samples']),'RGB replay length')
        for row,a,r in frames(ar,an,sh['aerial']):
            require(r['pair_association_agrees'] is True,'air association disagreement')
            ah.add(r['triplet_sha256']);ast.append((row,refs[row['stamps_ns']['rgb']],r))
        require(len(gh)==len(ah)==1,'fixture is not stationary repeated content; do not use as tracker')
        require(all(np.allclose(s['map_pose'],gs[0][0]['map_pose'],atol=1e-6,rtol=0) for s,_ in gs),'ground pose changed')
        require(all(h==gs[0][1] for _,h in gs),'ground geometry changed')
        require(all(x[1]['candidates']==ast[0][1]['candidates'] for x in ast),'air geometry or RGB support changed')
        base=next(p for p in poses if p['event']=='baseline_sample' and p['odom_stationary'] is True); last_pose=[p for p in poses if p.get('event')=='sample']
        # The audit stores its final full pose in summary.last; use that independent reference too.
        summary=next(p for p in reversed(poses) if p.get('event')=='summary'); end=summary['last'];require(end['odom_stationary'] is True,'end pose moving')
        air_last=ast[-1][0]['stamps_ns']['rgb']; ground_last=gs[-1][0]['stamps_ns']['rgb']; now=max(air_last,ground_last)
        ns=sha(get(an)+get(gn))[:12]; ground=[]; air=[]
        for i,g in enumerate(gs[-1][1]):
            ground.append(g|dict(archive_id=f'{ns}-G{i+1:02}',first_stamp_ns=gs[0][0]['stamps_ns']['rgb'],last_stamp_ns=ground_last,frame_count=len(gs),unique_triplets=len(gh),age_s=(now-ground_last)/1e9,fresh_at_replay_end=now-ground_last<=TTL_NS))
        for c in ast[-1][1]['candidates']:
            require(c['motion_authorized'] is False and c['rgb_support'] is True,'air candidate flags')
            w=c['visible_surface_world_m'];air.append(dict(archive_id=f'{ns}-{c["candidate_id"]}',source_id=c['candidate_id'],status='AERIAL_RGB_THERMAL_HYPOTHESIS',surface_world_m=w,provisional_map_xy_m=xy_transform(base['world'],base['map'],w),alternate_provisional_map_xy_m=xy_transform(end['world'],end['map'],w),confidence=c['rgb_box']['confidence'],first_stamp_ns=ast[0][0]['stamps_ns']['rgb'],last_stamp_ns=air_last,frame_count=len(ast),unique_triplets=len(ah),age_s=(now-air_last)/1e9,fresh_at_replay_end=now-air_last<=TTL_NS,semantic_confirmed=False,motion_authorized=False))
        hints=sorted((relation(a,g) for a in air for g in ground),key=lambda x:x['separation_m'])
        return dict(status='OFFLINE_TARGET_EVIDENCE_COMPLETE',source_hashes={'archive':sha(archive.read_bytes()),'shadow':sha(shadow_path.read_bytes()),'rgb_replay':sha(replay_path.read_bytes())},ground=ground,aerial=air,historical_relations=hints,summary=dict(ground_hypotheses=len(ground),aerial_hypotheses=len(air),historical_near_pairs=sum(x['within_development_distance_gate'] for x in hints),live_merges=0,ground_age_s=(now-ground_last)/1e9,active_navigation_targets=0),development_policy={'ttl_s':TTL_NS/1e9,'max_pair_gap_s':PAIR_NS/1e9,'distance_gate_m':GATE_M},registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['offline stationary fixture; archive IDs are not live tracking IDs','same-session assertion from archive provenance, not independently authenticated','warm band, min 12 pixels, depth bounds and timing gates are development heuristics, not trained or validated thresholds','surface projections assume metadata alignment; no geometric calibration proof','pose reference is historical and uses simulation truth only for offline evaluation','fresh_at_replay_end is relative to saved timestamps, never current live freshness','no fusion of surfaces, no confirmed identity, no VLA training or movement'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--shadow',type=Path);p.add_argument('--rgb-replay',type=Path);p.add_argument('--out',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    require(all(x is not None for x in (a.archive,a.shadow,a.rgb_replay,a.out)),'required paths');r=build(a.archive,a.shadow,a.rgb_replay);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(r['status'],json.dumps(r['summary']));print('NEAREST_HISTORICAL',json.dumps(r['historical_relations'][:1]));print('MOTION_AUTHORIZED false')
if __name__=='__main__':main()
