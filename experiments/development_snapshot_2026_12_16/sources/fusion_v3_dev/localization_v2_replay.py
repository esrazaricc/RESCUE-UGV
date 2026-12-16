"""Offline multi-view point-cloud prototype. No ROS, no motion, no live TF.
Run next to fusion_v3.py and localization_v1_replay.py.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from fusion_v3 import evidence_v3
from localization_v1_replay import rotation

PREFIX='Sevde_Cevre_Dogrulama_Raporu/veri/'
MODEL='2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811'
GATE=2.5  # experimental association radius, not safety clearance
VOXEL=.025

def cloud(depth,thermal,box,pose,cam):
    if depth.shape!=(240,320) or thermal.shape!=depth.shape: raise ValueError('shape')
    box=np.asarray(box,float); pose=np.asarray(pose,float)
    if box.shape!=(4,) or pose.shape!=(6,) or not np.isfinite(box).all() or not np.isfinite(pose).all(): raise ValueError('invalid geometry')
    x0,y0,x1,y1=np.clip([np.floor(box[0]),np.floor(box[1]),np.ceil(box[2]),np.ceil(box[3])],0,[320,240,320,240]).astype(int)
    mask=np.zeros(depth.shape,bool); mask[y0:y1,x0:x1]=True
    mask &= (thermal>=30000)&(thermal<=31800)&np.isfinite(depth)&(depth>.1)&(depth<30)
    v,u=np.nonzero(mask); d=depth[v,u].astype(float)
    if len(d)<12: raise ValueError('too few pixels')
    fx=cam['width']/2/np.tan(cam['hfov']/2); cx=(cam['width']-1)/2; cy=(cam['height']-1)/2
    points=np.column_stack((d,-(u-cx)*d/fx,-(v-cy)*d/fx))
    offset=np.asarray(cam['pose_in_link'],float)
    body=points@rotation(*offset[3:]).T+offset[:3]
    return body@rotation(*pose[3:]).T+pose[:3]

def merge(points):
    allp=np.concatenate(points); keys=np.floor(allp/VOXEL).astype(np.int64)
    _,idx=np.unique(keys,axis=0,return_index=True); p=allp[idx]
    lo,hi=np.percentile(p,[2,98],axis=0)
    return (lo+hi)/2, lo,hi,len(p)

def associate(tracks,points,stamp,source):
    center=np.median(points,axis=0)
    close=[t for t in tracks if np.linalg.norm(center[:2]-merge(t['clouds'])[0][:2])<=GATE]
    if len(close)>1: return None,'AMBIGUOUS_ASSOCIATION'
    if close: t=close[0]
    else:
        t={'id':len(tracks)+1,'clouds':[],'stamps':[],'sources':[]}; tracks.append(t)
    if t['stamps'] and stamp<=t['stamps'][-1]: return None,'NON_MONOTONIC'
    t['clouds'].append(points); t['stamps'].append(stamp); t['sources'].append(source)
    return t['id'],'ACCUMULATED'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--downloads',type=Path,required=True); ap.add_argument('--out',type=Path,default=Path('LOCALIZATION_V2_RAPOR.json')); a=ap.parse_args()
    r=json.loads((a.downloads/'SEVDE_15_RAPOR.json').read_text()); assert r['model_sha256']==MODEL
    tracks=[]; rows=[]
    with zipfile.ZipFile(a.downloads/'Sevde_Cevre_Dogrulama_Raporu.zip') as z:
        g=json.loads(z.read(PREFIX+'geometri.json')); cap=json.loads(z.read(PREFIX+'ham_goruntuler/yakalama.json'))
        cam=next(s for s in g['sensorler']['robot'] if s['type']=='depth_camera'); assert (cam['width'],cam['height'])==(320,240)
        poses={v['dosya']:v for vv in cap['kazazedeler'].values() for v in vv if 'dosya' in v}
        for s in sorted(r['samples'],key=lambda s:s['stamps_ns']['rgb']):
            f=s['file']; blob=z.read(PREFIX+'ham_goruntuler/'+f); assert hashlib.sha256(blob).hexdigest()==s['sha256'], f
            m=poses[f]; stamps={k:int(round(m['meta'][n]['damga']*1e9)) for k,n in [('rgb','rgb'),('depth','derinlik'),('thermal','termal')]}
            assert stamps==s['stamps_ns'] and max(stamps.values())-min(stamps.values())<=20_000_000
            row={'file':f,'stamp_ns':stamps['rgb'],'reference_id':s['victim'],'expected_visible':s['expected_visible'],'motion_authorized':False}
            with np.load(io.BytesIO(blob),allow_pickle=False) as ar:
                d,t=ar['derinlik'],ar['termal']; ev=evidence_v3(d,t,s['boxes']); row['status']=ev['status']; cs=[c for c in ev['candidates'] if c['status']=='RGB_THERMAL_DEPTH_CANDIDATE']
                if cs:
                    p=cloud(d,t,max(cs,key=lambda c:c['confidence'])['bbox'],m['olculen_poz'],cam)
                    # The reference identity is NOT supplied to association or estimation.
                    tid,status=associate(tracks,p,stamps['rgb'],len(rows)); row.update(track_id=tid,association=status,view_surface_median_m=np.median(p,axis=0).tolist())
            rows.append(row)
    results=[]; single_errors=[]
    for row in rows:
        if 'view_surface_median_m' in row:
            ref=np.array(g['kazazedeler'][row['reference_id']]['merkez']); single_errors.append(float(np.linalg.norm((np.array(row['view_surface_median_m'])-ref)[:2])))
    for t in tracks:
        c,lo,hi,n=merge(t['clouds']); rr=[rows[i] for i in t['sources']]; ids=sorted(set(x['reference_id'] for x in rr)); out={'track_id':t['id'],'views':len(rr),'voxel_count':n,'center_m':c.tolist(),'observed_extent_m':(hi-lo).tolist(),'reference_ids_evaluation_only':ids,'motion_authorized':False,'localization_validated':False}
        if len(ids)==1:
            ref=np.array(g['kazazedeler'][ids[0]]['merkez']); out['xy_center_error_m']=float(np.linalg.norm((c-ref)[:2])); out['reference_center_m']=ref.tolist()
            out['per_view_xy_error_m']=[float(np.linalg.norm((np.array(x['view_surface_median_m'])-ref)[:2])) for x in rr]
        results.append(out); print('TRACK',json.dumps(out),flush=True)
    errs=[x['xy_center_error_m'] for x in results if 'xy_center_error_m' in x]
    summary={'count':len(rows),'candidate_views':sum('track_id' in x for x in rows),'associated_views':sum(x.get('track_id') is not None for x in rows),'tracks':len(results),'mixed_reference_tracks':sum(len(x['reference_ids_evaluation_only'])>1 for x in results),'single_view_median_xy_center_error_m':float(np.median(single_errors)),'single_view_max_xy_center_error_m':max(single_errors),'multi_view_median_xy_center_error_m':float(np.median(errs)) if errs else None,'multi_view_max_xy_center_error_m':max(errs,default=None),'motion_authorized':False,'localization_validated':False,'registration_validated':False,'cached_boxes':True,'limitations':['same 15 development views; no independent test','archived teleported poses, no time-verified live TF','heuristic 2.5m association, 2.5cm voxel, 2-98 percentile bounding midpoint; not validated for nearby victims or outliers','only top supported detection per frame; not full multi-object tracker','reference identities and geometric centers used only in evaluation; not anatomical center','no robot control or safety clearance']}
    a.out.write_text(json.dumps({**summary,'track_results':results,'samples':rows},indent=2,allow_nan=False));print('LOCALIZATION_V2_COMPLETE',json.dumps(summary,allow_nan=False))
if __name__=='__main__':main()
