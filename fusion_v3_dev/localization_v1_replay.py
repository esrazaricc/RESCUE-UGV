"""Offline geometry replay, no ROS/motion. Uses archived simulator pose, not live TF."""
import argparse, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
from fusion_v3 import evidence_v3

FX=FY=160/math.tan(math.radians(40)); CX=159.5; CY=119.5
OFFSET=np.array([.36,0,.12])
# World-file model origins, evaluation only; not inputs to estimation.
REFERENCE={'victim_01':[9.53,-11.57,.10], 'victim_02':[-11.78,-10.23,.10], 'victim_03':[-8.57,9.79,.10]}

def rotation(r,p,y):
    cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])

def estimate(depth,thermal,box,pose):
    x0,y0,x1,y1=np.clip([np.floor(box[0]),np.floor(box[1]),np.ceil(box[2]),np.ceil(box[3])],0,[320,240,320,240]).astype(int)
    mask=np.zeros((240,320),bool); mask[y0:y1,x0:x1]=True
    mask &= (thermal>=30000)&(thermal<=31800)&np.isfinite(depth)&(depth>.1)&(depth<30)
    v,u=np.nonzero(mask); z=depth[v,u].astype(float)
    if len(z)<12: raise ValueError('insufficient valid support')
    # Optical coordinates right/down/forward; chassis axes forward/left/up.
    optical=np.column_stack(((u-CX)*z/FX,(v-CY)*z/FY,z))
    body=np.column_stack((optical[:,2],-optical[:,0],-optical[:,1]))+OFFSET
    pose=np.asarray(pose,float)
    if pose.shape!=(6,) or not np.isfinite(pose).all(): raise ValueError('invalid pose')
    world=body@rotation(*pose[3:]).T+pose[:3]
    med=np.median(world,axis=0); body_med=np.median(body,axis=0)
    return {'support_pixels':len(z),'optical_median_m':np.median(optical,axis=0).tolist(),'body_median_m':body_med.tolist(),'world_visible_surface_median_m':med.tolist(),'world_xy_surface_radius_p90_m':float(np.percentile(np.linalg.norm(world[:,:2]-med[:2],axis=1),90))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--downloads',type=Path,required=True); ap.add_argument('--out',type=Path,default=Path('LOCALIZATION_V1_RAPOR.json')); a=ap.parse_args()
    report=json.loads((a.downloads/'SEVDE_15_RAPOR.json').read_text()); assert report['model_sha256']=='2080c8284de177c74c6e8d794f439fdea5e96648cd1531e8f505d3f9083c8811'
    prefix='Sevde_Cevre_Dogrulama_Raporu/veri/ham_goruntuler/'
    rows=[]
    with zipfile.ZipFile(a.downloads/'Sevde_Cevre_Dogrulama_Raporu.zip') as z:
        capture=json.loads(z.read(prefix+'yakalama.json')); poses={v['dosya']:v for vv in capture['kazazedeler'].values() for v in vv if 'dosya' in v}
        for s in report['samples']:
            f=s['file']; blob=z.read(prefix+f)
            if hashlib.sha256(blob).hexdigest()!=s['sha256']: raise ValueError('hash mismatch '+f)
            meta=poses[f]; stamps={k:int(round(meta['meta'][name]['damga']*1e9)) for k,name in [('rgb','rgb'),('depth','derinlik'),('thermal','termal')]}
            if stamps!=s['stamps_ns'] or max(stamps.values())-min(stamps.values())>20_000_000: raise ValueError('stamp mismatch '+f)
            with np.load(io.BytesIO(blob),allow_pickle=False) as arrays:
                depth,thermal=arrays['derinlik'],arrays['termal']; ev=evidence_v3(depth,thermal,s['boxes'])
                row={'file':f,'victim_reference_id':s['victim'],'expected_visible':s['expected_visible'],'status':ev['status'],'motion_authorized':False,'localization_validated':False}
                candidates=[c for c in ev['candidates'] if c['status']=='RGB_THERMAL_DEPTH_CANDIDATE']
                if candidates:
                    c=max(candidates,key=lambda c:c['confidence']); row.update(estimate(depth,thermal,c['bbox'],meta['olculen_poz']))
                    ref=np.array(REFERENCE[s['victim']]); pred=np.array(row['world_visible_surface_median_m']); row['reference_origin_xy_error_m']=float(np.linalg.norm(pred[:2]-ref[:2]))
                rows.append(row); print(f, row['status'], 'xy_error_m=',row.get('reference_origin_xy_error_m'),flush=True)
    errors=[r['reference_origin_xy_error_m'] for r in rows if r['expected_visible'] and 'reference_origin_xy_error_m' in r]
    summary={'count':len(rows),'localized_visible':len(errors),'unexpected_localizations':sum(not r['expected_visible'] and 'reference_origin_xy_error_m' in r for r in rows),'median_xy_origin_error_m':float(np.median(errors)) if errors else None,'max_xy_origin_error_m':max(errors,default=None),'motion_authorized':False,'localization_validated':False,'registration_validated':False,'cached_boxes':True,'pose_source':'archived Gazebo measured pose; not time-verified live TF','limitations':['same selected development viewpoints, not independent test','visible surface median versus world model origin, not anatomical center','assumes camera pose and projection from Sevde report, no current TF or calibrated uncertainty','no robot control or action authorization']}
    a.out.write_text(json.dumps({**summary,'samples':rows},indent=2,allow_nan=False)); print('LOCALIZATION_V1_COMPLETE',json.dumps(summary,allow_nan=False))
if __name__=='__main__': main()
