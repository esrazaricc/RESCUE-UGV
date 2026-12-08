#!/usr/bin/env python3
"""Offline training-only camera rigs in an isolated copy of the full rescue world."""
import argparse, copy, hashlib, json, math, os, random, sys, uuid, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import collect as c

SOURCE=Path('sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf')
PROMPT='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
VICTIMS=('victim_01','victim_02','victim_03')

def inspect(source,check_assets=True):
    tree=ET.parse(source);w=tree.getroot().find('world')
    if w is None:raise ValueError('WORLD_MISSING')
    robot=w.find("model[@name='rescue_ugv']")
    if robot is None:raise ValueError('ROBOT_MISSING')
    cameras={k:robot.find(f".//sensor[@name='{name}']/camera") for k,name in [('rgb','front_camera'),('depth','victim_depth_camera')]}
    for k,cam in cameras.items():
        if cam is None or [cam.findtext('image/width'),cam.findtext('image/height')]!=['320','240']:raise ValueError('CAMERA_SCHEMA '+k)
    poses={n:[float(x) for x in w.find(f"model[@name='{n}']/pose").text.split()] for n in VICTIMS}
    if check_assets:
        missing=sorted({str((source.parent/u.text).resolve()) for m in w.findall('model') if m.get('name') not in ('rescue_ugv','aerial_recon') for u in m.findall('.//mesh/uri') if not (source.parent/u.text).resolve().is_file()})
        if missing:raise FileNotFoundError('MISSING_MESHES '+json.dumps(missing))
    return tree,w,cameras,poses

def plan(i,poses,seed):
    region=i//8;j=i%8;victim=VICTIMS[region];x,y=poses[victim][:2];rng=random.Random(seed+i*10007)
    # Hold out the entire third victim neighborhood. Validation is within the two training neighborhoods.
    split='test' if region==2 else 'val' if j in (2,6) else 'train'
    angle=j*math.pi/4+rng.uniform(-.12,.12);dist=rng.uniform(2.1,4.6)
    cx=x+dist*math.cos(angle);cy=y+dist*math.sin(angle)
    # Keep virtual camera within world boundary. Not a robot reachability guarantee.
    cx=max(-14.2,min(14.2,cx));cy=max(-14.2,min(14.0,cy))
    yaw=math.atan2(y-cy,x-cx)
    views={f'view{k}':(cx,cy,.33,yaw+off) for k,off in enumerate((-.48,0,.48,math.pi))}
    return dict(id=f'complex_{i:03d}',split=split,region=victim,views=views,virtual_camera=True,teacher_pose_only=True)

def make_world(source,dest,spec,check_assets=True):
    tree,w,cameras,_=inspect(source,check_assets);cams={k:copy.deepcopy(v) for k,v in cameras.items()}
    name='vla_training_'+spec['id'];w.set('name',name)
    for m in list(w.findall('model')):
        if m.get('name') in ('rescue_ugv','aerial_recon'):w.remove(m);continue
        if m.findtext('static')!='true':raise ValueError('NONSTATIC_MODEL '+m.get('name'))
        for parent in m.iter():
            for p in list(parent.findall('plugin')):parent.remove(p)
        for u in m.findall('.//mesh/uri'):u.text=str((source.parent/u.text).resolve())
        for v in m.findall('.//visual'):
            c.sub(c.sub(v,'plugin',filename='gz-sim-label-system',name='gz::sim::systems::Label'),'label',10 if m.get('name') in VICTIMS else 2)
    for p in list(w.findall('plugin')):
        if p.get('filename') not in {'gz-sim-sensors-system','gz-sim-physics-system','gz-sim-scene-broadcaster-system'}:w.remove(p)
    for view,(x,y,z,yaw) in spec['views'].items():
        m=c.sub(w,'model',name='rig_'+view);c.sub(m,'static','true');c.sub(m,'pose',f'{x} {y} {z} 0 0 {yaw}');l=c.sub(m,'link',name='sensor_link')
        for kind,typ in [('rgb','camera'),('seg','segmentation'),('depth','depth_camera')]:
            s=c.sub(l,'sensor',name=kind,type=typ);c.sub(s,'always_on','true');c.sub(s,'update_rate','2');c.sub(s,'topic',f'/{name}/{view}/{kind}')
            cam=copy.deepcopy(cams['depth' if kind=='depth' else 'rgb']);s.append(cam)
            for tag in ('camera_info_topic','trigger_topic','triggered','save','optical_frame_id'):
                e=cam.find(tag)
                if e is not None:cam.remove(e)
            cam.find('image/anti_aliasing').text='0'
            if kind=='seg':
                cam.find('image/format').text='RGB_INT8';c.sub(cam,'segmentation_type','semantic')
    ET.indent(tree);tree.write(dest,encoding='utf-8',xml_declaration=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=c.ROOT);p.add_argument('--downloads',type=Path,default=Path('/mnt/c/Users/Esra/Downloads'));p.add_argument('--seconds',type=int,default=150);p.add_argument('--display-rendering',action='store_true');p.add_argument('--seed',type=int,default=20261209);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    token=uuid.uuid4().hex;os.environ['GZ_PARTITION']='vla_complex_'+token;os.environ['IGN_PARTITION']=os.environ['GZ_PARTITION'];out=Path.home()/'rescue_vla_complex_runs'/token;out.mkdir(parents=True);a.downloads.mkdir(parents=True,exist_ok=True)
    source=a.root/SOURCE;rows=[];seen={};report=dict(passed=False,collection_complete=False,action_labels_generated=False,teacher_only=True,virtual_camera=True,independent_world_test=False,partition=os.environ['GZ_PARTITION'],errors=[],planned_groups=3 if a.pilot else 24,completed_groups=0)
    try:
        _,_,_,poses=inspect(source);report['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        for i in ([0,8,16] if a.pilot else range(24)):
            spec=plan(i,poses,a.seed);d=out/spec['id'];d.mkdir();(d/'scene.json').write_text(json.dumps(spec,indent=2));make_world(source,d/'world.sdf',spec);c.VIEWS=spec['views']
            print('COMPLEX_GROUP',i,spec['region'],spec['split'],flush=True)
            result=c.collect(d,d/'world.sdf',a.seconds,a.display_rendering)
            status=json.loads((d/'capture_status.json').read_text())
            if status['decode_errors']:raise RuntimeError('DECODE_ERRORS '+str(status['decode_errors']))
            for view,info in sorted(result.items()):
                folder=d/view;rgb=(folder/'rgb.png').read_bytes();mask=np.array(Image.open(folder/'victim_mask.png'))>0;raw=np.load(folder/'labels_rgb.npy',allow_pickle=False);depth=np.load(folder/'depth_m.npy',allow_pickle=False)
                if not np.array_equal(mask,raw[:,:,2]==10) or mask.sum()!=info['visible_pixels'] or depth.shape!=(240,320) or info['stamp_ns']<=0:raise ValueError('PAIR_INTEGRITY')
                h=hashlib.sha256(np.array(Image.open(folder/'rgb.png')).tobytes()).hexdigest();mh=hashlib.sha256(mask.tobytes()).hexdigest()
                if h in seen:
                    if seen[h]!=mh:raise ValueError('CONFLICTING_DUPLICATE')
                    continue
                seen[h]=mh;ident=spec['id']+'/'+view
                n=info['visible_pixels'];region='none' if n==0 else 'uncertain' if n<20 else info['image_region']
                rows.append(dict(id=ident,split=spec['split'],scene_family=spec['id'],spatial_region=spec['region'],rgb=ident+'/rgb.png',mask=ident+'/victim_mask.png',depth=ident+'/depth_m.npy',rgb_sha256=hashlib.sha256(rgb).hexdigest(),visible_pixels=n,region=region,bbox=info['bbox_xyxy_exclusive'],stamp_ns=info['stamp_ns'],depth_valid_fraction=info['depth_valid_fraction'],victim_depth_valid_pixels=info['victim_depth_valid_pixels'],victim_depth_median_m=info['victim_depth_median_m'],instruction=PROMPT,action_label=None,teacher_only_mask=True,virtual_camera=True))
            report['completed_groups']+=1;(out/'manifest.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
        report['collection_complete']=True
        report['counts']={s:{k:sum(r['split']==s and r['region']==k for r in rows) for k in ('none','left','center','right','uncertain')} for s in ('train','val','test')}
        report['positive_depth_coverage']={s:{'positive':sum(r['split']==s and r['visible_pixels']>=20 for r in rows),'with_valid_mask_depth':sum(r['split']==s and r['visible_pixels']>=20 and r['victim_depth_valid_pixels']>=20 for r in rows)} for s in ('train','val','test')}
        report['passed']=not a.pilot and all(v['none']>0 and sum(v[k] for k in ('left','center','right'))>0 for v in report['counts'].values()) and all(v['with_valid_mask_depth']>0 for v in report['positive_depth_coverage'].values())
    except BaseException as e:report['errors'].append(repr(e));print('COMPLEX_ERROR',repr(e),flush=True)
    finally:
        report['unique_rgb']=len(rows);(out/'manifest.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False));(out/'report.json').write_text(json.dumps(report,indent=2));target=a.downloads/('VLA_ENKAZ_PILOT_KANIT.zip' if a.pilot else 'VLA_ENKAZ_RGBD_KANIT.zip')
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(out))
        print('COMPLEX_DATA_COMPLETE' if report['passed'] else 'COMPLEX_DATA_REVIEW',json.dumps(report),target,flush=True)
    return 0 if report['passed'] or (a.pilot and report['collection_complete']) else 1

if __name__=='__main__':sys.exit(main())
