"""Generate varied static RGB/semantic scenes; teacher labels only, no motion."""
import argparse, hashlib, json, math, os, random, sys, uuid, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
import collect as c

PROMPT='Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.'
MODES=('clear','partial','occluded','absent')

def plan(i,seed):
    rng=random.Random(seed+10007*i)
    mode=MODES[i%4]
    # Scene groups are separated before collection; each block of four contains all modes.
    split=('train','train','train','train','val','test')[(i//4)%6]
    x=rng.uniform(3.0,5.0); y=rng.uniform(-.8,.8); yaw=rng.uniform(-math.pi,math.pi)
    views={}
    offsets=[-.47,0,.47,math.pi] if i%2==0 else [-.58,-.20,.27,.58]
    for j,off in enumerate(offsets):
        cx=rng.uniform(.15,.8);cy=rng.uniform(-.45,.45)
        angle=math.atan2(y-cy,x-cx)+off
        views[f'view{j}']=(cx,cy,.33,angle)
    boxes=[]
    # Side debris: geometry and colour vary independently of victim direction.
    for j in range(6):
        side=(-1)**j; bx=rng.uniform(.8,6.0); by=side*rng.uniform(1.5,3.9)
        size=(rng.uniform(.3,1.2),rng.uniform(.3,1.0),rng.uniform(.2,1.25))
        boxes.append((bx,by,size[2]/2,rng.uniform(-.8,.8),size,rng.uniform(.28,.68)))
    if mode in ('partial','occluded'):
        width=.65 if mode=='partial' else 4.5
        height=.55 if mode=='partial' else 1.7
        boxes.append((x*.55,y*.55+(rng.choice([-.35,.35]) if mode=='partial' else 0),height/2,0,(.25,width,height),rng.uniform(.32,.62)))
    return dict(id=f'scene_{i:03d}',split=split,mode=mode,victim_pose=[x,y,.09995703399181366,1.570800035717629,0,yaw],views=views,boxes=boxes,ground=rng.uniform(.38,.65),light=rng.uniform(.7,1.3))

def make_scene(source,dest,spec):
    c.VIEWS=spec['views'];c.make_world(source,dest,False)
    tree=ET.parse(dest);w=tree.getroot().find('world');w.set('name','vla_training_'+spec['id'])
    victim=w.find("model[@name='victim_01']")
    if spec['mode']=='absent':w.remove(victim)
    else:victim.find('pose').text=' '.join(map(str,spec['victim_pose']))
    ground=w.find("model[@name='positive_test_ground']//material")
    if ground is not None:
        col=' '.join([str(spec['ground'])]*3+['1'])
        for key in ('ambient','diffuse'):ground.find(key).text=col
    sun=w.find("light[@name='sun']/intensity")
    if sun is not None:sun.text=str(spec['light'])
    for j,(x,y,z,yaw,size,gray) in enumerate(spec['boxes']):
        m=c.sub(w,'model',name=f'debris_{j}');c.sub(m,'static','true');c.sub(m,'pose',f'{x} {y} {z} 0 0 {yaw}');l=c.sub(m,'link',name='body');v=c.sub(l,'visual',name='rubble');c.sub(c.sub(c.sub(v,'geometry'),'box'),'size',' '.join(map(str,size)));mat=c.sub(v,'material');color=' '.join([str(gray)]*3+['1']);c.sub(mat,'ambient',color);c.sub(mat,'diffuse',color);c.sub(c.sub(v,'plugin',filename='gz-sim-label-system',name='gz::sim::systems::Label'),'label',2)
    for name in spec['views']:
        for sensor in w.findall(f"model[@name='rig_{name}']//sensor"):
            sensor.find('topic').text=f'/{w.get("name")}/{name}/{sensor.get("name")}'
    ET.indent(tree);tree.write(dest,encoding='utf-8',xml_declaration=True)

def label(info):
    n=info['visible_pixels']
    if n==0:return 'none',None
    if n<20:return 'uncertain',None
    # Image region is an auxiliary target, not a clearance or action label.
    return info['image_region'],None

def validate_pair(d,info):
    rgb=d/'rgb.png';mask=np.asarray(Image.open(d/'victim_mask.png'));seg=np.load(d/'labels_rgb.npy',allow_pickle=False)
    if seg.shape!=(240,320,3) or mask.shape!=(240,320) or not np.array_equal(mask>0,seg[:,:,2]==c.LABEL):raise ValueError('MASK_INTEGRITY')
    if int((mask>0).sum())!=info['visible_pixels'] or hashlib.sha256(rgb.read_bytes()).hexdigest()!=info['rgb_sha256']:raise ValueError('PAIR_INTEGRITY')
    if Image.open(rgb).size!=(320,240) or info['stamp_ns']<=0:raise ValueError('PAIR_SCHEMA')
    return hashlib.sha256(mask.tobytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=c.ROOT);p.add_argument('--scenes',type=int,default=24);p.add_argument('--seed',type=int,default=20261208);p.add_argument('--seconds',type=int,default=120);p.add_argument('--downloads',type=Path,default=Path('/mnt/c/Users/Esra/Downloads'));p.add_argument('--display-rendering',action='store_true');a=p.parse_args()
    if a.scenes<24 or a.scenes%24: p.error('--scenes must be a positive multiple of 24 for balanced splits')
    token=uuid.uuid4().hex;os.environ['GZ_PARTITION']='vla_training_'+token;os.environ['IGN_PARTITION']=os.environ['GZ_PARTITION']
    out=Path.home()/'rescue_vla_dataset_runs'/token;out.mkdir(parents=True);a.downloads.mkdir(parents=True,exist_ok=True)
    source=a.root/c.SOURCE;rows=[];seen={};duplicates=0;report={'passed':False,'planned_scenes':a.scenes,'completed_scenes':0,'seed':a.seed,'partition':os.environ['GZ_PARTITION'],'teacher_only':True,'action_labels_generated':False,'no_motion_interfaces':True,'errors':[]}
    try:
        report['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        if report['source_sha256']!='e4894efe5645a495166cbc6bbefbf2402bc579acaf12e7a275b3a099dd946806':raise ValueError('SOURCE_CHANGED_FROM_VALIDATED_PILOT')
        for i in range(a.scenes):
            spec=plan(i,a.seed);d=out/spec['id'];d.mkdir();(d/'scene.json').write_text(json.dumps(spec,indent=2));make_scene(source,d/'world.sdf',spec)
            print('SCENE',i+1,'/',a.scenes,spec['mode'],spec['split'],flush=True)
            result=c.collect(d,d/'world.sdf',a.seconds,a.display_rendering)
            status=json.loads((d/'capture_status.json').read_text())
            if status['decode_errors']:raise RuntimeError('DECODE_ERRORS '+str(status['decode_errors']))
            for name,info in sorted(result.items()):
                maskhash=validate_pair(d/name,info);sha=info['rgb_sha256'];region,action=label(info)
                if spec['mode']=='absent' and region!='none':raise ValueError('ABSENT_CONTROL_FALSE_POSITIVE')
                if sha in seen:
                    if seen[sha]!=maskhash:raise ValueError('DUPLICATE_RGB_CONFLICTING_MASK')
                    duplicates+=1;continue
                seen[sha]=maskhash
                rows.append(dict(id=spec['id']+'/'+name,split=spec['split'],scene_family=spec['id'],mode=spec['mode'],rgb=f'{spec["id"]}/{name}/rgb.png',mask=f'{spec["id"]}/{name}/victim_mask.png',rgb_sha256=sha,visible_pixels=info['visible_pixels'],region=region,bbox=info['bbox_xyxy_exclusive'],instruction=PROMPT,action_label=action,teacher_only_mask=True,review_required=True))
            report['completed_scenes']+=1
            (out/'manifest.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
        counts={s:{r:sum(x['split']==s and x['region']==r for x in rows) for r in ('none','left','center','right','uncertain')} for s in ('train','val','test')}
        report['counts']=counts;report['passed']=all(all(v[k]>0 for k in ('none','left','center','right')) for v in counts.values())
        if not report['passed']:raise RuntimeError('REGION_COVERAGE_INCOMPLETE')
    except BaseException as e:report['errors'].append(repr(e));print('DATASET_ERROR',repr(e),flush=True)
    finally:
        report['unique_rgb']=len(rows);report['duplicates_skipped']=duplicates;(out/'manifest.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False));(out/'report.json').write_text(json.dumps(report,indent=2))
        # Contact sheets are review-only; raw RGB inputs are kept separately.
        for s in ('train','val','test'):
            subset=[r for r in rows if r['split']==s][:24]
            if not subset:continue
            canvas=Image.new('RGB',(960,200*((len(subset)+3)//4)),(245,245,245));draw=ImageDraw.Draw(canvas)
            for j,r in enumerate(subset):
                img=Image.open(out/Path(r['rgb']).parent/'overlay.png').resize((240,180));x=j%4*240;y=j//4*200;canvas.paste(img,(x,y));draw.text((x+3,y+181),f'{r["id"]} {r["region"]}',fill=(0,0,0))
            canvas.save(out/f'contact_{s}.png')
        target=a.downloads/'VLA_SEMANTIK_VERI_KANIT.zip'
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(out))
        print('SEMANTIC_DATASET_PASS' if report['passed'] else 'SEMANTIC_DATASET_REVIEW_REQUIRED',json.dumps(report),target,flush=True)
    return 0 if report['passed'] else 1

if __name__=='__main__':sys.exit(main())
