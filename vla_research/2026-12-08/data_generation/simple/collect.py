"""Isolated static RGB/semantic dataset pilot. No ROS or robot commands."""
import argparse, hashlib, json, math, os, signal, subprocess, sys, threading, time, uuid, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image as PILImage, ImageDraw

ROOT=Path.home()/'rescue_ugv'
SOURCE=Path('sevde_delivery/worlds/rescue_thermal_positive.sdf')
LABEL=10
VIEWS={'center':(0.36,0,0.33,0), 'left':(0.36,0,0.33,-0.40), 'right':(0.36,0,0.33,0.40), 'away':(0.36,0,0.33,math.pi)}

def sub(parent,tag,value=None,**attrs):
    e=ET.SubElement(parent,tag,attrs)
    if value is not None:e.text=str(value)
    return e

def make_world(source, dest, blocked):
    tree=ET.parse(source); w=tree.getroot().find('world')
    if w is None:raise ValueError('WORLD_MISSING')
    w.set('name','vla_training_occluded' if blocked else 'vla_training_clear')
    robot=w.find("model[@name='rescue_ugv']")
    victim=w.find("model[@name='victim_01']")
    if robot is None or victim is None:raise ValueError('SOURCE_MODELS_MISSING')
    cam=robot.find(".//sensor[@name='front_camera']/camera")
    if cam is None:raise ValueError('SOURCE_CAMERA_MISSING')
    hfov=float(cam.findtext('horizontal_fov')); near=float(cam.findtext('clip/near')); far=float(cam.findtext('clip/far'))
    if abs(hfov-1.3962634)>1e-5 or [cam.findtext('image/width'),cam.findtext('image/height')]!=['320','240']:raise ValueError('SOURCE_CAMERA_CHANGED')
    w.remove(robot)
    for p in list(w.findall('plugin')):
        if p.get('filename') not in {'gz-sim-sensors-system','gz-sim-physics-system','gz-sim-scene-broadcaster-system'}:w.remove(p)
    for m in w.findall('model'):
        if m.findtext('static')!='true':raise ValueError('NONSTATIC_MODEL')
        for parent in m.iter():
            for p in list(parent.findall('plugin')):parent.remove(p)
        for u in m.findall('.//mesh/uri'):
            mesh=(source.parent/u.text).resolve()
            if not mesh.is_file():raise FileNotFoundError(f'MESH_MISSING {mesh}')
            u.text=str(mesh)
    if blocked:
        m=sub(w,'model',name='training_occluder'); sub(m,'static','true');sub(m,'pose','1.7 0 0.8 0 0 0')
        l=sub(m,'link',name='wall'); v=sub(l,'visual',name='wall_visual'); g=sub(v,'geometry');sub(sub(g,'box'),'size','0.35 3.5 1.6')
        mat=sub(v,'material');sub(mat,'ambient','0.42 0.42 0.42 1');sub(mat,'diffuse','0.42 0.42 0.42 1')
    for m in w.findall('model'):
        for v in m.findall('.//visual'):
            p=sub(v,'plugin',filename='gz-sim-label-system',name='gz::sim::systems::Label');sub(p,'label',LABEL if m is victim else 2)
    for name,(x,y,z,yaw) in VIEWS.items():
        m=sub(w,'model',name='rig_'+name);sub(m,'static','true');sub(m,'pose',f'{x} {y} {z} 0 0 {yaw}');l=sub(m,'link',name='sensor_link')
        for kind in ('rgb','seg'):
            s=sub(l,'sensor',name=kind,type='camera' if kind=='rgb' else 'segmentation');sub(s,'always_on','true');sub(s,'update_rate','2');sub(s,'topic',f'/{w.get("name")}/{name}/{kind}')
            c=sub(s,'camera');sub(c,'horizontal_fov',hfov);im=sub(c,'image');sub(im,'width',320);sub(im,'height',240)
            if kind=='rgb':sub(im,'format','RGB_INT8');sub(im,'anti_aliasing',0)
            else:sub(c,'segmentation_type','semantic')
            clip=sub(c,'clip');sub(clip,'near',near);sub(clip,'far',far)
    ET.indent(tree);tree.write(dest,encoding='utf-8',xml_declaration=True)
    return w.get('name')

def decode(msg, kind):
    fmt=msg.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[msg.pixel_format_type].name
    if fmt not in ('RGB_INT8','BGR_INT8') or (msg.width,msg.height)!=(320,240):raise ValueError(f'FORMAT {kind} {fmt} {msg.width}x{msg.height}')
    if kind=='seg' and fmt!='RGB_INT8':raise ValueError('UNVERIFIED_SEGMENTATION_CHANNEL_ORDER '+fmt)
    stride=int(msg.step); raw=bytes(msg.data)
    if stride<960 or len(raw)!=240*stride:raise ValueError('STRIDE')
    a=np.frombuffer(raw,np.uint8).reshape(240,stride)[:,:960].reshape(240,320,3).copy()
    if fmt=='BGR_INT8':a=a[:,:,::-1].copy()
    stamp=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nsec)
    return stamp,a,fmt

def annotate(seg):
    labels=seg[:,:,2]; mask=labels==LABEL; yy,xx=np.where(mask); n=int(len(xx))
    if n==0:return {'visible_pixels':0,'visible':False,'bbox_xyxy_exclusive':None,'image_region':'none','labels':np.unique(labels).tolist()},mask
    cx=float(xx.mean()); region='left' if cx<320/3 else 'right' if cx>=640/3 else 'center'
    return {'visible_pixels':n,'visible':True,'bbox_xyxy_exclusive':[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1],'image_region':region,'centroid_xy':[cx,float(yy.mean())],'labels':np.unique(labels).tolist()},mask

def save_pair(out,name,rgb,seg,stamp,formats):
    info,mask=annotate(seg); d=out/name; d.mkdir()
    PILImage.fromarray(rgb).save(d/'rgb.png');np.save(d/'labels_rgb.npy',seg);PILImage.fromarray(mask.astype(np.uint8)*255).save(d/'victim_mask.png')
    overlay=rgb.copy();overlay[mask]=(0.55*rgb[mask]+0.45*np.array([255,0,0])).astype(np.uint8);PILImage.fromarray(overlay).save(d/'overlay.png')
    info.update(stamp_ns=stamp,formats=formats,camera_pose=list(VIEWS[name]),rgb_sha256=hashlib.sha256((d/'rgb.png').read_bytes()).hexdigest(),source='simulation_semantic_teacher',action_label=None,review_required=True)
    (d/'label.json').write_text(json.dumps(info,indent=2));print('SAMPLE',name,json.dumps(info),flush=True);return info

def collect(out, worldfile, seconds, display):
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image
    node=Node(); lock=threading.Lock(); buffers={n:{'rgb':{},'seg':{}} for n in VIEWS}; pairs={}; errors=[]; callbacks=[]
    def recv(msg,n,k):
        try:
            stamp,a,fmt=decode(msg,k)
            if stamp<500_000_000:return
            with lock:
                if n in pairs:return
                b=buffers[n][k];b[stamp]=(a,fmt)
                while len(b)>12:del b[min(b)]
                other=buffers[n]['seg' if k=='rgb' else 'rgb']
                if stamp in other:
                    r=buffers[n]['rgb'][stamp];s=buffers[n]['seg'][stamp];pairs[n]=(r[0],s[0],stamp,[r[1],s[1]])
        except Exception as e:
            with lock:
                if len(errors)<20:errors.append(f'{n}/{k}: {e}')
    for n in VIEWS:
        for k in ('rgb','seg'):
            topic=f'/vla_training_{out.name}/{n}/{k}'+('/labels_map' if k=='seg' else '')
            fn=lambda m,n=n,k=k:recv(m,n,k);callbacks.append(fn)
            if not node.subscribe(Image,topic,fn):raise RuntimeError('SUBSCRIBE_FAILED '+topic)
    args=['gz','sim','-s','-r','-v','3']+([] if display else ['--headless-rendering'])+[str(worldfile)]
    with (out/'gazebo.log').open('w') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            start=time.monotonic()
            while time.monotonic()-start<seconds:
                with lock: done=len(pairs); bad=list(errors)
                if done==len(VIEWS) or proc.poll() is not None:break
                time.sleep(.2)
            with lock: result=dict(pairs); stats={n:{k:list(v) for k,v in b.items()} for n,b in buffers.items()}; bad=list(errors)
        finally:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(8)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait()
    for fn in callbacks:pass
    report={n:save_pair(out,n,*p) for n,p in result.items()}
    (out/'capture_status.json').write_text(json.dumps({'received':list(report),'buffer_stamps':stats,'decode_errors':bad,'server_returncode':proc.returncode},indent=2))
    if len(report)!=len(VIEWS):raise RuntimeError(f'CAPTURE_INCOMPLETE {len(report)}/{len(VIEWS)} {bad}')
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--seconds',type=int,default=120);p.add_argument('--display-rendering',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--downloads',type=Path,default=Path('/mnt/c/Users/Esra/Downloads'));a=p.parse_args()
    # Set before importing any native transport modules, inherited by spawned Gazebo.
    token=uuid.uuid4().hex;os.environ['GZ_PARTITION']='vla_training_'+token;os.environ['IGN_PARTITION']=os.environ['GZ_PARTITION']
    out=Path.home()/'rescue_vla_semantic_runs'/token;out.mkdir(parents=True);a.downloads.mkdir(parents=True,exist_ok=True)
    summary={'partition':os.environ['GZ_PARTITION'],'no_motion_interfaces':True,'teacher_only':True,'action_labels_generated':False,'source':str(a.root/SOURCE),'cases':{},'passed':False}
    try:
        source=a.root/SOURCE;summary['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        for case in ('clear','occluded'):
            d=out/case;d.mkdir();w=d/'world.sdf';make_world(source,w,case=='occluded')
            if a.prepare_only:continue
            print('CAPTURING',case,flush=True);summary['cases'][case]=collect(d,w,a.seconds,a.display_rendering)
        if not a.prepare_only:
            c=summary['cases']['clear'];o=summary['cases']['occluded']
            # Validate actual mask data, not assumed pose labels. Away and occlusion are negative controls.
            checks={'clear_center_visible':c['center']['visible_pixels']>=20,'clear_left_visible':c['left']['visible_pixels']>=20,'clear_right_visible':c['right']['visible_pixels']>=20,'left_right_order':c['left'].get('centroid_xy',[999])[0]<c['right'].get('centroid_xy',[-1])[0], 'away_negative':not c['away']['visible'],'occluded_center_negative':not o['center']['visible'],'background_present':all(2 in r['labels'] for group in (c,o) for r in group.values())}
            summary['checks']=checks;summary['passed']=all(checks.values());print('PILOT_CHECKS',checks,flush=True)
            if not summary['passed']:raise RuntimeError('SEMANTIC_PILOT_VALIDATION_FAILED')
        else:summary['prepare_only']=True
    except BaseException as e:
        summary['error']=repr(e);print('PILOT_ERROR',repr(e),flush=True)
    finally:
        (out/'report.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
        images=list(out.glob('*/*/overlay.png'))
        if images:
            canvas=PILImage.new('RGB',(640,260*((len(images)+1)//2)),(245,245,245));draw=ImageDraw.Draw(canvas)
            for i,img in enumerate(sorted(images)):
                x=(i%2)*320;y=(i//2)*260;canvas.paste(PILImage.open(img),(x,y));draw.text((x+4,y+240),f'{img.parent.parent.name}/{img.parent.name}',fill=(0,0,0))
            canvas.save(out/'contact.png')
        target=a.downloads/'VLA_SEMANTIK_PILOT_KANIT.zip'
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(out))
        print('SEMANTIC_PILOT_PASS' if summary['passed'] else 'SEMANTIC_PILOT_NOT_VERIFIED',target,flush=True)
    return 0 if summary['passed'] or (a.prepare_only and 'error' not in summary) else 1

if __name__=='__main__':sys.exit(main())
