"""Isolated static camera calibration experiment; no robot, no motor publisher."""
import argparse, copy, hashlib, json, os, signal, subprocess, threading, time, uuid, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image as PIL
from native_decode import decode_image
KINDS={'rgb':'front_camera','depth':'victim_depth_camera','thermal':'thermal_camera'}
# (distance to box center along camera x, lateral y, vertical z)
TARGETS=[(3,0,0),(4,2,.85),(4.5,-2.3,-1),(5,0,1.5),(3.5,1.45,-.8)]

def sub(parent,tag,value=None,**attrs):
 e=ET.SubElement(parent,tag,attrs)
 if value is not None:e.text=str(value)
 return e

def make_world(source,out):
 root=ET.parse(source).getroot(); original=root.find('world'); robot=original.find("model[@name='rescue_ugv']")
 r=ET.Element('sdf',{'version':root.get('version','1.9')});w=sub(r,'world',name='rescue_calibration_only')
 for p in original.findall('plugin'):
  if p.get('filename') in ('gz-sim-sensors-system','gz-sim-physics-system','gz-sim-scene-broadcaster-system'):w.append(copy.deepcopy(p))
 for tag in ('gravity','physics','atmosphere'):
  if original.find(tag) is not None:w.append(copy.deepcopy(original.find(tag)))
 sc=sub(w,'scene');sub(sc,'ambient','0.8 0.8 0.8 1');sub(sc,'background','0.05 0.05 0.05 1');sub(sc,'shadows','false')
 rig=sub(w,'model',name='camera_rig');sub(rig,'static','true');sub(rig,'pose','0 0 2 0 0 0');link=sub(rig,'link',name='chassis')
 hashes={}
 for k,name in KINDS.items():
  s=copy.deepcopy(robot.find(f".//sensor[@name='{name}']")); hashes[k]=hashlib.sha256(ET.tostring(s)).hexdigest();s.find('topic').text='/rescue_calibration/'+k;s.find('update_rate').text='5';link.append(s)
 for i,(x,y,z) in enumerate(TARGETS):
  m=sub(w,'model',name=f'target_{i}');sub(m,'static','true');sub(m,'pose',f'{x+.36} {y} {z+2.12} 0 0 0');l=sub(m,'link',name='link');v=sub(l,'visual',name='red_hot_box');geo=sub(v,'geometry');sub(sub(geo,'box'),'size','0.10 0.40 0.40');mat=sub(v,'material');sub(mat,'ambient','1 0 0 1');sub(mat,'diffuse','1 0 0 1');sub(mat,'emissive','1 0 0 1');p=sub(v,'plugin',filename='gz-sim-thermal-system',name='gz::sim::systems::Thermal');sub(p,'temperature','308.0')
 ET.indent(r);ET.ElementTree(r).write(out,encoding='utf-8',xml_declaration=True);return hashes

def components(mask):
 import cv2
 n,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
 return [(labels==i,centers[i].tolist()) for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>=30]

def compare(rgb,depth,thermal):
 if rgb.shape!=(240,320,3) or depth.shape!=(240,320) or thermal.shape!=(240,320):raise ValueError('unexpected dimensions')
 a=rgb.astype(np.int16);masks={'rgb':(a[:,:,0]>100)&(a[:,:,0]>a[:,:,1]+50)&(a[:,:,0]>a[:,:,2]+50),'depth':np.isfinite(depth)&(depth>.1)&(depth<8),'thermal':thermal>=30000}
 comps={k:components(v) for k,v in masks.items()}; counts={k:len(v) for k,v in comps.items()}; rows=[]; ok=all(n==len(TARGETS) for n in counts.values())
 if ok:
  from itertools import permutations
  ref=comps['rgb'];matches={}
  for k in ('depth','thermal'):
   matches[k]=min(permutations(comps[k]),key=lambda p:sum(np.linalg.norm(np.array(a[1])-b[1]) for a,b in zip(ref,p)))
  for i,(m,c) in enumerate(ref):
   row={'rgb_center_px':c,'rgb_area':int(m.sum())}
   for k in ('depth','thermal'):
    mm,cc=matches[k][i];iou=float((m&mm).sum()/(m|mm).sum());delta=float(np.linalg.norm(np.array(c)-cc));row[k]={'center_px':cc,'center_error_px':delta,'iou':iou};ok=ok and delta<=2 and iou>=.8
   rows.append(row)
 return {'component_counts':counts,'targets':rows,'alignment_screen_pass':bool(ok),'criterion':'5 components per sensor; each center error <= 2 px and IoU >= 0.80; empirical static screen, not calibration approval'},masks

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path.home()/'rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals_lidar1440_45m.sdf');p.add_argument('--display-rendering',action='store_true');a=p.parse_args();token=uuid.uuid4().hex[:10];os.environ['GZ_PARTITION']='rescue_cal_'+token;os.environ['IGN_PARTITION']=os.environ['GZ_PARTITION'];out=Path.home()/'rescue_calibration_runs'/token;out.mkdir(parents=True);report={'status':'NOT_COMPLETED','main_world_modified':False,'motor_commands':0,'training_eligible':False,'depth_alignment_approved':False,'physical_odometry_verified':False,'source':str(a.source),'targets_xyz_camera_relative_m':TARGETS};proc=None;errors=[];callbacks=[];buffers={k:{} for k in KINDS};lock=threading.Lock();captured=[]
 try:
  source_hash=hashlib.sha256(a.source.read_bytes()).hexdigest();report['source_sha256']=source_hash;report['camera_definition_hashes']=make_world(a.source,out/'calibration.sdf');report['source_unchanged']=source_hash==hashlib.sha256(a.source.read_bytes()).hexdigest()
  from gz.transport13 import Node
  from gz.msgs10.image_pb2 import Image
  node=Node()
  def cb(k,m):
   try:
    t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nsec)
    if t<=0:return
    v=decode_image(k,m)
    with lock:
     buffers[k][t]=v
     while len(buffers[k])>20:del buffers[k][min(buffers[k])]
     if all(t in buffers[j] for j in KINDS) and t>=1_000_000_000 and not any(t==s for s,_ in captured) and len(captured)<3:captured.append((t,{j:buffers[j][t] for j in KINDS}))
   except Exception as e:
    with lock:errors.append(repr(e))
  for k in KINDS:
   f=lambda m,k=k:cb(k,m);callbacks.append(f)
   if not node.subscribe(Image,'/rescue_calibration/'+k,f):raise RuntimeError('subscribe '+k)
  args=['gz','sim','-s','-r','-v','3']+([] if a.display_rendering else ['--headless-rendering'])+[str(out/'calibration.sdf')]
  with (out/'gazebo.log').open('w') as log:
   proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   deadline=time.monotonic()+90
   while time.monotonic()<deadline:
    with lock:
     if len(captured)>=3 or errors:break
    if proc.poll() is not None:break
    time.sleep(.1)
  report['frames']=[]
  for i,(t,values) in enumerate(captured):
   d=out/f'frame_{i:02d}';d.mkdir();PIL.fromarray(values['rgb']).save(d/'rgb.png');np.save(d/'depth.npy',values['depth'],allow_pickle=False);np.save(d/'thermal.npy',values['thermal'],allow_pickle=False);r,masks=compare(**values);r['stamp_ns']=t;report['frames'].append(r)
   for k,m in masks.items():PIL.fromarray(m.astype(np.uint8)*255).save(d/(k+'_mask.png'))
   print('CALIBRATION_FRAME',json.dumps(r),flush=True)
  report['status']='STATIC_ALIGNMENT_SCREEN_PASS' if len(captured)==3 and not errors and all(r['alignment_screen_pass'] for r in report['frames']) else 'STATIC_ALIGNMENT_REVIEW'
 except (Exception,KeyboardInterrupt) as e:errors.append(repr(e))
 finally:
  if proc and proc.poll() is None:
   try:os.killpg(proc.pid,signal.SIGTERM);proc.wait(8)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
   except ProcessLookupError:pass
  report['errors']=errors;(out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));dest=Path('/mnt/c/Users/Esra/Downloads')/f'RESCUE_KAMERA_KALIBRASYON_KANIT_{token}.zip'
  with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
   for f in out.rglob('*'):
    if f.is_file():z.write(f,f.relative_to(out))
  print(report['status'],'KANIT:',dest,flush=True)
 return int(report['status']!='STATIC_ALIGNMENT_SCREEN_PASS')
if __name__=='__main__':raise SystemExit(main())
