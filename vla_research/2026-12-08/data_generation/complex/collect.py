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

def decode(msg, kind):
    fmt=msg.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_number[msg.pixel_format_type].name
    if kind=='depth':
        if fmt!='R_FLOAT32' or (msg.width,msg.height)!=(320,240):raise ValueError('DEPTH_FORMAT '+fmt)
        stride=int(msg.step); raw=bytes(msg.data)
        if stride<1280 or len(raw)!=240*stride:raise ValueError('DEPTH_STRIDE')
        a=np.frombuffer(raw,np.uint8).reshape(240,stride)[:,:1280].copy().view('<f4').reshape(240,320)
        stamp=int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nsec)
        return stamp,a,fmt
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

def save_pair(out,name,rgb,seg,depth,stamp,formats):
    info,mask=annotate(seg); d=out/name; d.mkdir()
    PILImage.fromarray(rgb).save(d/'rgb.png');np.save(d/'labels_rgb.npy',seg);PILImage.fromarray(mask.astype(np.uint8)*255).save(d/'victim_mask.png')
    overlay=rgb.copy();overlay[mask]=(0.55*rgb[mask]+0.45*np.array([255,0,0])).astype(np.uint8);PILImage.fromarray(overlay).save(d/'overlay.png')
    np.save(d/'depth_m.npy',depth,allow_pickle=False)
    valid=np.isfinite(depth)&(depth>=.1)&(depth<=30)
    dv=depth[valid&mask]
    info.update(depth_valid_fraction=float(valid.mean()),victim_depth_valid_pixels=int(dv.size),victim_depth_median_m=float(np.median(dv)) if dv.size else None)
    info.update(stamp_ns=stamp,formats=formats,camera_pose=list(VIEWS[name]),rgb_sha256=hashlib.sha256((d/'rgb.png').read_bytes()).hexdigest(),source='simulation_semantic_teacher',action_label=None,review_required=True)
    (d/'label.json').write_text(json.dumps(info,indent=2));print('SAMPLE',name,json.dumps(info),flush=True);return info

def collect(out, worldfile, seconds, display):
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image
    node=Node(); lock=threading.Lock(); buffers={n:{'rgb':{},'seg':{},'depth':{}} for n in VIEWS}; pairs={}; errors=[]; callbacks=[]
    def recv(msg,n,k):
        try:
            stamp,a,fmt=decode(msg,k)
            if stamp<500_000_000:return
            with lock:
                if n in pairs:return
                b=buffers[n][k];b[stamp]=(a,fmt)
                while len(b)>12:del b[min(b)]
                if all(stamp in buffers[n][key] for key in ('rgb','seg','depth')):
                    r,s,d=(buffers[n][key][stamp] for key in ('rgb','seg','depth'));pairs[n]=(r[0],s[0],d[0],stamp,[r[1],s[1],d[1]])
        except Exception as e:
            with lock:
                if len(errors)<20:errors.append(f'{n}/{k}: {e}')
    for n in VIEWS:
        for k in ('rgb','seg','depth'):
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
