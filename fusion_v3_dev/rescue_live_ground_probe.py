#!/usr/bin/env python3
"""Read-only ROS 2 ground perception probe. No publishers, actions, or motor commands."""
import hashlib
import json
import sys
import time
from pathlib import Path
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageDraw
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage

ROOT = Path.home() / 'fusion_v3_dev'
DELIVERY = ROOT / 'arzu_v3_delivery/Arzu_V3_Hava_Teslim'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DELIVERY / 'tools'))
from edge_pipeline import OnnxVictimModel
from fusion_v3 import evidence_v3

MODEL = DELIVERY / 'models/v3_kara_320.onnx'
EXPECTED = '300f8e113818d4d0ce5b4941460fa5461ea735193494c30f2dbba8035fbbe4cb'
TOPICS = {'rgb':'/rescue_ugv/camera', 'thermal':'/rescue_ugv/thermal', 'depth':'/rescue_ugv/depth'}

def decode(msg, kind):
    enc = msg.encoding.lower()
    if kind == 'rgb':
        bands = {'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4}.get(enc)
        if bands is None:
            raise ValueError('Unsupported RGB encoding: '+enc)
        dtype = np.dtype('u1')
    else:
        expected = ('16uc1','mono16') if kind == 'thermal' else ('32fc1',)
        if enc not in expected:
            raise ValueError('Unsupported '+kind+' encoding: '+enc)
        bands = 1
        dtype = np.dtype(('>' if msg.is_bigendian else '<') + ('u2' if kind=='thermal' else 'f4'))
    width, height = int(msg.width), int(msg.height)
    rowbytes = width * bands * dtype.itemsize
    if (height,width)!=(240,320) or msg.step < rowbytes or len(msg.data)<msg.step*height:
        raise ValueError(f'Invalid {kind} layout {width}x{height}, step={msg.step}')
    raw = np.frombuffer(msg.data, dtype=np.uint8, count=msg.step*height).reshape(height,msg.step)
    arr = np.ascontiguousarray(raw[:,:rowbytes]).view(dtype)
    if kind=='rgb':
        arr=arr.reshape(height,width,bands)[:,:,:3]
        if enc.startswith('bg'): arr=arr[:,:,::-1]
        return np.ascontiguousarray(arr)
    return arr.reshape(height,width).astype(np.uint16 if kind=='thermal' else np.float32,copy=True)

class Probe(Node):
    def __init__(self):
        super().__init__('rescue_readonly_ground_probe')
        self.buffers={k:OrderedDict() for k in TOPICS}
        self.counts={k:0 for k in TOPICS}
        self.encodings={}
        self.subs=[self.create_subscription(RosImage,t,lambda m,k=k:self.receive(k,m),qos_profile_sensor_data) for k,t in TOPICS.items()]
    def receive(self,k,m):
        self.counts[k]+=1
        self.encodings[k]=m.encoding
        ns=m.header.stamp.sec*10**9+m.header.stamp.nanosec
        if ns<=0: return
        self.buffers[k][ns]=(time.monotonic(),m)
        while len(self.buffers[k])>12: self.buffers[k].popitem(last=False)

def main():
    sha=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha!=EXPECTED: raise RuntimeError('MODEL_HASH_MISMATCH '+sha)
    model=OnnxVictimModel(MODEL,imgsz=320,threads=4)
    out=ROOT/'live_ground_probes'/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    records=[]; errors=[]; seen=set(); last_ns=-1
    rclpy.init(); node=Probe(); deadline=time.monotonic()+30
    try:
        while rclpy.ok() and time.monotonic()<deadline and len(records)<5:
            rclpy.spin_once(node,timeout_sec=.15)
            common=set.intersection(*(set(b) for b in node.buffers.values()))-seen
            for ns in sorted(common,reverse=True):
                seen.add(ns)
                if last_ns>=0 and ns-last_ns<500_000_000: continue
                group=[node.buffers[k][ns] for k in TOPICS]
                if time.monotonic()-min(t for t,m in group)>2.0: continue
                try:
                    rgb,thermal,depth=[decode(m,k) for k,(t,m) in zip(TOPICS,group)]
                    im=Image.fromarray(rgb)
                    t0=time.perf_counter(); boxes=model(im,.65,.45); t1=time.perf_counter()
                    ev=evidence_v3(depth,thermal,boxes); t2=time.perf_counter()
                    ix=len(records)+1
                    im.save(out/f'rgb_{ix:02d}.png')
                    draw=ImageDraw.Draw(im)
                    for b in boxes:
                        draw.rectangle(tuple(b['xyxy']),outline='red',width=2)
                        draw.text(tuple(b['xyxy'][:2]),f"{b['confidence']:.2f}",fill='yellow')
                    im.save(out/f'overlay_{ix:02d}.png')
                    np.savez_compressed(out/f'sensors_{ix:02d}.npz',rgb=rgb,termal=thermal,derinlik=depth)
                    row={'stamp_ns':ns,'rgb_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'boxes':boxes,'fusion':ev,'vision_ms':(t1-t0)*1000,'fusion_ms':(t2-t1)*1000,'motion_authorized':False}
                    records.append(row); last_ns=ns
                    print('LIVE_GROUND',json.dumps(row,allow_nan=False),flush=True)
                    break
                except (ValueError,RuntimeError) as e:
                    errors.append(str(e)); print('SAMPLE_REJECTED',str(e),flush=True)
    finally:
        report={'model_sha256':sha,'confidence':.65,'nms_iou':.45,'exact_stamp_required':True,'received':node.counts,'encodings':node.encodings,'rows':len(records),'unique_rgb':len({r['rgb_sha256'] for r in records}),'rgb_positive':sum(bool(r['boxes']) for r in records),'fusion_positive':sum(r['fusion']['status']=='RGB_THERMAL_DEPTH_CANDIDATE' for r in records),'errors':errors,'motion_authorized':False,'ground_truth_available':False,'registration_validated':False,'samples':records}
        (out/'LIVE_GROUND_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        node.destroy_node(); rclpy.shutdown()
        print('LIVE_GROUND_SUMMARY',json.dumps({k:v for k,v in report.items() if k!='samples'},allow_nan=False),flush=True)
        print('REPORT_DIR',out,flush=True)
    return 0 if records else 2

if __name__=='__main__': raise SystemExit(main())
