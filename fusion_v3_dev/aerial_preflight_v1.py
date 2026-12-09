#!/usr/bin/env python3
"""Read-only ROS 2 sensor/CameraInfo/TF preflight; no action or motor publishers."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, LaserScan
from tf2_ros import Buffer, TransformListener, TransformException

TOPICS = {'rgb':'/aerial/rgb', 'depth':'/aerial/depth', 'thermal':'/aerial/thermal'}
AERIAL_QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
MAX_SKEW_NS = 20_000_000

def stamp(m):
    return int(m.header.stamp.sec)*10**9 + int(m.header.stamp.nanosec)

class Probe(Node):
    def __init__(self):
        super().__init__('rescue_aerial_preflight')
        self.images = {k:deque(maxlen=80) for k in TOPICS}
        self.info = {k:deque(maxlen=80) for k in TOPICS}
        self.counts = {k:0 for k in TOPICS}
        self.scan = None
        self.buffer = Buffer(cache_time=Duration(seconds=15), node=self)
        self.listener = TransformListener(self.buffer, self)
        for k, topic in TOPICS.items():
            self.create_subscription(Image, topic, lambda m,k=k:self.on_image(k,m), AERIAL_QOS)
            self.create_subscription(CameraInfo, topic+'/camera_info', lambda m,k=k:self.info[k].append(m), AERIAL_QOS)
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
    def on_image(self,k,m):
        self.counts[k]+=1
        # Keep metadata only, not image payloads.
        self.images[k].append({'stamp':stamp(m),'header':m.header,'width':m.width,'height':m.height,'encoding':m.encoding,'received':time.monotonic()})
    def on_scan(self,m):
        self.scan={'samples':len(m.ranges),'range_min_m':float(m.range_min),'range_max_m':float(m.range_max),'frame':m.header.frame_id}
    def inspect(self,last,target):
        now=time.monotonic()
        # Oldest eligible RGB first; retry while CameraInfo and TF catch up.
        reason='WAITING_FOR_RGB'
        for rgb in self.images['rgb']:
            if rgb['stamp']<=last['rgb'] or rgb['stamp']<=0 or now-rgb['received']>3: continue
            group={'rgb':rgb}
            for k in ('depth','thermal'):
                eligible=[m for m in self.images[k] if m['stamp']>last[k] and now-m['received']<=3]
                if not eligible: break
                group[k]=min(eligible,key=lambda m:abs(m['stamp']-rgb['stamp']))
            if len(group)!=3:
                reason='WAITING_FOR_TRIPLET'; continue
            stamps={k:m['stamp'] for k,m in group.items()}
            skew=max(stamps.values())-min(stamps.values())
            if skew>MAX_SKEW_NS:
                reason='SENSOR_SKEW'; continue
            data={}
            for k,m in group.items():
                ci=next((v for v in reversed(self.info[k]) if stamp(v)==m['stamp']),None)
                if ci is None:
                    reason='WAITING_FOR_CAMERA_INFO_'+k; break
                if not (ci.width==m['width']==640 and ci.height==m['height']==640 and ci.header.frame_id and m['header'].frame_id and all(math.isfinite(v) for v in ci.k) and ci.k[0]>0 and ci.k[4]>0):
                    reason='INVALID_CAMERA_INFO_'+k; break
                try:
                    ts=Time.from_msg(m['header'].stamp)
                    tr=self.buffer.lookup_transform(target,ci.header.frame_id,ts)
                    self.buffer.lookup_transform(ci.header.frame_id,m['header'].frame_id,ts)
                except TransformException as e:
                    reason='TF_'+k+': '+str(e); break
                t=tr.transform.translation; q=tr.transform.rotation
                vals=[t.x,t.y,t.z,q.x,q.y,q.z,q.w]
                if not all(math.isfinite(v) for v in vals) or abs(math.sqrt(sum(v*v for v in vals[3:]))-1)>1e-3:
                    reason='INVALID_TF_'+k; break
                data[k]={'stamp_ns':m['stamp'],'image_frame':m['header'].frame_id,'optical_frame':ci.header.frame_id,'encoding':m['encoding'],'intrinsics':[ci.k[0],ci.k[4],ci.k[2],ci.k[5]],'target_from_optical_translation_m':vals[:3],'target_from_optical_quaternion_xyzw':vals[3:]}
            if len(data)==3:
                try:
                    self.buffer.lookup_transform('map','world',Time.from_msg(rgb['header'].stamp))
                    connection={'available':True,'accuracy_validated':False}
                except TransformException as e:
                    connection={'available':False,'reason':str(e),'accuracy_validated':False}
                return {'stamps_ns':stamps,'skew_ms':skew/1e6,'target_frame':target,'cameras':data,'map_from_world':connection},'OK'
        return None,reason

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--frames',type=int,default=10); ap.add_argument('--timeout',type=float,default=75); ap.add_argument('--target',default='world'); ap.add_argument('--out',type=Path,default=Path('AERIAL_PREFLIGHT.json')); args,ros_args=ap.parse_known_args()
    if not 1<=args.frames<=100 or args.timeout<=0: ap.error('invalid limits')
    rclpy.init(args=ros_args); node=Probe(); last={k:0 for k in TOPICS}; rows=[]; reason='NOT_STARTED'; error=None
    try:
        end=time.monotonic()+args.timeout
        while rclpy.ok() and time.monotonic()<end and len(rows)<args.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            row,reason=node.inspect(last,args.target)
            if row:
                rows.append(row); last=row['stamps_ns']; print('AERIAL_SAMPLE',len(rows), 'SKEW_MS',row['skew_ms'],flush=True)
    except (KeyboardInterrupt,Exception) as e:
        error=repr(e)
    finally:
        passed=len(rows)==args.frames and error is None
        report={'status':'AERIAL_PREFLIGHT_PASS' if passed else 'AERIAL_PREFLIGHT_INCOMPLETE','requested':args.frames,'completed':len(rows),'target_frame':args.target,'sensor_counts':node.counts,'map_world_tf_available_samples':sum(r['map_from_world']['available'] for r in rows),'lidar':node.scan,'last_reason':reason,'error':error,'samples':rows,'motion_authorized':False,'registration_validated':False,'localization_validated':False,'limitations':['TF availability at image timestamps, not TF accuracy','no YOLO inference, no depth geometry validation, no motion','map frame is not assumed equal to Gazebo world','scan metadata only, not obstacle safety validation']}
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False)); print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
        node.destroy_node(); rclpy.try_shutdown()
    return 0 if passed else 1

if __name__=='__main__': raise SystemExit(main())
