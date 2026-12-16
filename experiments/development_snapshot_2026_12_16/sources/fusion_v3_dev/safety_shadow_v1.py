#!/usr/bin/env python3
"""Read-only safety shadow. Independent of RGB/thermal/YOLO. Never authorizes motion."""
import argparse, json, math, time
from collections import deque, Counter
from pathlib import Path

MAX_SKEW=100_000_000
MAX_SIM_AGE=500_000_000
MAX_WALL_AGE=1.5
BASE='rescue_ugv/chassis'

def decide(depth=None, scan=None, *, skew_ms=None, age_s=None, wall_age_s=None):
    out={'motion_authorized':False,'clearance_validated':False,'proposed_action':'STOP'}
    if depth is None or scan is None:
        return dict(out, status='HOLD_MISSING_SENSOR')
    if any(not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 for v in (skew_ms,age_s,wall_age_s)):
        return dict(out,status='HOLD_INVALID_TIME')
    if skew_ms>MAX_SKEW/1e6 or age_s>MAX_SIM_AGE/1e9 or wall_age_s>MAX_WALL_AGE:
        return dict(out,status='HOLD_STALE_OR_SKEW')
    try:
        n=depth['valid_pixels']; rays=scan['valid_returns']; total=scan['rays']; low=depth['low']['pixels']; high=depth['higher']['pixels']; hits=scan['corridor_returns']
        if any(type(v) is not int or v<0 for v in (n,rays,total,low,high,hits)) or not 0<=low+high<=n<=76800 or not 0<=hits<=rays<=total or total!=1440:
            raise ValueError('counts')
    except (KeyError,TypeError,ValueError):
        return dict(out,status='HOLD_INVALID_SENSOR')
    sources=[k for k,v in [('DEPTH_LOW',low),('DEPTH_HIGH',high),('LIDAR',hits)] if v>0]
    if sources: return dict(out,status='VETO_OBSTACLE_EVIDENCE',sources=sources)
    if n==0 or rays==0: return dict(out,status='HOLD_INVALID_SENSOR')
    return dict(out,status='HOLD_CLEARANCE_UNVALIDATED',sources=[])

def selftest():
    d={'valid_pixels':66421,'low':{'pixels':2693},'higher':{'pixels':301}}; s={'rays':1440,'valid_returns':1440,'corridor_returns':70}
    clear_d={**d,'low':{'pixels':0},'higher':{'pixels':0}}; clear_s={**s,'corridor_returns':0}
    cases=[('both',d,s,0,.1,.1,'VETO_OBSTACLE_EVIDENCE'),('depth_only',d,clear_s,0,.1,.1,'VETO_OBSTACLE_EVIDENCE'),('lidar_only',clear_d,s,0,.1,.1,'VETO_OBSTACLE_EVIDENCE'),('no_evidence',clear_d,clear_s,0,.1,.1,'HOLD_CLEARANCE_UNVALIDATED'),('missing_depth',None,s,0,.1,.1,'HOLD_MISSING_SENSOR'),('missing_scan',d,None,0,.1,.1,'HOLD_MISSING_SENSOR'),('stale_sim',d,s,0,.6,.1,'HOLD_STALE_OR_SKEW'),('stale_wall',d,s,0,.1,2,'HOLD_STALE_OR_SKEW'),('skew',d,s,101,.1,.1,'HOLD_STALE_OR_SKEW'),('future',d,s,0,-.1,.1,'HOLD_INVALID_TIME'),('bad_scan',clear_d,{**clear_s,'valid_returns':0},0,.1,.1,'HOLD_INVALID_SENSOR'),('bad_depth',{**clear_d,'valid_pixels':0},clear_s,0,.1,.1,'HOLD_INVALID_SENSOR')]
    for name,dep,sca,sk,age,wall,expected in cases:
        result=decide(dep,sca,skew_ms=sk,age_s=age,wall_age_s=wall)
        assert result['status']==expected and not result['motion_authorized'], (name,result)
        print('SHADOW_SELFTEST',name,result['status'])
    print('SHADOW_SELFTEST_PASS',len(cases))

def live(a, rosargs):
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from rclpy.duration import Duration
    from tf2_ros import Buffer, TransformListener
    from sensor_msgs.msg import Image, CameraInfo, LaserScan
    from depth_guard_probe_v1 import assess
    from depth_guard_overlap_v2 import scan_evidence
    def stamp(m): return int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
    def tfvals(tr):
        p=tr.transform.translation;q=tr.transform.rotation
        return [p.x,p.y,p.z],[q.x,q.y,q.z,q.w]
    class Shadow(Node):
        def __init__(self):
            super().__init__('rescue_safety_shadow_v1')
            self.depth=deque(maxlen=50);self.info=deque(maxlen=50);self.scan=deque(maxlen=100)
            self.counts=Counter();self.buffer=Buffer(cache_time=Duration(seconds=10),node=self);self.listener=TransformListener(self.buffer,self)
            for cls,topic,key,queue in [(Image,'/rescue_ugv/depth','depth',self.depth),(CameraInfo,'/rescue_ugv/depth/camera_info','info',self.info),(LaserScan,'/rescue_ugv/scan','scan',self.scan)]:
                self.create_subscription(cls,topic,lambda m,k=key,q=queue:self.receive(k,q,m),qos_profile_sensor_data)
        def receive(self,k,q,m): self.counts[k]+=1;q.append((m,time.monotonic()))
        def sample(self,last):
            now=self.get_clock().now().nanoseconds; wall=time.monotonic()
            if now<=0: return None,'WAIT_CLOCK'
            for d,dr in reversed(self.depth):
                st=stamp(d)
                if st<=last or not 0<=now-st<=MAX_SIM_AGE or wall-dr>MAX_WALL_AGE: continue
                ci=next(((m,r) for m,r in reversed(self.info) if stamp(m)==st and wall-r<=MAX_WALL_AGE),None)
                if ci is None: continue
                ci,cr=ci
                choices=[(m,r) for m,r in self.scan if abs(stamp(m)-st)<=MAX_SKEW and 0<=now-stamp(m)<=MAX_SIM_AGE and wall-r<=MAX_WALL_AGE]
                if not choices: continue
                s,sr=min(choices,key=lambda x:abs(stamp(x[0])-st))
                if (d.width,d.height,ci.width,ci.height)!=(320,240,320,240) or d.encoding!='32FC1' or d.step<1280 or len(d.data)!=d.step*d.height or not ci.header.frame_id or not d.header.frame_id or not s.header.frame_id: return None,'INVALID_METADATA'
                try:
                    dt=self.buffer.lookup_transform(BASE,ci.header.frame_id,Time.from_msg(d.header.stamp));self.buffer.lookup_transform(ci.header.frame_id,d.header.frame_id,Time.from_msg(d.header.stamp));lt=self.buffer.lookup_transform(BASE,s.header.frame_id,Time.from_msg(s.header.stamp))
                except Exception: continue
                t,q=tfvals(dt);lt,lq=tfvals(lt)
                cam={'intrinsics':[ci.k[0],ci.k[4],ci.k[2],ci.k[5]],'target_from_optical_translation_m':t,'target_from_optical_quaternion_xyzw':q}
                arr=np.ndarray((240,320),dtype='>f4' if d.is_bigendian else '<f4',buffer=bytes(d.data),strides=(d.step,4))
                dep=assess(arr,cam,a.ground_z);sca=scan_evidence(s,lt,lq)
                now=self.get_clock().now().nanoseconds;wall=time.monotonic();sk=abs(st-stamp(s))/1e6;age=max(now-st,now-stamp(s))/1e9;wa=max(wall-dr,wall-cr,wall-sr)
                result=decide(dep,sca,skew_ms=sk,age_s=age,wall_age_s=wa)
                return {'stamp_ns':st,'scan_stamp_ns':stamp(s),'skew_ms':sk,'age_s':age,'wall_age_s':wa,'depth':dep,'scan':sca,**result},'OK'
            return None,'WAIT_FRESH_DEPTH_INFO_SCAN_TF'
    rclpy.init(args=rosargs);node=Shadow();rows=[];last=0;reason='NOT_STARTED';error=None;holds=0;last_log=0.0
    try:
        end=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<end and len(rows)<a.frames:
            rclpy.spin_once(node,timeout_sec=.05);row,reason=node.sample(last)
            if row is None:
                if time.monotonic()-last_log>=1:
                    holds+=1;last_log=time.monotonic();print('SHADOW_HOLD',reason,'STOP',flush=True)
                continue
            last=row['stamp_ns'];rows.append(row);print('SHADOW_FRAME',len(rows),json.dumps({k:row[k] for k in ('status','skew_ms','age_s','wall_age_s','proposed_action','motion_authorized')},allow_nan=False),flush=True)
    except (Exception,KeyboardInterrupt) as e: error=repr(e)
    finally:
        passed=len(rows)==a.frames and error is None
        report={'status':'SHADOW_COMPLETE' if passed else 'SHADOW_INCOMPLETE','requested':a.frames,'completed':len(rows),'decisions':dict(Counter(r['status'] for r in rows)),'wait_hold_logs':holds,'sensor_counts':dict(node.counts),'last_reason':reason,'error':error,'motion_authorized':False,'clearance_validated':False,'samples':rows,'limitations':['read-only shadow, no motor or navigation command publisher','fixed level ground and front corridor only; no clearance proof','age limits experimental; no braking or full footprint validation','STOP is a proposed decision, not an executed stop']}
        a.out.write_text(json.dumps(report,indent=2,allow_nan=False));print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True);node.destroy_node();rclpy.try_shutdown()
    return 0 if passed else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--frames',type=int,default=20);p.add_argument('--timeout',type=float,default=90);p.add_argument('--ground-z',type=float,default=-.24);p.add_argument('--out',type=Path,default=Path('SAFETY_SHADOW_V1.json'));a,rosargs=p.parse_known_args()
    if not 1<=a.frames<=120 or not math.isfinite(a.timeout) or a.timeout<=0 or not math.isfinite(a.ground_z):p.error('invalid limits')
    if a.self_test:selftest();return 0
    return live(a,rosargs)
if __name__=='__main__':raise SystemExit(main())
