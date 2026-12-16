#!/usr/bin/env python3
"""Read-only paired RGB/depth/thermal acquisition. No motor/action/TF publishers."""
import argparse, hashlib, json, math, time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
import numpy as np

SOURCES = {'ground': {'rgb':'/rescue_ugv/camera','depth':'/rescue_ugv/depth','thermal':'/rescue_ugv/thermal'},
           'air': {'rgb':'/aerial/rgb','depth':'/aerial/depth','thermal':'/aerial/thermal'}}
SHAPES = {'ground':(240,320), 'air':(640,640)}
MAX_CROSS_NS = 100_000_000

def stamp(m): return int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
def decode(m,k,shape):
    enc=m.encoding.lower(); h,w=shape
    if k=='rgb':
        ch={'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4}.get(enc)
        if ch is None: raise ValueError('RGB_ENCODING '+enc)
        dt=np.dtype('u1')
    else:
        if enc not in (('mono16','16uc1') if k=='thermal' else ('32fc1',)): raise ValueError('ENCODING '+enc)
        ch=1;dt=np.dtype(('>' if m.is_bigendian else '<')+('u2' if k=='thermal' else 'f4'))
    rb=w*ch*dt.itemsize
    if (m.height,m.width)!=(h,w) or m.step<rb or len(m.data)!=h*m.step: raise ValueError('IMAGE_LAYOUT '+k)
    a=np.frombuffer(bytes(m.data),np.uint8).reshape(h,m.step)[:,:rb].copy().view(dt)
    if k=='rgb':
        a=a.reshape(h,w,ch)[:,:,:3]
        return np.ascontiguousarray(a[:,:,::-1] if enc.startswith('bg') else a)
    return a.reshape(h,w).astype(np.uint16 if k=='thermal' else np.float32,copy=True)

def pairs(g,a,last,limit=MAX_CROSS_NS):
    return sorted(((x,y) for x in g for y in a if x>last[0] and y>last[1] and abs(x-y)<=limit),key=lambda p:(-min(p),abs(p[0]-p[1])))

def transform(tr):
    t=tr.transform.translation;q=tr.transform.rotation
    xyz=[float(t.x),float(t.y),float(t.z)]; xyzw=[float(q.x),float(q.y),float(q.z),float(q.w)]
    if not np.isfinite(xyz+xyzw).all() or abs(np.linalg.norm(xyzw)-1)>1e-3: raise ValueError('TF_INVALID')
    return {'translation_m':xyz,'quaternion_xyzw':xyzw}

def aligned(cams):
    base=cams['depth']
    for c in cams.values():
        if not np.allclose(c['intrinsics'],base['intrinsics'],atol=1e-5,rtol=0): return False
        if np.linalg.norm(np.array(c['translation_m'])-base['translation_m'])>.001: return False
        q=np.array(c['quaternion_xyzw']); b=np.array(base['quaternion_xyzw'])
        if min(np.linalg.norm(q-b),np.linalg.norm(q+b))>.001: return False
    return True

def ram_mib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'): return int(line.split()[1])/1024
    return 0

def selftest():
    assert pairs([100_000_000],[200_000_000],(0,0))==[(100_000_000,200_000_000)]
    assert not pairs([100_000_000],[200_000_001],(0,0))
    assert not pairs([100_000_000],[100_000_000],(100_000_000,0))
    m=SimpleNamespace(encoding='bgr8',width=2,height=1,step=7,is_bigendian=False,data=bytes([3,2,1,6,5,4,0]))
    assert decode(m,'rgb',(1,2)).tolist()==[[[1,2,3],[4,5,6]]]
    m=SimpleNamespace(encoding='mono16',width=2,height=1,step=4,is_bigendian=True,data=np.array([30000,30840],dtype='>u2').tobytes())
    assert decode(m,'thermal',(1,2)).tolist()==[[30000,30840]]
    m=SimpleNamespace(encoding='32FC1',width=2,height=1,step=8,is_bigendian=False,data=np.array([3.,np.nan],dtype='<f4').tobytes())
    v=decode(m,'depth',(1,2)); assert v[0,0]==3 and np.isnan(v[0,1])
    c={'intrinsics':[10,10,1,1],'translation_m':[0,0,0],'quaternion_xyzw':[0,0,0,1]}
    assert aligned({'rgb':c,'thermal':c,'depth':c}) and not aligned({'depth':c,'rgb':{**c,'translation_m':[.01,0,0]}})
    print('JOINT_CAPTURE_SELFTEST_OK 7',flush=True)

def live(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from rclpy.duration import Duration
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image,CameraInfo
    from nav_msgs.msg import Odometry
    from tf2_ros import Buffer,TransformListener,TransformException
    class Probe(Node):
        def __init__(self):
            super().__init__('rescue_joint_capture_v1',parameter_overrides=[Parameter('use_sim_time',Parameter.Type.BOOL,True)])
            self.b={s:{k:OrderedDict() for k in ts} for s,ts in SOURCES.items()};self.c={s:{k:OrderedDict() for k in ts} for s,ts in SOURCES.items()}
            self.counts={s:{k:{'image':0,'info':0} for k in ts} for s,ts in SOURCES.items()};self.odom=None
            self.tf=Buffer(cache_time=Duration(seconds=20),node=self);self.listener=TransformListener(self.tf,self)
            for s,ts in SOURCES.items():
                for k,t in ts.items():
                    self.create_subscription(Image,t,lambda m,s=s,k=k:self.put(s,k,m,False),qos_profile_sensor_data)
                    self.create_subscription(CameraInfo,t+'/camera_info',lambda m,s=s,k=k:self.put(s,k,m,True),qos_profile_sensor_data)
            self.create_subscription(Odometry,'/model/rescue_ugv/odometry',self.on_odom,qos_profile_sensor_data)
        def put(self,s,k,m,info):
            d=(self.c if info else self.b)[s][k];d[stamp(m)]=(time.monotonic(),m); self.counts[s][k]['info' if info else 'image']+=1
            while len(d)>24:d.popitem(last=False)
        def on_odom(self,m): self.odom=(time.monotonic(),m)
        def common(self,s):
            now=time.monotonic();sim=self.get_clock().now().nanoseconds
            bufs=[*self.b[s].values(),*self.c[s].values()]
            return {n for n in set.intersection(*(set(b) for b in bufs)) if n>0 and 0<=sim-n<=3_000_000_000 and all(now-b[n][0]<=8 for b in bufs)}
        def camera(self,s,n):
            target='map' if s=='ground' else 'world'; cams={}; data={}
            for k in SOURCES[s]:
                im=self.b[s][k][n][1]; ci=self.c[s][k][n][1]
                if (ci.height,ci.width)!=SHAPES[s] or ci.header.frame_id!=im.header.frame_id+'_optical' or any(abs(x)>1e-8 for x in ci.d): raise ValueError('CAMERA_INFO '+s+'/'+k)
                intr=[ci.k[0],ci.k[4],ci.k[2],ci.k[5]]
                if not np.isfinite(intr).all() or min(intr[:2])<=0: raise ValueError('INTRINSICS')
                tf=transform(self.tf.lookup_transform(target,ci.header.frame_id,Time.from_msg(im.header.stamp)))
                cams[k]={'intrinsics':intr,'image_frame':im.header.frame_id,'optical_frame':ci.header.frame_id,'encoding':im.encoding,**tf}
                data[k]=decode(im,k,SHAPES[s])
            if not aligned(cams): raise ValueError('CAMERA_GEOMETRY '+s)
            return cams,data
    a.outdir.mkdir(parents=True,exist_ok=False); report={'status':'JOINT_CAPTURE_INCOMPLETE','samples':[],'motion_authorized':False,'registration_validated':False,'localization_validated':False,'approved_training_samples':0,'cross_skew_limit_ms':100,'within_source_skew_ms':0,'limitations':['static capture only','camera metadata consistency is not independent registration','air world and ground map remain separate unless TF actually exists','no labels or navigation']}; node=None;reason='STARTING';err=None;last=(0,0);anchor=None
    try:
        rclpy.init();node=Probe();end=time.monotonic()+a.timeout; next_diag=time.monotonic()+10
        while rclpy.ok() and time.monotonic()<end and len(report['samples'])<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            if ram_mib()<3072: raise RuntimeError('LOW_RAM')
            if time.monotonic()>=next_diag:
                print('JOINT_WAIT',reason,json.dumps(node.counts),flush=True);next_diag=time.monotonic()+10
            if node.odom is None or time.monotonic()-node.odom[0]>2:reason='WAIT_ODOM';continue
            od=node.odom[1];tw=od.twist.twist;vel=[tw.linear.x,tw.linear.y,tw.angular.z]
            if not np.isfinite(vel).all() or math.hypot(*vel[:2])>.02 or abs(vel[2])>.03:raise RuntimeError('ROBOT_MOVING')
            g=node.common('ground');air=node.common('air');pp=pairs(g,air,last)
            if not pp:reason=f'WAIT_SYNC ground={len(g)} air={len(air)}';continue
            for gn,an in pp:
                if abs(stamp(od)-gn)>500_000_000:reason='WAIT_ODOM_STAMP';continue
                try:
                    gc,gd=node.camera('ground',gn);ac,ad=node.camera('air',an)
                    gt=Time.from_msg(node.b['ground']['rgb'][gn][1].header.stamp)
                    at=Time.from_msg(node.b['air']['rgb'][an][1].header.stamp)
                    pose=transform(node.tf.lookup_transform('map','rescue_ugv/chassis',gt))
                    try: mw={'available':True,**transform(node.tf.lookup_transform('map','world',at))}
                    except TransformException as e:mw={'available':False,'reason':str(e)}
                except TransformException as e:reason='WAIT_TF '+str(e);continue
                if anchor is None:anchor=pose
                p=np.array(pose['quaternion_xyzw']);q=np.array(anchor['quaternion_xyzw']);delta=2*math.acos(min(1.,abs(float(p@q))))
                if np.linalg.norm(np.array(pose['translation_m'])-anchor['translation_m'])>.025 or delta>math.radians(1):raise RuntimeError('POSE_DRIFT')
                arr={f'{s}_{k}':v for s,d in [('ground',gd),('air',ad)] for k,v in d.items()}; name=f'pair_{len(report["samples"]):02d}.npz'; np.savez_compressed(a.outdir/name,**arr)
                row={'file':name,'sha256':hashlib.sha256((a.outdir/name).read_bytes()).hexdigest(),'content_sha256':hashlib.sha256(b''.join(v.tobytes() for v in arr.values())).hexdigest(),'ground_stamp_ns':gn,'air_stamp_ns':an,'cross_skew_ms':abs(gn-an)/1e6,'ground_cameras':gc,'air_cameras':ac,'ground_target_frame':'map','air_target_frame':'world','ground_pose':pose,'map_from_world':mw,'odom_stamp_ns':stamp(od),'odom_velocity':vel}
                report['samples'].append(row);last=(gn,an);reason='OK';print('JOINT_PAIR',len(report['samples']),'SKEW_MS',row['cross_skew_ms'],'MAP_WORLD_TF',mw['available'],flush=True);break
        if len(report['samples'])==a.frames:report['status']='JOINT_CAPTURE_COMPLETE'
    except (Exception,KeyboardInterrupt) as e:err=repr(e)
    finally:
        report.update(completed=len(report['samples']),unique_pairs=len({r['content_sha256'] for r in report['samples']}),last_reason=reason,error=err,sensor_counts=node.counts if node else {})
        (a.outdir/'JOINT_CAPTURE_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    return 0 if report['status']=='JOINT_CAPTURE_COMPLETE' else 2

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--outdir',type=Path);p.add_argument('--frames',type=int,default=3);p.add_argument('--timeout',type=float,default=90);a=p.parse_args();selftest()
    if a.self_test:return 0
    if a.outdir is None or not 1<=a.frames<=5 or not 10<=a.timeout<=120:p.error('outdir required; frames 1..5; timeout 10..120')
    return live(a)
if __name__=='__main__':raise SystemExit(main())
