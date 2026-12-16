#!/usr/bin/env python3
"""Read-only stationary VERIFY experiment: exact RGB/thermal/depth/CameraInfo/TF.
No Nav2 client, motor publisher, ground-truth input, or training label approval.
"""
import argparse, hashlib, io, json, math, sys, time, tarfile
from collections import OrderedDict
from pathlib import Path
import numpy as np
from scipy.ndimage import label

ROOT=Path.home()/'fusion_v3_dev'
TOPICS={'rgb':'/rescue_ugv/camera','thermal':'/rescue_ugv/thermal','depth':'/rescue_ugv/depth'}
WARM=(30000,31800); RANGE=(.1,30.)
SPREAD_MAX=.5 # existing thermal_localizer.py depth-quality gate
CENTER_GATE=.25 # experimental stationary surface consistency only

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,reason):
    if not ok:raise ValueError(reason)
def available_mib():
    return int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])/1024

def matrix(q):
    q=np.asarray(q,float);require(q.shape==(4,) and np.isfinite(q).all() and abs(np.linalg.norm(q)-1)<.001,'INVALID_QUATERNION')
    x,y,z,w=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def components(th,d):
    require(th.shape==d.shape==(240,320),'INVALID_SHAPE')
    lab,n=label((th>=WARM[0])&(th<=WARM[1]),structure=np.ones((3,3),int))
    for i in range(1,n+1):
        v,u=np.where(lab==i);z=d[v,u];valid=np.isfinite(z)&(z>RANGE[0])&(z<RANGE[1]);nv=int(valid.sum())
        if nv<12 or nv/len(u)<.5:continue
        yield {'bbox_uv':[int(u.min()),int(v.min()),int(u.max()),int(v.max())],'warm_pixels':len(u),'valid_depth_pixels':nv,'valid_depth_fraction':nv/len(u)}, u[valid],v[valid],z[valid].astype(float)

def project(u,v,z,k,t,q):
    fx,fy,cx,cy=map(float,k);t=np.asarray(t,float)
    require(fx>0 and fy>0 and np.isfinite(k).all() and t.shape==(3,) and np.isfinite(t).all(),'INVALID_CALIBRATION')
    p=np.column_stack(((u-cx)*z/fx,(v-cy)*z/fy,z))
    return p@matrix(q).T+t

def surfaces(th,d,k,t,q):
    rows=[]
    for rec,u,v,z in components(th,d):
        points=project(u,v,z,k,t,q);spread=float(np.percentile(z,90)-np.percentile(z,10))
        rec.update(depth_median_m=float(np.median(z)),depth_p90_p10_m=spread,depth_quality_ok=spread<=SPREAD_MAX,
                   provisional_map_surface_m=np.median(points,axis=0).tolist(),surface_extent_m=(np.percentile(points,95,axis=0)-np.percentile(points,5,axis=0)).tolist(),semantic_confirmed=False,localization_validated=False,motion_authorized=False)
        rows.append(rec)
    return rows

def selftest():
    th=np.full((240,320),29315,np.uint16);d=np.ones(th.shape,np.float32)
    assert not list(components(th,d))
    th[30:33,40:44]=30800;assert len(list(components(th,d)))==1
    d[30,40]=np.nan;assert not list(components(th,d));d[30,40]=1
    p=project(np.array([160]),np.array([120]),np.array([2.]),[200,200,160,120],[1,2,3],[0,0,0,1]);assert np.allclose(p,[[1,2,5]])
    # optical x right, y down, z forward -> body x forward, y left, z up
    q=[-.5,.5,-.5,.5];assert np.allclose(matrix(q)@np.array([0,0,1]),[1,0,0])
    r=surfaces(th,d,[200,200,160,120],[0,0,0],[0,0,0,1]);assert r[0]['depth_quality_ok'] and not r[0]['motion_authorized']
    d[30:33,40:42]=3;assert not surfaces(th,d,[200,200,160,120],[0,0,0],[0,0,0,1])[0]['depth_quality_ok']
    print('VERIFY_LOCALIZE_SELFTEST_OK 7',flush=True)

def offline(path):
    # Validate actual previous raw arrays, but never invent missing map TF.
    with tarfile.open(path,'r:gz') as a:
        m=next(m for m in a.getmembers() if m.name.endswith('/EXPERT_CAPTURE.json'))
        rep=json.load(a.extractfile(m));prefix=m.name.rsplit('/',1)[0];rows=[]
        for r in rep['frames']:
            blob=a.extractfile(prefix+'/'+r['file']).read();require(hashlib.sha256(blob).hexdigest()==r['sha256'],'FRAME_HASH_MISMATCH')
            with np.load(io.BytesIO(blob),allow_pickle=False) as x:
                h=[]
                for rec,u,v,z in components(x['thermal'],x['depth']):
                    h.append({**rec,'depth_p90_p10_m':float(np.percentile(z,90)-np.percentile(z,10)),'depth_median_m':float(np.median(z))})
            rows.append({'role':r['role'],'hypotheses':h})
        print('OFFLINE_DEPTH_AUDIT',json.dumps(rows,allow_nan=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true');ap.add_argument('--archive',type=Path);ap.add_argument('--outdir',type=Path);ap.add_argument('--frames',type=int,default=5);ap.add_argument('--timeout',type=float,default=35);a=ap.parse_args();selftest()
    if a.archive:offline(a.archive)
    if a.self_test or a.archive:return 0
    if a.outdir is None or not 3<=a.frames<=10 or not 10<=a.timeout<=60:ap.error('require --outdir; frames 3..10; timeout 10..60')
    from rescue_v4_expert_capture_v2 import decode,load_hypothesis_channel,V2_RUNTIME,V2_HASHES,EXPECTED
    hyp=load_hypothesis_channel(V2_RUNTIME)
    import perception_runtime as rt
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from rclpy.duration import Duration
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image,CameraInfo
    from nav_msgs.msg import Odometry
    from tf2_ros import Buffer,TransformListener,TransformException
    def stamp(m):return int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
    def tfdata(tr):
        t=tr.transform.translation;q=tr.transform.rotation
        t=[t.x,t.y,t.z];q=[q.x,q.y,q.z,q.w];matrix(q);require(np.isfinite(t).all(),'INVALID_TF');return t,q
    class Probe(Node):
        def __init__(self):
            super().__init__('rescue_verify_localize_v1',parameter_overrides=[Parameter('use_sim_time',Parameter.Type.BOOL,True)])
            self.b={k:OrderedDict() for k in TOPICS};self.c={k:OrderedDict() for k in TOPICS};self.odom=None
            self.tf=Buffer(cache_time=Duration(seconds=15),node=self);self.listener=TransformListener(self.tf,self)
            for k,t in TOPICS.items():
                self.create_subscription(Image,t,lambda m,k=k:self.put(self.b[k],m),qos_profile_sensor_data)
                self.create_subscription(CameraInfo,t+'/camera_info',lambda m,k=k:self.put(self.c[k],m),qos_profile_sensor_data)
            self.create_subscription(Odometry,'/model/rescue_ugv/odometry',self.on_odom,qos_profile_sensor_data)
        def put(self,b,m):
            b[stamp(m)]=(time.monotonic(),m)
            while len(b)>16:b.popitem(last=False)
        def on_odom(self,m):self.odom=(time.monotonic(),m)
    require(available_mib()>=2048,'LOW_RAM');a.outdir.mkdir(parents=True,exist_ok=False)
    report={'status':'VERIFY_INCOMPLETE','samples':[],'motion_authorized':False,'registration_validated':False,'localization_validated':False,'approved_training_samples':0,'semantic_confirmed':False,'runtime_hashes':V2_HASHES,'profile':'compatibility','limits':{'depth_spread_m':SPREAD_MAX,'stationary_center_spread_m':CENTER_GATE},'limitations':['surface estimates, not person centers','stationary only; no independent registration or identity validation','no navigation client, route verification or training labels']}
    node=None;last=0;anchor=None;reason='WAITING';err=None
    try:
        runtime=rt.PerceptionRuntime(str(V2_RUNTIME/'config.json'),sources=('ground',));require(runtime.model_info()['ground']['sha256']==EXPECTED,'MODEL_HASH_MISMATCH')
        rclpy.init();node=Probe();end=time.monotonic()+a.timeout
        while rclpy.ok() and time.monotonic()<end and len(report['samples'])<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            require(available_mib()>=2048,'LOW_RAM');now=time.monotonic()
            if node.odom is None:reason='ODOM_MISSING';continue
            rx,od=node.odom;tw=od.twist.twist;vel=[tw.linear.x,tw.linear.y,tw.angular.z]
            if now-rx>1.0:reason='ODOM_STALE';continue
            require(np.isfinite(vel).all() and math.hypot(*vel[:2])<=.02 and abs(vel[2])<=.03,'ROBOT_MOVING')
            common=set.intersection(*(set(b) for b in [*node.b.values(),*node.c.values()]));eligible=[n for n in common if n>last and n-last>=200_000_000 and 0<=node.get_clock().now().nanoseconds-n<=1_700_000_000 and abs(stamp(od)-n)<=500_000_000]
            if not eligible:reason='WAIT_EXACT_SYNC';continue
            ns=max(eligible);group={k:node.b[k][ns][1] for k in TOPICS};infos={k:node.c[k][ns][1] for k in TOPICS}
            if any(now-b[k][ns][0]>1.7 for b in (node.b,node.c) for k in TOPICS):continue
            ts=Time.from_msg(group['depth'].header.stamp);cams={}
            try:
                for k in TOPICS:
                    ci=infos[k];im=group[k];require(ci.width==im.width==320 and ci.height==im.height==240 and ci.header.frame_id==im.header.frame_id+'_optical','CAMERA_FRAME_MISMATCH')
                    require(all(abs(x)<1e-8 for x in ci.d),'DISTORTION_UNSUPPORTED')
                    intr=[ci.k[0],ci.k[4],ci.k[2],ci.k[5]];require(np.isfinite(intr).all() and min(intr[:2])>0,'INVALID_INTRINSICS')
                    t,q=tfdata(node.tf.lookup_transform('map',ci.header.frame_id,ts));cams[k]={'intrinsics':intr,'map_translation':t,'map_quaternion':q,'image_frame':im.header.frame_id,'optical_frame':ci.header.frame_id}
                bt,bq=tfdata(node.tf.lookup_transform('map','rescue_ugv/chassis',ts))
            except TransformException as exc:reason='WAIT_TF '+str(exc);continue
            base=cams['depth']
            for c in cams.values():
                require(np.allclose(c['intrinsics'],base['intrinsics'],atol=1e-5,rtol=0) and np.linalg.norm(np.array(c['map_translation'])-base['map_translation'])<.001 and np.max(np.abs(matrix(c['map_quaternion'])-matrix(base['map_quaternion'])))<.001,'CAMERA_GEOMETRY_MISMATCH')
            yaw=math.atan2(matrix(bq)[1,0],matrix(bq)[0,0]);pose=[bt[0],bt[1],yaw]
            if anchor is None:anchor=pose
            require(math.hypot(pose[0]-anchor[0],pose[1]-anchor[1])<=.025 and abs(math.atan2(math.sin(yaw-anchor[2]),math.cos(yaw-anchor[2])))<=math.radians(1),'POSE_DRIFT')
            data={k:decode(group[k],k) for k in TOPICS};r=runtime.infer('ground',ns,**data,sensor_stamps_ns={k:ns for k in TOPICS},profile='compatibility')
            hs=surfaces(data['thermal'],data['depth'],base['intrinsics'],base['map_translation'],base['map_quaternion'])
            ref=hyp(data['thermal'],data['depth']);ref=[h for h in ref if h['status']=='THERMAL_DEPTH_HYPOTHESIS']
            require(sorted((tuple(h['bbox_uv']),h['warm_pixels'],h['valid_depth_pixels']) for h in hs)==sorted((tuple(h['bbox_uv']),h['warm_pixels'],h['valid_depth_pixels']) for h in ref),'HYPOTHESIS_COMPONENT_MISMATCH')
            name=f'frame_{len(report["samples"]):02d}.npz';np.savez_compressed(a.outdir/name,**data)
            report['samples'].append({'stamp_ns':ns,'file':name,'sha256':sha(a.outdir/name),'sensor_content_sha256':hashlib.sha256(b''.join(data[k].tobytes() for k in TOPICS)).hexdigest(),'cameras':cams,'map_pose':pose,'odom_stamp_ns':stamp(od),'odom_velocity':vel,'runtime':r,'surfaces':hs});last=ns;reason='OK'
            print('VERIFY_FRAME',len(report['samples']),json.dumps({'rgb_candidates':r['candidate_count'],'surfaces':hs},allow_nan=False),flush=True)
        rows=report['samples'];report['unique_triplets']=len({r['sensor_content_sha256'] for r in rows});report['status']='VERIFY_CAPTURE_COMPLETE' if len(rows)==a.frames else 'VERIFY_INCOMPLETE'
        if len(rows)==a.frames and all(len(r['surfaces'])==1 for r in rows):
            pts=np.array([r['surfaces'][0]['provisional_map_surface_m'] for r in rows]);center=np.median(pts,axis=0);spread=float(np.max(np.linalg.norm(pts-center,axis=1)));quality=all(r['surfaces'][0]['depth_quality_ok'] for r in rows)
            report['stationary_surface_summary']={'provisional_map_surface_m':center.tolist(),'max_deviation_m':spread,'depth_quality_all':quality,'stationary_consistent':spread<=CENTER_GATE,'independent_views':False,'approach_blocked':True,'blockers':['SEMANTIC_UNCONFIRMED','REGISTRATION_UNVALIDATED','ROUTE_UNCHECKED']+([] if quality else ['DEPTH_SPREAD'])}
    except (Exception,KeyboardInterrupt) as exc:err=repr(exc);report['status']='VERIFY_ERROR'
    finally:
        report.update(last_reason=reason,error=err,completed=len(report['samples']));(a.outdir/'VERIFY_LOCALIZE_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(report['status'],json.dumps({k:v for k,v in report.items() if k!='samples'},allow_nan=False),flush=True)
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
    return 0 if report['status']=='VERIFY_CAPTURE_COMPLETE' else 2
if __name__=='__main__':raise SystemExit(main())
