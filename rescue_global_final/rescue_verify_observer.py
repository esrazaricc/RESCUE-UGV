#!/usr/bin/env python3
"""Read-only ROS2 ground tracking smoke test. No control, goals or TF publishing."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from collections import Counter
import numpy as np

TOPICS = {'rgb':'/rescue_ugv/camera','thermal':'/rescue_ugv/thermal','depth':'/rescue_ugv/depth'}
MODEL_SHA = '97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5'

def ns(t):
    return int(t.sec)*10**9+int(t.nanosec)

def decode(m,k):
    enc,dt,ch={'rgb':('rgb8',np.dtype('u1'),3),'thermal':('mono16',np.dtype('u2'),1),'depth':('32FC1',np.dtype('f4'),1)}[k]
    w,h=320,240
    width=w*dt.itemsize*ch
    if (m.width,m.height,m.encoding)!=(w,h,enc) or m.step<width or len(m.data)!=m.step*h:
        raise ValueError(f'{k}: unexpected image {m.width}x{m.height} {m.encoding} step={m.step}')
    raw=np.frombuffer(bytes(m.data),np.uint8).reshape(h,m.step)[:,:width].copy()
    return raw.view(dt.newbyteorder('>' if m.is_bigendian else '<')).reshape((h,w,3) if ch==3 else (h,w)).astype(dt,copy=False)

def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--frames',type=int,default=20)
    ap.add_argument('--live-feed',type=Path,required=True)
    ap.add_argument('--timeout',type=float,default=120)
    ap.add_argument('--runtime',type=Path,default=Path.home()/'arzu_runtime_v3_review/ARZU_PERCEPTION_RUNTIME_V3')
    a=ap.parse_args()
    if not 1<=a.frames<=1200 or a.timeout<=0: ap.error('invalid limits')
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.runtime.resolve()))
    from target_tracker import TrackedGroundRuntime
    import rclpy
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from rclpy.time import Time
    from sensor_msgs.msg import Image,CameraInfo
    from tf2_msgs.msg import TFMessage
    from tf2_ros import Buffer,TransformListener,TransformException
    from scipy.spatial.transform import Rotation
    rt=TrackedGroundRuntime(a.runtime/'tracking_config.json',pose_mode='odometry')
    cfg=rt.cfg; fr=cfg['frames']; cam=cfg['camera']
    images={k:{} for k in TOPICS}; infos={}; counts=Counter(); rows=[]; calibration=None; last=0; error=None; poses=[]; last_unique_hash=None
    rclpy.init()
    node=rclpy.create_node('rescue_verify_observer')
    qos=QoSProfile(depth=30,reliability=ReliabilityPolicy.BEST_EFFORT,durability=DurabilityPolicy.VOLATILE)
    buf=Buffer(); listener=TransformListener(buf,node,spin_thread=False)
    def image(k,m):
        t=ns(m.header.stamp); counts[k]+=1
        if t>0: images[k][t]=m
        while len(images[k])>50: del images[k][min(images[k])]
    def info(k,m): infos[k]=m
    def odom_tf(m):
        for tf in m.transforms:
            if (tf.header.frame_id,tf.child_frame_id)!=(fr['odom_frame_id'],fr['base_frame_id']): continue
            t=ns(tf.header.stamp); p=tf.transform.translation; q=tf.transform.rotation
            xyz=[p.x,p.y,p.z]; quat=[q.x,q.y,q.z,q.w]
            if t<=0: continue
            ok,why=rt.add_odometry(t,tf.header.frame_id,tf.child_frame_id,xyz,quat)
            counts['odom_accepted' if ok else 'odom_rejected']+=1
            if not ok: counts['odom_reject_'+str(why)]+=1
            else: poses.append(dict(stamp_ns=t,xyz=xyz,quat_xyzw=quat))
    for k,topic in TOPICS.items():
        node.create_subscription(Image,topic,lambda m,k=k:image(k,m),qos)
        node.create_subscription(CameraInfo,topic+'/camera_info',lambda m,k=k:info(k,m),qos)
    node.create_subscription(TFMessage,'/tf',odom_tf,qos)
    # CameraInfo must describe optical frames with the expected intrinsics and actual TF.
    def validate_calibration():
        expected=np.asarray(cam['intrinsics_fx_fy_cx_cy'])
        expected_p=np.asarray(cam['base_from_camera_xyz_m'])
        expected_R=Rotation.from_euler('xyz',cam['base_from_camera_rpy_rad']).as_matrix() @ np.array([[0,0,1],[-1,0,0],[0,-1,0]])
        data={}
        for k,m in infos.items():
            if (m.width,m.height)!=(320,240): raise ValueError('camera_info dimensions '+k)
            kk=np.array([m.k[0],m.k[4],m.k[2],m.k[5]])
            if not np.allclose(kk,expected,atol=.05,rtol=0): raise ValueError(f'camera_info intrinsics {k}: {kk.tolist()} expected {expected.tolist()}')
            frame=m.header.frame_id
            if not frame: raise ValueError('empty camera_info frame '+k)
            # Some CameraInfo publishers name the sensor frame rather than its optical child.
            optical=frame if frame.endswith('_optical') else frame+'_optical'
            tf=buf.lookup_transform(fr['base_frame_id'],optical,Time())
            p=tf.transform.translation; q=tf.transform.rotation
            pos=[p.x,p.y,p.z]; quat=[q.x,q.y,q.z,q.w]
            if not np.allclose(pos,expected_p,atol=.002,rtol=0) or not np.allclose(Rotation.from_quat(quat).as_matrix(),expected_R,atol=.002,rtol=0):
                raise ValueError('camera optical extrinsics mismatch '+k)
            data[k]=dict(info_frame=frame,optical_frame=optical,intrinsics=kk.tolist(),base_from_optical_xyz=pos,base_from_optical_quat=quat)
        if data['rgb']['optical_frame']!=fr['optical_frame_id']: raise ValueError('RGB optical frame differs from tracker config')
        return data
    start=time.monotonic(); next_log=start+10
    try:
        while rclpy.ok() and time.monotonic()-start<a.timeout and len(rows)<a.frames:
            rclpy.spin_once(node,timeout_sec=.05)
            if time.monotonic()>=next_log:
                print('GROUND_PROGRESS',len(rows),dict(counts),'camera_info',list(infos),flush=True); next_log=time.monotonic()+10
            if len(infos)!=3: continue
            if calibration is None:
                try: calibration=validate_calibration()
                except TransformException: continue
                save(a.out/'CAMERA_METADATA.json',calibration)
                print('GROUND_CAMERA_METADATA_OK',json.dumps(calibration),flush=True)
            stamps=sorted(set.intersection(*(set(v) for v in images.values())))
            stamps=[t for t in stamps if t>last and (not last or t-last>=200_000_000)]
            # Require bracketing real odom samples (no extrapolation or simulator ground truth).
            for t in stamps:
                T,why=rt.tracker.poses.lookup(t)
                if T is None or why not in ('exact','interpolated'): continue
                msgs={k:images[k][t] for k in TOPICS}
                arrays={k:decode(m,k) for k,m in msgs.items()}
                result=rt.step(t,**arrays,sensor_stamps_ns={k:t for k in TOPICS})
                if result['tracking']['pose_status']!='ok' or result['model']['sha256']!=MODEL_SHA or not all(result['sensor_status'].get(k)=='ok' for k in TOPICS):
                    raise ValueError('Runtime metadata or pose check failed')
                if result['tracking']['motion_authorized'] is not False: raise ValueError('Unexpected motion flag')
                name=f'frame_{len(rows):03d}.npz'
                np.savez_compressed(a.out/name,**arrays)
                rows.append(dict(file=name,stamp_ns=t,image_frames={k:m.header.frame_id for k,m in msgs.items()},result=result))
                last=t
                h=hashlib.sha256()
                for k in TOPICS:h.update(arrays[k].tobytes())
                digest=h.hexdigest()
                same_as_last_unique=bool(result['tracking']['duplicate_frame'] and digest==last_unique_hash)
                if not result['tracking']['duplicate_frame']:last_unique_hash=digest
                feed=dict(stamp_ns=t,received_monotonic=time.monotonic(),same_as_last_unique=same_as_last_unique,result=result)
                tmp=a.live_feed.with_suffix('.tmp')
                save(tmp,feed); tmp.replace(a.live_feed)
                print('GROUND_FRAME',len(rows),json.dumps(dict(stamp_ns=t,pose=result['tracking']['pose_lookup'],sensors=result['sensor_status'],candidates=len(result['candidates']),targets=result['tracking']['target_count'],confirmed=result['tracking']['confirmed_count'],duplicate=result['tracking']['duplicate_frame'],latency_ms=result['tracking']['total_latency_ms'])),flush=True)
                break
            for v in images.values():
                for t in list(v):
                    if t<=last: del v[t]
    except (Exception,KeyboardInterrupt) as e:
        error=repr(e)
    finally:
        passed=len(rows)==a.frames and error is None
        report=dict(status='GROUND_LIVE_COMPLETE' if passed else 'GROUND_LIVE_INCOMPLETE',completed=len(rows),requested=a.frames,error=error,counts=dict(counts),camera_metadata_checked=calibration is not None,pose_source='ROS /tf odom->chassis',model_sha256=MODEL_SHA,registration_validated=False,localization_validated=False,motion_authorized=False,limitations=['Continuous observer; live motion validation required','Camera metadata agreement is not independent geometric calibration','No map-coordinate association or motor control','Tracker calibration and thresholds unmodified; base height assumption not independently verified'],samples=rows)
        save(a.out/'GROUND_LIVE_REPORT.json',report); save(a.out/'ODOM_TF_SAMPLES.json',poses)
        print('GROUND_LIVE_SUMMARY',json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
        print('REPORT:',a.out/'GROUND_LIVE_REPORT.json',flush=True)
        node.destroy_node(); rclpy.try_shutdown()
    return 0 if passed else 1

if __name__=='__main__': raise SystemExit(main())
