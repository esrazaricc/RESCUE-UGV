import sys,json,time
from pathlib import Path
from collections import Counter,deque
import numpy as np
from alignment import decode,alignment
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy,qos_profile_sensor_data
from rclpy.event_handler import SubscriptionEventCallbacks
from sensor_msgs.msg import Image,CameraInfo
from tf2_ros import Buffer,TransformListener,TransformException
from rclpy.time import Time
from rosgraph_msgs.msg import Clock

keys=['rgb','thermal','depth']
def stamp(m):
    return m.header.stamp.sec*10**9+m.header.stamp.nanosec

def run(out):
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true'])
    n=Node('rescue_air_observer95',enable_rosout=False,start_parameter_services=False)
    buf=Buffer(node=n)
    listener=TransformListener(buf,n)
    clock=0
    def tick(m):
        nonlocal clock
        t=m.clock.sec*10**9+m.clock.nanosec
        if t<clock:raise RuntimeError('CLOCK_RESET')
        clock=t
    n.create_subscription(Clock,'/clock',tick,qos_profile_sensor_data)
    images={k:{} for k in keys}
    infos={k:{} for k in keys}
    cnt=Counter()
    loss=Counter()
    stamps={k:[] for k in keys}
    stats=dict(counts=cnt,loss_events_total=loss,times_ns=stamps,qos={},formats={},motion_authorized=False)
    rows=[]
    def callback(k,info):
        def receive(m):
            t=stamp(m)
            dest=infos[k] if info else images[k]
            cnt[k+('_info' if info else '')]+=1
            if not info:
                stats['formats'][k]=[m.width,m.height,m.encoding]
                stamps[k].append(t)
            if t>0:dest[t]=m
            while len(dest)>10:del dest[min(dest)]
        return receive
    def lost(k):
        def receive(e):loss[k]+=e.total_count_change
        return receive
    def spin():rclpy.spin_once(n,timeout_sec=.05)
    try:
        topics={k:'/aerial/'+k for k in keys}
        start=time.monotonic()
        while time.monotonic()-start<8 and not all(n.count_publishers(t) for t in topics.values()):spin()
        for k,t in topics.items():
            pubs=n.get_publishers_info_by_topic(t)
            rel=ReliabilityPolicy.RELIABLE if pubs and all(p.qos_profile.reliability==ReliabilityPolicy.RELIABLE for p in pubs) else ReliabilityPolicy.BEST_EFFORT
            stats['qos'][k]=dict(publishers=[p.node_name for p in pubs],subscription=rel.name)
            qos=QoSProfile(depth=5,reliability=rel)
            try:n.create_subscription(Image,t,callback(k,False),qos,event_callbacks=SubscriptionEventCallbacks(message_lost=lost(k)))
            except Exception as e:
                stats['loss_monitor_'+k]=str(e)
                n.create_subscription(Image,t,callback(k,False),qos)
            n.create_subscription(CameraInfo,t+'/camera_info',callback(k,True),qos_profile_sensor_data)
        print(stats['qos'],flush=True)
        start=report=time.monotonic()
        last=0
        wait='NO_TRIPLET'
        while time.monotonic()-start<70 and len(rows)<6:
            spin()
            if time.monotonic()-report>5:
                print('WAIT',wait,dict(cnt),'loss',dict(loss),flush=True)
                report=time.monotonic()
            matched=sorted(t for t in set.intersection(*(set(x) for x in images.values())) if last<t<=clock and clock-t<=12*10**9)
            if not matched:continue
            t=matched[0]
            cams={}
            for k in keys:
                msg=images[k][t]
                ci=infos[k].get(t)
                if ci is None:
                    wait='NO_INFO_'+k
                    break
                if ci.width!=msg.width or ci.height!=msg.height or not np.isfinite(ci.k).all() or min(ci.k[0],ci.k[4])<=0:raise ValueError('CAMERA_INFO')
                ts=Time.from_msg(msg.header.stamp)
                try:
                    tr=buf.lookup_transform('world',ci.header.frame_id,ts).transform
                    buf.lookup_transform(ci.header.frame_id,msg.header.frame_id,ts)
                except TransformException as e:
                    wait='TF '+str(e)
                    break
                p,q=tr.translation,tr.rotation
                if not np.isfinite([p.x,p.y,p.z,q.x,q.y,q.z,q.w]).all():raise ValueError('TF')
                cams[k]=dict(stamp_ns=t,optical_frame=ci.header.frame_id,image_frame=msg.header.frame_id,
                    intrinsics=[ci.k[0],ci.k[4],ci.k[2],ci.k[5]],target_from_optical_translation_m=[p.x,p.y,p.z],
                    target_from_optical_quaternion_xyzw=[q.x,q.y,q.z,q.w])
            if len(cams)<3 and clock-t<3*10**9:continue
            r=dict(file=f'air_{len(rows):02d}.npz',target_frame='world',stamps_ns=dict.fromkeys(keys,t),skew_ms=0)
            if len(cams)==3:
                r['cameras']=cams
                try:alignment(r)
                except ValueError as e:r.pop('cameras');r['error']=str(e)
            else:r['error']=wait
            np.savez_compressed(out/r['file'],**{k:decode(images[k][t],k) for k in keys})
            rows.append(r)
            print('SYNC',len(rows),t,r.get('error','TF_OK'),flush=True)
            last=t
            wait='NEXT_TRIPLET'
        stats['last_wait']=wait
    finally:
        stats.update(clock=clock,matched=len(rows),calibrated=sum('cameras' in r for r in rows))
        for name,data in [('streams',stats),('rows',rows)]:
            (out/(name+'.json')).write_text(json.dumps(data,indent=2))
        print('END',dict(cnt),'matched',len(rows),'calibrated',stats['calibrated'])
        n.destroy_node()
        rclpy.try_shutdown()
if __name__=='__main__':run(Path(sys.argv[1]))
