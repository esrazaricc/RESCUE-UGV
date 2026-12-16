"""Optional recordings only. Never publishes commands or changes arrival verdict."""
import time,json
import numpy as np

def stamp(msg):
    return msg.header.stamp.sec*10**9+msg.header.stamp.nanosec

def sample(n,folder,decode):
    import rclpy
    from sensor_msgs.msg import Image
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    buffers={k:{} for k in ('camera','thermal','depth')}
    odom=[];frames=[]
    def image(m,k):
        bucket=buffers[k]
        bucket[stamp(m)]=m
        if len(bucket)>18:del bucket[min(bucket)]
    def state(m):
        p=m.pose.pose.position;q=m.pose.pose.orientation
        odom.append([stamp(m),m.header.frame_id,m.child_frame_id,[p.x,p.y,p.z],[q.x,q.y,q.z,q.w]])
    for k in buffers:n.create_subscription(Image,'/rescue_ugv/'+k,lambda m,k=k:image(m,k),qos_profile_sensor_data)
    n.create_subscription(Odometry,'/model/rescue_ugv/odometry',state,qos_profile_sensor_data)
    until=time.monotonic()+15
    while len(frames)<16 and time.monotonic()<until:
        rclpy.spin_once(n,timeout_sec=.12)
        shared=set.intersection(*(set(x) for x in buffers.values()))
        for ts in sorted(shared):
            if ts<=0 or (frames and ts-frames[-1]<190000000):continue
            rgb,th,dep=[buffers[k][ts] for k in ('camera','thermal','depth')]
            if dep.encoding.lower() not in ('32fc1','16uc1') or th.encoding.lower() not in ('16uc1','mono16'):raise ValueError('Encoding')
            np.savez_compressed(folder/f'v6_{len(frames):02d}.npz',stamp_ns=ts,rgb=decode(rgb),thermal=decode(th).astype('uint16'),depth=(decode(dep)*(1 if dep.encoding.lower()=='32fc1' else .001)).astype('float32'))
            frames.append(ts)
            if len(frames)>=16:break
    (folder/'v6_odom.json').write_text(json.dumps(odom))
    return dict(frames=len(frames),duration_s=(frames[-1]-frames[0])*1e-9 if frames else 0,odom_count=len(odom))
