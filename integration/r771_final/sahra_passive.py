"""Read-only stationary RGB/thermal/depth capture. Only zero Twist is sent."""
import math,time

def stable_pose(a,b):
    return math.dist(a[:2],b[:2])<.07 and abs(math.remainder(a[2]-b[2],math.tau))<.07

def capture(n,buf,state,folder,seed,yaw,pub,client,stop,key):
    import rclpy,burst
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image
    from std_srvs.srv import Empty
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from cv_bridge import CvBridge
    from tf2_ros import TransformException
    from controller import stopped,stop_check,uncertainty
    import re,os
    def require(ok,reason):
        if not ok:raise RuntimeError(reason)
    def zero():pub.publish(Twist())
    def pose(stamp):
        coords={}
        for k,frame in [('map_pose','map'),('odom_pose','rescue_ugv/odom')]:
            tf=buf.lookup_transform(frame,'rescue_ugv/chassis',Time(nanoseconds=stamp))
            h=tf.transform
            coords[k]=[h.translation.x,h.translation.y,yaw(h.rotation)]
        return coords
    require(re.fullmatch('sim_r54_[a-f0-9]{20}',key) and os.getenv('GZ_PARTITION','').startswith('r54_'),'SIMULATION_ONLY')
    require(pub.get_subscription_count()==1 and n.count_publishers('/'+key)==1 and n.count_publishers('/clock')==1,'ROS_ISOLATION')
    subs=[];images={};selected={};coords={};cv=CvBridge()
    state['monitoring']=True
    try:
        stop_check(n,zero,state)
        require(state.get('stop_confirmed'),'STOP_NOT_CONFIRMED')
        floor=n.get_clock().now().nanoseconds
        require(floor>0 and not stop.exists(),'OPERATOR_STOP')
        def receive(m,k):
            t=m.header.stamp.sec*10**9+m.header.stamp.nanosec
            if t>floor:
                images.setdefault(t,{})[k]=m
                while len(images)>64:del images[min(images)]
        for k,topic in [('rgb','camera'),('thermal','thermal'),('depth','depth')]:
            subs.append(n.create_subscription(Image,'/rescue_ugv/'+topic,lambda m,k=k:receive(m,k),qos_profile_sensor_data))
        deadline=time.monotonic()+25
        last=floor;request_at=0
        current=seed
        while time.monotonic()<deadline:
            require(not stop.exists(),'OPERATOR_STOP')
            zero();rclpy.spin_once(n,timeout_sec=.04)
            now=n.get_clock().now().nanoseconds
            require(now>=last,'CLOCK_REVERSED');last=now
            require(pub.get_subscription_count()==1 and n.count_publishers('/'+key)==1 and n.count_publishers('/clock')==1,'ROS_ISOLATION')
            require(stopped(state) and 'first_uncertain' not in state,'PASSIVE_MOVEMENT_OR_POSE_UNCERTAIN')
            if time.monotonic()>=request_at and client.service_is_ready():
                client.call_async(Empty.Request());request_at=time.monotonic()+.6
            if not (-.3e9<=now-state['odom_ns']<=.4e9 and -.4e9<=now-state['amcl_ns']<=.8e9):continue
            try:
                tf=buf.lookup_transform('map','rescue_ugv/chassis',Time())
                lag=now-tf.header.stamp.sec*10**9-tf.header.stamp.nanosec
                if not -.4e9<=lag<=.65e9:continue
                h=tf.transform;current=[h.translation.x,h.translation.y,yaw(h.rotation)]
            except TransformException:continue
            require(not uncertainty(current,state['variance']) and stable_pose(seed,current),'PASSIVE_POSE_DRIFT')
            for t in sorted(images):
                if t in selected or set(images[t])!={'rgb','thermal','depth'} or not floor<t<=now or now-t>800000000:continue
                try:c=pose(t)
                except TransformException:continue
                require(stable_pose(seed,c['map_pose']),'PASSIVE_FRAME_DRIFT')
                selected[t]=dict(images[t]);coords[t]=c
            times=sorted(selected)
            if len(times)>=3 and times[-1]-times[0]>=400000000:break
        else:raise RuntimeError('PASSIVE_CAPTURE_TIMEOUT')
        stop_check(n,zero,state)
        require(state.get('stop_confirmed') and 'first_uncertain' not in state,'STOP_NOT_CONFIRMED')
        require(state['final_odometry']['t']>=max(times),'STOP_BEFORE_FRAME')
        require(not stop.exists(),'OPERATOR_STOP')
        frames=burst.save(selected,times,floor,coords.get,
            lambda m,k:cv.imgmsg_to_cv2(m,'rgb8' if k=='rgb' else 'passthrough').copy(),folder)
        require(len(frames)>=3,'POST_STOP_FRAMES_MISSING')
        state.update(status='SIM_POSE_REACHED_BURST',frames=frames,stop_ns=floor,stationary_ns=floor,estimated_pose=current)
    finally:
        zero()
        for sub in subs:n.destroy_subscription(sub)
        state['monitoring']=False
