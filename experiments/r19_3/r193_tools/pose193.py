"""Diagnostic only. Compare robot position, never read victim coordinates."""
import time,math,json,sys,threading
from pathlib import Path
from scipy.spatial.transform import Rotation
def compare(reg,p,q,m,r):
    tf=reg['world_from_map']
    yaw=math.radians(tf['yaw_deg'])
    x,y=tf['xy_m']
    pred=[x+m[0]*math.cos(yaw)-m[1]*math.sin(yaw),y+m[0]*math.sin(yaw)+m[1]*math.cos(yaw)]
    def angle(v):return Rotation.from_quat(v).as_euler('xyz')[2]
    return {'xy_delta_m':math.dist(p[:2],pred),'yaw_delta_deg':abs(math.degrees(math.remainder(angle(q)-angle(r)-yaw,math.tau))),'predicted_world_xy':pred,'gazebo_xy':p[:2],'registration_validated':False,'motion_authorized':False}
def collect(out):
    import rclpy
    from rclpy.time import Time
    from rclpy.clock import ClockType
    from tf2_ros import Buffer,TransformListener,TransformException
    from gz.transport13 import Node
    from gz.msgs10.pose_v_pb2 import Pose_V
    gz=Node()
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true'])
    node=rclpy.create_node('r16_pose_check')
    buf=Buffer(node=node);listener=TransformListener(buf,node)
    import collections
    pending=collections.deque(maxlen=180)
    def receive(msg):
        ns=msg.header.stamp.sec*10**9+msg.header.stamp.nsec
        for pose in msg.pose:
            if pose.name=='rescue_ugv' and ns>0:
                p,q=pose.position,pose.orientation
                pending.append((ns,[p.x,p.y],[q.x,q.y,q.z,q.w]))
                break
    topic='/world/rescue_disaster_30x30_v4/dynamic_pose/info'
    if not gz.subscribe(Pose_V,topic,receive):raise RuntimeError('GZ_SUBSCRIBE')
    reg=json.loads((out/'registration.json').read_text())
    samples=[]
    end=time.monotonic()+9
    try:
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.02)
            if not pending:continue
            ns,p,q=pending[0]
            if samples and ns < samples[-1]['stamp_ns']+200000000:
                pending.popleft()
                continue
            try:tr=buf.lookup_transform('map','rescue_ugv/chassis',Time(nanoseconds=ns,clock_type=ClockType.ROS_TIME)).transform
            except TransformException:
                if len(pending)>1:pending.popleft()
                continue
            a,b=tr.translation,tr.rotation
            result=compare(reg,p,q,[a.x,a.y],[b.x,b.y,b.z,b.w])
            result.update(stamp_ns=ns,topic=topic)
            pending.popleft()
            samples.append(result)
            if len(samples)<3:continue
            result=dict(samples=samples,xy_max_m=max(s['xy_delta_m'] for s in samples),
                        yaw_max_deg=max(s['yaw_delta_deg'] for s in samples),
                        registration_validated=False,motion_authorized=False)
            (out/'pose_check.json').write_text(json.dumps(result,allow_nan=False))
            print('ROBOT_POSE_DIAGNOSTIC',result);return
        raise RuntimeError('NO_TIME_MATCHED_GZ_TF')
    finally:
        try:
            gz.unsubscribe(topic)
            del gz
        finally:
            listener.unregister()
            node.destroy_node()
            rclpy.try_shutdown()
if __name__=='__main__':collect(Path(sys.argv[1]))
