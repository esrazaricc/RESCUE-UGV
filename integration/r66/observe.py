"""R54 simulation-only seed check and path replay."""
import math,time,json,sys
from pathlib import Path
def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def ns(t):return t.sec*10**9+t.nanosec
def delta(a,b):return math.dist(a[:2],b[:2]),abs(math.remainder(a[2]-b[2],2*math.pi))
def valid(a,b):
    d,r=delta(a,b)
    return d<=.10 and r<=.10
def main(out):
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data as qos
    from geometry_msgs.msg import PoseWithCovarianceStamped,TransformStamped
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry
    from tf2_ros import Buffer,TransformListener,TransformBroadcaster,StaticTransformBroadcaster,TransformException
    from std_srvs.srv import Empty
    start=list(map(float,Path('origin.txt').read_text().split()))
    rclpy.init(args=[])
    n=rclpy.create_node('r53_check',parameter_overrides=[Parameter('use_sim_time',value=True)])
    from rclpy.duration import Duration
    buf=Buffer(cache_time=Duration(seconds=25));listener=TransformListener(buf,n);dyn=TransformBroadcaster(n);sta=StaticTransformBroadcaster(n)
    pub=n.create_publisher(PoseWithCovarianceStamped,'/initialpose',10)
    update=n.create_client(Empty,'/request_nomotion_update')
    state=dict(physical_motion_authorized=False,registration_validated=False,seed=start,checks=[],status='HOLD',odom_count=0,scan_count=0)
    def odom(m):
        p=m.pose.pose
        t=TransformStamped();t.header.stamp=m.header.stamp;t.header.frame_id='rescue_ugv/odom';t.child_frame_id='rescue_ugv/chassis'
        t.transform.translation.x=p.position.x;t.transform.translation.y=p.position.y;t.transform.rotation=p.orientation
        dyn.sendTransform(t)
        state.update(odom_count=state['odom_count']+1,odom_ns=ns(m.header.stamp),odom_xyyaw=[p.position.x,p.position.y,yaw(p.orientation)],speed=math.hypot(m.twist.twist.linear.x,m.twist.twist.linear.y),turn=abs(m.twist.twist.angular.z))
    def scan(m):
        frame=m.header.frame_id.lstrip('/')
        if frame not in ('rescue_ugv/chassis/lidar','lidar'):raise RuntimeError('Unexpected scan frame '+frame)
        if not state['scan_count']:
            t=TransformStamped();t.header.stamp=m.header.stamp;t.header.frame_id='rescue_ugv/chassis';t.child_frame_id=frame
            t.transform.translation.z=.12;t.transform.rotation.w=1.;sta.sendTransform(t)
        state.update(scan_count=state['scan_count']+1,scan_ns=ns(m.header.stamp),frame=frame,beams=len(m.ranges),angle_min=m.angle_min,angle_increment=m.angle_increment,ranges=[float(v) if math.isfinite(v) and m.range_min<=v<=m.range_max else None for v in m.ranges])
    def estimate(m):
        p=m.pose.pose
        state.update(amcl_ns=ns(m.header.stamp),amcl=[p.position.x,p.position.y,yaw(p.orientation)],variance=[m.pose.covariance[i] for i in [0,7,35]])
        from controller import uncertainty
        row=dict(t=state['amcl_ns'],xyyaw=state['amcl'],variance=state['variance'],odom=state.get('odom_xyyaw'),speed=state.get('speed'),turn=state.get('turn'),scan_ns=state.get('scan_ns'))
        state.setdefault('amcl_history',[]).append(row)
        issue=uncertainty(row['xyyaw'],row['variance'])
        if issue and state.get('monitoring'):
            state.setdefault('first_uncertain',dict(**row,issue=issue))
    n.create_subscription(Odometry,'/model/rescue_ugv/odometry',odom,qos)
    n.create_subscription(LaserScan,'/rescue_ugv/scan',scan,qos)
    n.create_subscription(PoseWithCovarianceStamped,'/amcl_pose',estimate,qos)
    until=time.monotonic()+90;sent=0;last=0;lasttf=0;good=0;requested=0
    try:
        while time.monotonic()<until:
            rclpy.spin_once(n,timeout_sec=.05)
            now=n.get_clock().now().nanoseconds
            if not now or not state['scan_count'] or state['odom_count']<5:continue
            if n.count_publishers('/model/rescue_ugv/cmd_vel'):raise RuntimeError('Unexpected command source')
            if n.count_publishers('/clock')!=1:continue
            if state['beams']!=1440 or sum(v is not None for v in state['ranges'])<100:continue
            if not all(-300000000<=now-state[k]<=800000000 for k in ('scan_ns','odom_ns')):continue
            if not sent and pub.get_subscription_count() and state['scan_count']>=3:
                msg=PoseWithCovarianceStamped();msg.header.frame_id='map';msg.pose.pose.position.x,msg.pose.pose.position.y=start[:2]
                msg.pose.pose.orientation.w=math.cos(start[2]/2);msg.pose.pose.orientation.z=math.sin(start[2]/2)
                msg.pose.covariance[0]=msg.pose.covariance[7]=.04**2;msg.pose.covariance[35]=.025**2
                pub.publish(msg);sent=now;print('AMCL seed',start,flush=True)
            if not sent:continue
            if time.monotonic()-requested>1 and update.service_is_ready():
                update.call_async(Empty.Request());requested=time.monotonic()
            if state.get('amcl_ns',0)<=max(last,sent) or state['scan_ns']<state['amcl_ns']:continue
            try:
                tr=buf.lookup_transform('map','rescue_ugv/odom',Time())
                h=buf.lookup_transform('map','rescue_ugv/chassis',Time()).transform
            except TransformException:continue
            stamp=ns(tr.header.stamp)
            if stamp<=lasttf or not -.35e9<=now-stamp<=.6e9 or not -.3e9<=now-state['amcl_ns']<=.8e9:continue
            last=state['amcl_ns'];lasttf=stamp
            xyz=[h.translation.x,h.translation.y,yaw(h.rotation)]
            from controller import uncertainty
            ok=not uncertainty(state['amcl'],state['variance']) and valid(start,xyz) and valid(start,state['amcl']) and state['speed']<.02 and state['turn']<.03
            good=good+1 if ok else 0
            state['checks'].append(dict(t=last,map_base=xyz,amcl=state['amcl'],delta=delta(start,xyz),ok=ok))
            print('CHECK',good,xyz,flush=True)
            if good>=3:
                from controller import drive
                drive(n,buf,state,out,yaw);return
        raise RuntimeError('AMCL_TIMEOUT')
    finally:
        if not (out/'mission.json').exists() or state['status']!='SIM_FOUR_STOPS_CAPTURED':
            (out/'localization.json').write_text(json.dumps(state))
        n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main(Path(sys.argv[1]))
