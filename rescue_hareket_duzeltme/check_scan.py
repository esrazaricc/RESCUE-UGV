#!/usr/bin/env python3
"""Read-only sensor check; never publishes motion."""
import math, time, sys
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time

def check(m):
    if m.header.frame_id != 'rescue_ugv/chassis/lidar': return 'BAD_FRAME'
    if len(m.ranges) < 300 or abs(m.angle_increment)*(len(m.ranges)-1) < math.radians(350): return 'INCOMPLETE_SCAN'
    if not (0 <= m.range_min < m.range_max and m.range_max >= 1.10): return 'BAD_RANGE'
    if any(not ((math.isinf(x) and x>0) or (math.isfinite(x) and m.range_min<=x<=m.range_max)) for x in m.ranges): return 'INVALID_RAY'
    return 'OK'

def main():
    rclpy.init(); node=Node('rescue_low_lidar_readonly_check'); samples=[]; bad=[]
    tf=Buffer(); listener=TransformListener(tf,node)
    def cb(m):
        status=check(m)
        if status!='OK': bad.append(status); return
        t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        near=min((float(x) if math.isfinite(x) else float(m.range_max)) for x in m.ranges)
        samples.append((time.monotonic(),t,near))
    sub=node.create_subscription(LaserScan,'/rescue_ugv/scan',cb,qos_profile_sensor_data)
    try:
        # TF_WAIT_FIX
        tf_deadline = time.monotonic() + 15

        while not tf.can_transform(
            'rescue_ugv/chassis',
            'rescue_ugv/chassis/lidar',
            Time()
        ):
            if time.monotonic() >= tf_deadline:
                print('LIDAR TF FAIL: transform unavailable')
                return 2

            rclpy.spin_once(node, timeout_sec=0.2)

        samples.clear()
        bad.clear()
        print('LIDAR TF READY', flush=True)

        deadline=time.monotonic()+18
        while time.monotonic()<deadline and len(samples)<6:
            rclpy.spin_once(node,timeout_sec=0.2)
        if len(samples)<6 or bad or any(b[1]<=a[1] for a,b in zip(samples,samples[1:])):
            print('LIDAR FAIL',len(samples),bad); return 2
        pubs=node.get_publishers_info_by_topic('/rescue_ugv/scan')
        if len(pubs)!=1:
            print('LIDAR PUBLISHER FAIL',[(p.node_namespace,p.node_name) for p in pubs]);return 2
        try:
            tr=tf.lookup_transform('rescue_ugv/chassis','rescue_ugv/chassis/lidar',Time())
            if abs(tr.transform.translation.z-.12)>.001:
                print('LIDAR TF FAIL',tr.transform.translation.z);return 2
        except Exception as e:
            print('LIDAR TF FAIL',e);return 2
        gaps=[b[0]-a[0] for a,b in zip(samples,samples[1:])]
        print('LIDAR PASS: rays>=300; frame OK; z=0.12; samples=',len(samples),'max_wall_gap_s=',round(max(gaps),3),'nearest_m=',round(min(x[2] for x in samples),3),flush=True)
        if max(gaps)>=1.0:
            print('LIDAR FAIL: wall gap >= existing Watchdog 1s timeout. No motion test.');return 2
        # No movement if likely self-return or initial nearby obstruction. Does not change Watchdog threshold.
        if min(x[2] for x in samples)<.60:
            print('LIDAR FAIL: near return <0.60 m; inspect physical obstacle or self-reflection before moving');return 2
        motor=node.get_publishers_info_by_topic('/model/rescue_ugv/cmd_vel')
        if len(motor)!=1 or motor[0].node_name!='rescue_safety_watchdog_v2':
            print('MOTOR PUBLISHER FAIL',[(p.node_namespace,p.node_name) for p in motor]);return 2
        print('MOTOR PUBLISHER PASS: only Watchdog');return 0
    finally:
        node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': sys.exit(main())
