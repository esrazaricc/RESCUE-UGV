#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

ODOM_FRAME = 'rescue_ugv/odom'
BASE_FRAME = 'rescue_ugv/chassis'


class OdomTfRelay(Node):
    def __init__(self):
        super().__init__('rescue_nav2_odom_tf')
        self.tf = TransformBroadcaster(self)
        self.accepted = 0
        self.rejected = 0
        self.sub = self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odometry, 20)
        self.get_logger().info('Odometry -> TF: rescue_ugv/odom -> rescue_ugv/chassis')

    def on_odometry(self, msg):
        if msg.header.frame_id != ODOM_FRAME or msg.child_frame_id != BASE_FRAME:
            self.rejected += 1
            if self.rejected <= 3:
                self.get_logger().error(f'Beklenmeyen frame: {msg.header.frame_id} -> {msg.child_frame_id}')
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        vals = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in vals) or sum(v * v for v in (q.x, q.y, q.z, q.w)) < 0.5:
            self.get_logger().error('Gecersiz odometri pozisyonu / kuaterniyonu')
            return
        if not (msg.header.stamp.sec or msg.header.stamp.nanosec):
            self.get_logger().error('Odometri zaman damgasi sifir')
            return
        t = TransformStamped()
        t.header = msg.header
        t.child_frame_id = BASE_FRAME
        t.transform.translation.x = p.x
        t.transform.translation.y = p.y
        t.transform.translation.z = p.z
        t.transform.rotation = q
        self.tf.sendTransform(t)
        self.accepted += 1
        if self.accepted == 1:
            self.get_logger().info('Ilk odometri TF yayimlandi')


def main():
    rclpy.init()
    node = OdomTfRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
