#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/static_transform_broadcaster.h>

#include <functional>
#include <memory>

class RescueTFBroadcaster : public rclcpp::Node
{
public:
    RescueTFBroadcaster()
        : Node("rescue_tf_broadcaster")
    {
        tf_broadcaster_ =
            std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        static_broadcaster_ =
            std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

        geometry_msgs::msg::TransformStamped lidar_tf;

        lidar_tf.header.stamp = this->now();
        lidar_tf.header.frame_id = "rescue_ugv/chassis";
        lidar_tf.child_frame_id = "rescue_ugv/chassis/lidar";

        lidar_tf.transform.translation.x = 0.0;
        lidar_tf.transform.translation.y = 0.0;
        lidar_tf.transform.translation.z = 0.20;

        lidar_tf.transform.rotation.x = 0.0;
        lidar_tf.transform.rotation.y = 0.0;
        lidar_tf.transform.rotation.z = 0.0;
        lidar_tf.transform.rotation.w = 1.0;

        static_broadcaster_->sendTransform(lidar_tf);

        subscription_ =
            this->create_subscription<nav_msgs::msg::Odometry>(
                "/model/rescue_ugv/odometry",
                rclcpp::SensorDataQoS(),
                std::bind(
                    &RescueTFBroadcaster::odomCallback,
                    this,
                    std::placeholders::_1
                )
            );

        RCLCPP_INFO(
            get_logger(),
            "Rescue-UGV C++ TF dugumu baslatildi."
        );

        RCLCPP_INFO(
            get_logger(),
            "Sabit LiDAR TF: chassis -> lidar, z=0.20 m"
        );
    }

private:
    void odomCallback(
        const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        if (
            msg->header.frame_id != "rescue_ugv/odom" ||
            msg->child_frame_id != "rescue_ugv/chassis"
        )
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                2000,
                "Beklenmeyen odometri koordinat cercevesi."
            );
            return;
        }

        geometry_msgs::msg::TransformStamped tf;

        tf.header = msg->header;
        tf.child_frame_id = msg->child_frame_id;

        tf.transform.translation.x = msg->pose.pose.position.x;
        tf.transform.translation.y = msg->pose.pose.position.y;
        tf.transform.translation.z = msg->pose.pose.position.z;

        tf.transform.rotation = msg->pose.pose.orientation;

        tf_broadcaster_->sendTransform(tf);

        RCLCPP_INFO_THROTTLE(
            get_logger(),
            *get_clock(),
            2000,
            "Odometri TF yayinlaniyor: x=%.3f y=%.3f z=%.3f",
            tf.transform.translation.x,
            tf.transform.translation.y,
            tf.transform.translation.z
        );
    }

    std::unique_ptr<tf2_ros::TransformBroadcaster>
        tf_broadcaster_;

    std::unique_ptr<tf2_ros::StaticTransformBroadcaster>
        static_broadcaster_;

    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
        subscription_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<RescueTFBroadcaster>());
    rclcpp::shutdown();
    return 0;
}
