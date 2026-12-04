#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

#include <cmath>
#include <limits>
#include <functional>

class LidarObserver : public rclcpp::Node
{
public:
    LidarObserver() : Node("rescue_lidar_observer")
    {
        subscription_ =
            this->create_subscription<
                sensor_msgs::msg::LaserScan>(
                "/rescue_ugv/scan",
                rclcpp::SensorDataQoS(),
                std::bind(
                    &LidarObserver::scanCallback,
                    this,
                    std::placeholders::_1
                )
            );

        RCLCPP_INFO(
            this->get_logger(),
            "Rescue-UGV C++ LiDAR dugumu baslatildi."
        );

        RCLCPP_INFO(
            this->get_logger(),
            "LiDAR verileri bekleniyor..."
        );
    }

private:
    void scanCallback(
        const sensor_msgs::msg::LaserScan::SharedPtr msg)
    {
        double min_distance =
            std::numeric_limits<double>::infinity();

        int valid_count = 0;

        constexpr double front_angle = 0.523599;
        constexpr double danger_distance = 0.8;

        for (size_t i = 0; i < msg->ranges.size(); ++i)
        {
            double angle =
                msg->angle_min +
                i * msg->angle_increment;

            // On bolge: -30 ile +30 derece
            double normalized =
                std::atan2(std::sin(angle), std::cos(angle));

            if (std::abs(normalized) > front_angle)
                continue;

            double distance = msg->ranges[i];

            if (!std::isfinite(distance))
                continue;

            if (distance < msg->range_min ||
                distance > msg->range_max)
                continue;

            ++valid_count;

            if (distance < min_distance)
                min_distance = distance;
        }

        if (valid_count == 0)
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                2000,
                "Gecerli on LiDAR olcumu yok!"
            );
            return;
        }

        if (min_distance < danger_distance)
        {
            RCLCPP_WARN_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                2000,
                "ENGEL UYARISI! Mesafe: %.2f m",
                min_distance
            );
        }
        else
        {
            RCLCPP_INFO_THROTTLE(
                this->get_logger(),
                *this->get_clock(),
                2000,
                "On alan izleniyor. Mesafe: %.2f m",
                min_distance
            );
        }
    }

    rclcpp::Subscription<
        sensor_msgs::msg::LaserScan
    >::SharedPtr subscription_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(
        std::make_shared<LidarObserver>()
    );
    rclcpp::shutdown();
    return 0;
}
