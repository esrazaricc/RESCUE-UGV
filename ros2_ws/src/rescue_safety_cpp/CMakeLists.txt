cmake_minimum_required(VERSION 3.8)
project(rescue_safety_cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(
  lidar_observer
  src/lidar_observer.cpp
)

ament_target_dependencies(
  lidar_observer
  rclcpp
  sensor_msgs
)

install(
  TARGETS lidar_observer
  DESTINATION lib/${PROJECT_NAME}
)


find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(
  odom_tf_broadcaster
  src/odom_tf_broadcaster.cpp
)

ament_target_dependencies(
  odom_tf_broadcaster
  rclcpp
  nav_msgs
  geometry_msgs
  tf2_ros
)

install(
  TARGETS odom_tf_broadcaster
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
