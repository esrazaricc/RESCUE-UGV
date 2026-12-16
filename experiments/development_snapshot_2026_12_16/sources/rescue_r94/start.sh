#!/bin/bash
set -eo pipefail
cd "$HOME/rescue_v4_live/Sevde_Simulasyon_Yonetimi_v4"
source /opt/ros/jazzy/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
nodes=$(ros2 node list)
if [ -n "$nodes" ] || pgrep -f '[g]z sim' >/dev/null;then
 echo 'Mevcut oturumu kontrol et. Yeni simülasyon başlatılmadı.'
 exit 1
fi
RESCUE_GUI=1 RESCUE_REQUIRE_AERIAL=1 RESCUE_PROJECT_ROOT="$HOME/rescue_ugv" \
RESCUE_WORLD_FILE="$HOME/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf" bash rescue_baslat.sh
