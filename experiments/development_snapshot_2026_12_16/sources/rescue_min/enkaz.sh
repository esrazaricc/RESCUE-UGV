#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export PATH="/usr/bin:$PATH" ROS_DOMAIN_ID=73 GZ_PARTITION=rescue_min_73 ROS_LOCALHOST_ONLY=1
export RESCUE_PROJECT_ROOT="${RESCUE_PROJECT_ROOT:-$HOME/rescue_ugv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RESCUE_SIM_BACKUP=1
root="$RESCUE_PROJECT_ROOT"
nav="$root/rescue_nav2_jazzy_integration"
mode=enkaz
case "${1:-plan}" in plan|--execute-sim) ;; *) exit 2;; esac
exec 9>"/tmp/rescue_min_73_$UID.lock"
flock -n 9 || { echo 'Room already running'; exit 1; }
d="$PWD/runs/$(date +%Y%m%d_%H%M%S)_$mode"
mkdir -p "$d"
echo "LOG=$d"
exec > >(tee "$d/start.log") 2>&1
src="${RESCUE_WORLD_FILE:-$root/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf}"
startup_summary(){
    local code=$?
    if [[ ! -s "$d/result.json" ]]; then
        for f in clock topics gz map lifecycle nav2 gate; do
            if [[ -s "$d/$f.log" ]]; then
                echo "===== $f.log ====="
                tail -18 "$d/$f.log" || true
            fi
        done
        printf '{"result":"STARTUP_OR_RUNTIME_INCOMPLETE","exit_code":%d,"remaining_m":null}\n' "$code" | tee "$d/result.json"
    fi
}
trap startup_summary EXIT
world=$(python3 enkaz.py "$src" "$d" prepare)
echo "WORLD=$world SDF=$src"
test -f "$root/scripts/safety_watchdog_v2.py"
test -f "$nav/scripts/rescue_nav2_watchdog_bridge.py"
pids=()
start(){
    local log="$1"; shift
    setsid "$@" >"$d/$log.log" 2>&1 9>&- &
    pids+=("$!")
}
finish(){
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null || true; done
    sleep 3
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    echo "LOG=$d"
}
trap 'startup_summary; finish' EXIT
trap 'exit 130' INT TERM
bridge=/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge
start gz gz sim -s -r "$src"
for i in {1..45}; do
    if timeout 4 gz topic -l | grep -Fx "/world/$world/clock"; then break; fi
    sleep 1
done
start clock "$bridge" --ros-args -r __node:=rescue_bridge_clock -p config_file:="$d/clock.yaml"
start topics "$bridge" '/rescue_ugv/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' '/model/rescue_ugv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry' '/rescue_ugv/depth@sensor_msgs/msg/Image[gz.msgs.Image' '/model/rescue_ugv/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist'
timeout -k 4 65 python3 -u ready.py sensors
start watchdog python3 -u "$root/scripts/safety_watchdog_v2.py" --run
start gui gz sim -g
start nav2 ros2 launch "$nav/launch/rescue_nav2_low_lidar_rpp.launch.py"
for i in {1..25}; do
    if timeout 6 ros2 lifecycle get /bt_navigator 2>/dev/null | grep '^active'; then break; fi
    sleep 1
done
start gate python3 -u "$nav/scripts/rescue_nav2_watchdog_bridge.py" --mode bridge --execute-sim
sleep 3
timeout -k 4 100 python3 -u ready.py map
rc=0
python3 -u enkaz.py "$src" "$d" "${1:-plan}" || rc=$?
echo "RESULTS=$d"
read -r -p "Gazebo kapatmak icin ENTER " </dev/tty || true
exit "$rc"
