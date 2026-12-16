#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export PATH="/usr/bin:$PATH" ROS_DOMAIN_ID=73 GZ_PARTITION=rescue_min_73 ROS_LOCALHOST_ONLY=1
export RESCUE_PROJECT_ROOT="${RESCUE_PROJECT_ROOT:-$HOME/rescue_ugv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RESCUE_SIM_BACKUP=1
root="$RESCUE_PROJECT_ROOT"
nav="$root/rescue_nav2_jazzy_integration"
mode=adaptive03
case "${1:-plan}" in plan|--execute-sim) ;; *) echo "plan | --execute-sim"; exit 2;; esac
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
python3 -u prepare.py "$src" "$d"
src="$d/test.sdf"
world=$(python3 enkaz.py "$src" "$d" prepare)
echo "WORLD=$world SDF=$src"
read -r X Y YAW < "$d/origin.txt"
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
start images "$bridge" '/rescue_ugv/camera@sensor_msgs/msg/Image[gz.msgs.Image' '/rescue_ugv/thermal@sensor_msgs/msg/Image[gz.msgs.Image'
start watchdog python3 -u "$root/scripts/safety_watchdog_v2.py" --run
start gui gz sim -g
    test -f "$nav/config/rescue_nav2_params_rpp.yaml"
    start odom python3 -u "$nav/scripts/rescue_odom_tf.py"
    start map_tf ros2 run tf2_ros static_transform_publisher --x "$X" --y "$Y" --yaw "$YAW" --frame-id map --child-frame-id rescue_ugv/odom --ros-args -r __node:=room_origin
    start lidar_tf ros2 run tf2_ros static_transform_publisher --frame-id rescue_ugv/chassis --child-frame-id rescue_ugv/chassis/lidar --z 0.12 --ros-args -r __node:=room_lidar
    start map ros2 run nav2_map_server map_server --ros-args -p use_sim_time:=true -p yaml_filename:="$d/enkaz.yaml"
    start lifecycle ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=room_lifecycle -p use_sim_time:=true -p autostart:=true -p "node_names:=['map_server']"
    timeout -k 4 65 python3 -u ready.py map
    start nav2 ros2 launch "$nav/launch/rescue_navigation_launch.py" params_file:="$nav/config/rescue_nav2_params_rpp.yaml" use_sim_time:=true autostart:=true use_composition:=False log_level:=info
for i in {1..25}; do
    if timeout 6 ros2 lifecycle get /bt_navigator 2>/dev/null | grep '^active'; then break; fi
    sleep 1
done
python3 -u precision.py "$d"
start gate python3 -u "$nav/scripts/rescue_nav2_watchdog_bridge.py" --mode bridge --execute-sim
sleep 3
rc=0
start panel python3 -u panel.py "$d"
for i in {1..20}; do [[ -s "$d/panel.url" ]] && break; sleep .1; done
if [[ -s "$d/panel.url" ]]; then echo "CANLI PANEL $(cat "$d/panel.url")"; fi
if [[ -s "$d/panel.url" ]] && command -v powershell.exe >/dev/null; then
    url=$(cat "$d/panel.url")
    if [[ "$url" =~ ^http://127\.0\.0\.1:[0-9]+$ ]]; then timeout 6 powershell.exe -NoProfile -Command "Start-Process '$url'" || true; fi
fi
python3 -u run.py "$d" "$world" "${1:-plan}" || rc=$?
python3 - "$d" <<'PY'
from pathlib import Path
import zipfile,sys
d=Path(sys.argv[1]); out=Path("/mnt/c/Users/Esra/Downloads")
if out.is_dir():
    try:
        file=out/("KANIT_"+d.name+".zip")
        with zipfile.ZipFile(file,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for pattern in ("**/*.png","**/*.json","**/*.jsonl","**/*.npz","start.log","watchdog.log","nav2.log","images.log","gate.log"):
                for f in d.glob(pattern):z.write(f,f.relative_to(d))
        print("KANIT",file)
    except OSError as exc:print(exc)
PY
echo "RESULTS=$d"
read -r -p "Gazebo kapatmak icin ENTER " </dev/tty || true
exit "$rc"
