#!/usr/bin/env bash
# V9.1 ornek baslatma komutu (Esra V9.1 madde 6): HAZIR HARITA + AMCL + Nav2 + V9.1 algilama dugumu (+ canli panel).
#
# Gercek robot / hazir sistem (Gazebo ve kopruler zaten calisiyor):
#   bash nav2_amcl_baslat.sh --map /yol/harita.yaml --pose X Y YAW --reg /yol/registration.json
# Simulasyon (Sahra'nin enkaz dunyasi; Gazebo + kopruler + Watchdog bu betikten):
#   bash nav2_amcl_baslat.sh --sim
#
# Secenekler (hepsi istege bagli; varsayilanlar Sahra view03 teslimindeki hazir harita ve AMCL ayaridir):
#   --map F.yaml       hazir harita (nav2_map_server)      [~/rescue_ugv/sahra_view03_teslim/fixture/enkaz.yaml]
#   --amcl F.yaml      AMCL parametreleri                  [~/rescue_ugv/sahra_view03_teslim/config/amcl.yaml]
#   --nav2 F.yaml      Nav2 parametreleri                  [RESCUE-UGV_esra/rescue_nav2_jazzy_integration/config/rescue_nav2_params_rpp.yaml]
#   --pose X Y YAW     AMCL baslangic pozu (map)           [-12.77 -1.19 0.0]
#   --reg F.json       Esra'nin registration.json'u (World->Map). Dogrulanmamissa (registration_validated=false)
#                      R18 gorevi URETILMEZ (V9 kurali, degismedi).
#   --panel-port N     canli panel http://127.0.0.1:N/live.html  [8765]
#   --r18-topic T      otomatik R18 gorevlerinin tek tek yayinlanacagi konu (bos: yalniz /rescue/perception/r18_candidates)
#   --sim [WORLD.sdf]  Gazebo sunucusu + ROS kopruleri + Watchdog + Nav2 hiz koprusu de baslatilir
#                      [~/rescue_ugv/sahra_view03_teslim/fixture/test.sdf]
#   --no-nav2          yalniz harita + AMCL + algilama
#   --map-validated    AMCL lokalizasyonu ekipce kabul edildi (kara harita konumlari "reliable"); varsayilan: hayir
# Durdurmak: Ctrl+C (baslatilan surecler kapatilir). Kayitlar: $LOG klasoru.
# Hareket guvenligi: Nav2 /cmd_vel'i robota DOGRUDAN baglanmaz; yalniz --sim modunda Esra'nin Watchdog koprusu
# (rescue_nav2_watchdog_bridge.py --mode bridge) ve safety_watchdog_v2 uzerinden gecer. Algilama dugumu hareket komutu
# yayinlamaz (motion_authorized=false). Esikler degismedi.
set -eo pipefail
source /opt/ros/jazzy/setup.bash
ROOT=${RESCUE_PROJECT_ROOT:-$HOME/rescue_ugv}
R=$(cd "$(dirname "$0")" && pwd)
PY=${RESCUE_PY:-$ROOT/.venv_runtime/bin/python}
export PYTHONPATH=$PYTHONPATH:$ROOT/v7_kaynak/syspath:$R
MAP=$ROOT/sahra_view03_teslim/fixture/enkaz.yaml
AMCL=$ROOT/sahra_view03_teslim/config/amcl.yaml
NAVDIR=$ROOT/RESCUE-UGV_esra/rescue_nav2_jazzy_integration
[[ -d $NAVDIR ]] || NAVDIR=$ROOT/rescue_nav2_jazzy_integration
NAV2P=$NAVDIR/config/rescue_nav2_params_rpp.yaml
[[ -f $NAV2P ]] || NAV2P=$NAVDIR/config/rescue_nav2_params.yaml
MAPVAL=false; X=-12.77; Y=-1.19; YAW=0.0; REG=""; PORT=8765; R18T=""; SIM=""; WORLD=""; NAV2=1
while [[ $# -gt 0 ]]; do case "$1" in
  --map) MAP=$2; shift 2;; --amcl) AMCL=$2; shift 2;; --nav2) NAV2P=$2; shift 2;;
  --pose) X=$2; Y=$3; YAW=$4; shift 4;; --reg) REG=$2; shift 2;; --panel-port) PORT=$2; shift 2;;
  --r18-topic) R18T=$2; shift 2;; --no-nav2) NAV2=""; shift;; --map-validated) MAPVAL=true; shift;;
  --sim) SIM=1; if [[ -n "${2:-}" && "$2" != --* ]]; then WORLD=$2; shift; fi; shift;;
  *) echo "bilinmeyen secenek $1"; exit 2;; esac; done
WORLD=${WORLD:-$ROOT/sahra_view03_teslim/fixture/test.sdf}
for f in "$MAP" "$AMCL"; do [[ -f $f ]] || { echo "dosya yok: $f"; exit 1; }; done
LOG=${LOG:-$R/reports/nav2_baslat/$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG"; echo "LOG=$LOG"
pids=()
start(){ local n=$1; shift; setsid "$@" >"$LOG/$n.log" 2>&1 & pids+=("$!"); }
finish(){ trap - EXIT INT TERM; for p in "${pids[@]}"; do kill -INT -- "-$p" 2>/dev/null || true; done; sleep 3
          for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null || true; done; echo "LOG=$LOG"; }
trap finish EXIT; trap 'exit 130' INT TERM
BR=/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge
ensure_active(){   # yasam dongusu servis yaniti zaman asimina ugrarsa (ara sira) dugumu elle etkinlestir
  local node=$1
  for i in $(seq 20); do timeout 5 ros2 lifecycle get "$node" 2>/dev/null | grep -q '^active' && return 0; sleep 1; done
  echo "$node aktif degil; elle etkinlestiriliyor"
  timeout 10 ros2 lifecycle get "$node" 2>/dev/null | grep -q '^unconfigured' && timeout 20 ros2 lifecycle set "$node" configure
  timeout 20 ros2 lifecycle set "$node" activate
  for i in $(seq 15); do timeout 5 ros2 lifecycle get "$node" 2>/dev/null | grep -q '^active' && return 0; sleep 1; done
  echo "$node etkinlestirilemedi"; return 1
}

if [[ -n $SIM ]]; then
  W=$(grep -o '<world name="[^"]*"' "$WORLD" | head -1 | cut -d'"' -f2)
  start gz gz sim -s -r "$WORLD"
  for i in $(seq 60); do timeout 4 gz topic -l 2>/dev/null | grep -qx "/world/$W/clock" && break; sleep 1; done
  start clock $BR "/world/$W/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock" --ros-args -r "/world/$W/clock:=/clock" -r __node:=v91_clock
  start bridge $BR '/rescue_ugv/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' \
    '/model/rescue_ugv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry' '/model/rescue_ugv/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' \
    '/rescue_ugv/camera@sensor_msgs/msg/Image[gz.msgs.Image' '/rescue_ugv/thermal@sensor_msgs/msg/Image[gz.msgs.Image' \
    '/rescue_ugv/depth@sensor_msgs/msg/Image[gz.msgs.Image' '/aerial/rgb@sensor_msgs/msg/Image[gz.msgs.Image' \
    '/aerial/thermal@sensor_msgs/msg/Image[gz.msgs.Image' '/aerial/depth@sensor_msgs/msg/Image[gz.msgs.Image' \
    --ros-args -r __node:=v91_bridge
  start watchdog python3 -u "$ROOT/scripts/safety_watchdog_v2.py" --run
  start odomtf python3 -u "$NAVDIR/scripts/rescue_odom_tf.py"
  start lidartf ros2 run tf2_ros static_transform_publisher --frame-id rescue_ugv/chassis --child-frame-id rescue_ugv/chassis/lidar --z 0.12 --ros-args -r __node:=v91_lidar_tf -p use_sim_time:=true
  sleep 3
fi

start map ros2 run nav2_map_server map_server --ros-args -p use_sim_time:=true -p yaml_filename:="$MAP"
start map_lc ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=v91_map_lifecycle -p use_sim_time:=true -p autostart:=true -p "node_names:=['map_server']"
ensure_active /map_server
start amcl ros2 run nav2_amcl amcl --ros-args --params-file "$AMCL" -r scan:=/rescue_ugv/scan
start amcl_lc ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=v91_amcl_lifecycle -p use_sim_time:=true -p autostart:=true -p "node_names:=['amcl']"
ensure_active /amcl
QZ=$(python3 -c "import math;print(math.sin($YAW/2))"); QW=$(python3 -c "import math;print(math.cos($YAW/2))")
for k in 1 2 3; do
  ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: map}, pose: {pose: {position: {x: $X, y: $Y}, orientation: {z: $QZ, w: $QW}}, covariance: [0.0025,0,0,0,0,0, 0,0.0025,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.0076]}}" >/dev/null
  sleep 2; done
echo "AMCL baslangic pozu: $X $Y $YAW"

if [[ -n $NAV2 ]]; then
  start nav2 ros2 launch "$NAVDIR/launch/rescue_navigation_launch.py" params_file:="$NAV2P" use_sim_time:=true autostart:=true use_composition:=False log_level:=info
  for i in $(seq 150); do timeout 6 ros2 lifecycle get /bt_navigator 2>/dev/null | grep -q '^active' && break; sleep 1; done
  echo "Nav2: $(timeout 6 ros2 lifecycle get /bt_navigator 2>/dev/null || echo 'bt_navigator aktif degil')"
  [[ -n $SIM ]] && start gate python3 -u "$NAVDIR/scripts/rescue_nav2_watchdog_bridge.py" --mode bridge --execute-sim
fi

ARGS=(-p use_sim_time:=true -p ground_rgb:=/rescue_ugv/camera -p ground_thermal:=/rescue_ugv/thermal -p ground_depth:=/rescue_ugv/depth
      -p aerial_rgb:=/aerial/rgb -p aerial_thermal:=/aerial/thermal -p aerial_depth:=/aerial/depth
      -p odom_topic:=/model/rescue_ugv/odometry -p map_validated:=$MAPVAL -p panel_dir:="$LOG/panel" -p panel_port:=$PORT)
[[ -n $REG ]] && ARGS+=(-p registration_json:="$REG")
[[ -n $R18T ]] && ARGS+=(-p r18_task_topic:="$R18T")
start perception "$PY" -u "$R/live_node.py" --ros-args "${ARGS[@]}"
for i in $(seq 30); do grep -q "CANLI PANEL" "$LOG/perception.log" 2>/dev/null && break; sleep 1; done
grep -h "CANLI PANEL\|hazir" "$LOG/perception.log" || true
echo "HAZIR. Konular: /rescue/perception_v9 /rescue/perception/r18_candidates /rescue/perception/arrival_verification"
echo "Durdurmak icin Ctrl+C."
if [[ -n ${V91_NO_WAIT:-} ]]; then exit 0; fi
wait
