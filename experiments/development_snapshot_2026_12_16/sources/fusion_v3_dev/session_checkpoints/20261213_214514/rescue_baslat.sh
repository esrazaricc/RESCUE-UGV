#!/usr/bin/env bash
# SEVDE | Rescue-UGV simulasyonunu tek komutla baslatir.
# Robot hareketi BASLATILMAZ; motor hattina bu betikten komut gonderilmez.
set -Eeuo pipefail
BASE="$(cd "$(dirname "$0")" && pwd)"

usage(){
  echo "Kullanim: ./rescue_baslat.sh [--restore-map|--restore-last-pose|--collision-test|--collision-near-test]" >&2
}

# 1) Parametreler, hicbir surec acilmadan once denetlenir.
MODE=normal
if (( $# > 1 )); then usage; exit 2; fi
case "${1:-}" in
  "")                    MODE=normal ;;
  --restore-map)         MODE=restore_map ;;
  --restore-last-pose)   MODE=restore_last_pose ;;
  --collision-test)      MODE=collision_test ;;
  --collision-near-test) MODE=collision_near_test ;;
  -h|--help)             usage; exit 0 ;;
  *)                     echo "Bilinmeyen parametre: $1" >&2; usage; exit 2 ;;
esac
if [[ "$MODE" == restore_last_pose || "$MODE" == collision_* ]] && [[ -n "${RESCUE_WORLD_FILE:-}" ]]; then
  echo "HATA: Bu modda RESCUE_WORLD_FILE kullanmayin" >&2
  exit 2
fi

source "$BASE/session_lib.sh"
# Baslatma ve durdurma ayni kilidi kullanir; ikisi ayni anda calisamaz.
exec 9>"$RUN/lock"
flock -n 9 || { echo 'Baska bir baslatma/durdurma islemi var'; exit 2; }
require_root || exit 2
ros_env

# 2) Temiz baslangic: calisan/yetim oturum varsa hicbir dosyaya dokunmadan dur.
for f in "$RUN"/*.pid; do
  [[ -f "$f" ]] || continue
  case "$(stage_state "$f")" in
    CALISIYOR) echo "DURDU: Zaten calisan oturum: $f (./rescue_durdur.sh)"; exit 2 ;;
    YETIM)     echo "DURDU: Onceki oturumdan kalan alt surecler var: $f (./rescue_durdur.sh)"; exit 2 ;;
  esac
  rm -f "$f" # yeniden baslatma sonrasi eski PID
done

case "$MODE" in
  collision_near_test) WORLD="$BASE/scenarios/collision_near_test/worlds/rescue_collision_near_test.sdf" ;;
  collision_test)      WORLD="$BASE/scenarios/collision_test/worlds/rescue_collision_test.sdf" ;;
  restore_last_pose)
    python3 "$BASE/scripts/restore_prepare.py"
    WORLD="$BASE/scenarios/auto_restore/worlds/rescue_auto_restore.sdf" ;;
esac
[[ -f "$WORLD" ]] || { echo "Dunya bulunamadi: $WORLD"; exit 2; }
if [[ "$MODE" == collision_* ]]; then
  python3 "$BASE/scripts/prepare_scenario_links.py" "$WORLD" "$ROOT"
  # SLAM ayari son eksiksiz snapshot'tan bu bilgisayarin yollariyla yeniden uretilir.
  python3 "$BASE/scripts/restore_prepare.py" >/dev/null
fi
for f in "$ROOT/scripts/safety_watchdog_v2.py" "$ROOT/rescue_nav2_jazzy_integration/launch/rescue_nav2_low_lidar_rpp.launch.py" "$ROOT/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py"; do
  [[ -f "$f" ]] || { echo "Eksik dosya: $f"; exit 2; }
done

# 2b) Eski Gazebo server kaydi ve ROS grafigi
rm -f "$RUN/gz_server.pid"
# ROS daemon onbellegi eski dugumleri gosterebilir; yeniden kurulmasi zararsizdir.
ros2 daemon stop >/dev/null 2>&1 || true
fail_if_external

ROLLED_BACK=0
rollback(){
  trap - ERR INT TERM
  # Cleanup must not be interrupted by a secondary command failure.
  set +e
  set +u
  (( ROLLED_BACK )) && exit 1
  ROLLED_BACK=1
  msg 'BASLATMA HATASI, oturuma ait islemler kapatiliyor'
  stop_stages
  remaining="$(leftover_procs)"
  if [[ -n "$remaining" ]]; then
    msg 'UYARI: Geri alma sonrasi kalan surecler; rescue_durdur.sh ile denetleyin'
    printf '%s\n' "$remaining" | tee -a "$LOG/session.log"
  else
    msg 'BASLATMA_GERI_ALINDI: geride surec yok'
  fi
  exit 1
}
trap rollback ERR INT TERM

msg "OTURUM BASLADI mod=$MODE (motor komutu gonderilmez)"
msg "BOOT_ID=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo bilinmiyor) ACILIS=$(uptime -s 2>/dev/null || echo bilinmiyor)"

# 3) Gazebo
msg "GRAFIK: $(gpu_desc) | ARAYUZ: $([[ "$RESCUE_GUI" == 0 ]] && echo kapali || echo acik)"
start_gazebo "$WORLD"
wait_gz || { msg 'HATA: Gazebo sensorleri hazir degil'; false; }
track_gz_server
start_gui
[[ "$RESCUE_GUI" == 0 ]] && msg "Gazebo arayuzsuz. Arayuz icin baska terminalde: gz sim -g"
WORLD_NAME="$(python3 -c 'import xml.etree.ElementTree as E,sys;print(E.parse(sys.argv[1]).getroot().find("world").get("name"))' "$WORLD")"
CLOCK="/world/$WORLD_NAME/clock"
if ! timeout 5 gz topic -l | grep -Fxq "$CLOCK"; then CLOCK='/clock'; fi
msg "CLOCK=$CLOCK"

# 4) Gazebo-ROS: split critical channels into independently tracked processes.
BRIDGE_BIN=/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge
[[ -x "$BRIDGE_BIN" ]] || { msg "HATA: parameter_bridge bulunamadi"; false; }
launch_stage bridge "$BRIDGE_BIN" \
  "${CLOCK}@rosgraph_msgs/msg/Clock[gz.msgs.Clock" \
  --ros-args -r __node:=rescue_bridge_clock -r "${CLOCK}:=/clock"
launch_stage bridge_scan "$BRIDGE_BIN" \
  '/rescue_ugv/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' \
  --ros-args -r __node:=rescue_bridge_scan
launch_stage bridge_odom "$BRIDGE_BIN" \
  '/model/rescue_ugv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry' \
  --ros-args -r __node:=rescue_bridge_odom
launch_stage bridge_rgb "$BRIDGE_BIN" \
  '/rescue_ugv/camera@sensor_msgs/msg/Image[gz.msgs.Image' \
  --ros-args -r __node:=rescue_bridge_rgb
launch_stage bridge_depth "$BRIDGE_BIN" \
  '/rescue_ugv/depth@sensor_msgs/msg/Image[gz.msgs.Image' \
  --ros-args -r __node:=rescue_bridge_depth
launch_stage bridge_thermal "$BRIDGE_BIN" \
  '/rescue_ugv/thermal@sensor_msgs/msg/Image[gz.msgs.Image' \
  --ros-args -r __node:=rescue_bridge_thermal

HEALTH_ARGS=()
AERIAL_TOPICS=(/aerial/rgb /aerial/depth /aerial/thermal)
if [[ "$MODE" == normal ]]; then
  aerial_ready=0
  for ((a=0; a<15; a++)); do
    gz_topics="$(timeout 5 gz topic -l 2>/dev/null || true)"
    if grep -Fxq /aerial/rgb <<< "$gz_topics" &&
       grep -Fxq /aerial/depth <<< "$gz_topics" &&
       grep -Fxq /aerial/thermal <<< "$gz_topics"; then
      aerial_ready=1; break
    fi
    [[ "${RESCUE_REQUIRE_AERIAL:-0}" == 1 ]] || break
    sleep 1
  done
  if (( aerial_ready )); then
    for sensor in rgb depth thermal; do
      launch_stage "bridge_aerial_$sensor" "$BRIDGE_BIN" \
        "/aerial/$sensor@sensor_msgs/msg/Image[gz.msgs.Image" \
        --ros-args -r "__node:=rescue_bridge_aerial_$sensor"
    done
    HEALTH_ARGS+=(--aerial)
  elif [[ "${RESCUE_REQUIRE_AERIAL:-0}" == 1 ]]; then
    msg "HATA: IHA sensor konulari eksik"; false
  else
    msg "BILGI: IHA konulari yok; UGV-only oturum"
  fi
fi

# Before opening the motor channel, require actual continuous sensor data.
msg "BRIDGE AKIS TESTI (motor koprusu henuz kapali)"
if ! python3 -u "$BASE/scripts/rescue_bridge_health.py" --seconds 25 "${HEALTH_ARGS[@]}" >"$LOG/bridge_health_preflight.json" 2>"$LOG/bridge_health_preflight.err"; then
  msg "HATA: Bridge akisi basarisiz: logs/bridge_health_preflight.json ve .err"
  false
fi
msg "BRIDGE AKIS TESTI BASARILI"
launch_stage bridge_motor "$BRIDGE_BIN" \
  '/model/rescue_ugv/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' \
  --ros-args -r __node:=rescue_bridge_motor

# 4b) Kamera kalibrasyon bilgisi (ayri camera_info) ve kamera cerceveleri (statik TF)
launch_stage kamera python3 "$BASE/scripts/kamera_bilgisi.py" --dunya "$WORLD" --ros-args -p use_sim_time:=true
wait_ros /rescue_ugv/camera/camera_info || { msg "HATA: kamera camera_info yayini yok"; false; }
msg "HAZIR kamera camera_info + TF"

# 5) Watchdog (motor hattinin tek yayincisi)
launch_stage watchdog env RESCUE_SIM_BACKUP=1 python3 -u "$ROOT/scripts/safety_watchdog_v2.py" --run
wait_ros /model/rescue_ugv/cmd_vel || { msg 'Watchdog motor cikisi yok'; false; }

# 6) Nav2 + SLAM + Collision Monitor
case "$MODE" in
  collision_near_test) msg "YAKIN ENGEL TESTI: GUNCEL SLAM HARITASI"
    launch_stage nav2 ros2 launch "$BASE/scenarios/auto_restore/config/rescue_nav2_auto_restore.launch.py" ;;
  collision_test) msg "ENGEL TESTI: GUNCEL SLAM HARITASI"
    launch_stage nav2 ros2 launch "$BASE/scenarios/auto_restore/config/rescue_nav2_auto_restore.launch.py" ;;
  restore_last_pose) msg "SON SLAM KONUMUNDAN BASLATILIYOR"
    launch_stage nav2 ros2 launch "$BASE/scenarios/auto_restore/config/rescue_nav2_auto_restore.launch.py" ;;
  restore_map) msg "KAYITLI SLAM HARITASIYLA BASLATILIYOR"
    launch_stage nav2 ros2 launch "$BASE/restore/rescue_nav2_restore.launch.py" ;;
  normal)
    launch_stage nav2 ros2 launch "$ROOT/rescue_nav2_jazzy_integration/launch/rescue_nav2_low_lidar_rpp.launch.py" ;;
esac
for node in "${LIFECYCLE_NODES[@]}"; do
  ready=0
  for ((i=0;i<35;i++)); do
    valid_stage "$RUN/nav2.pid" || { msg 'HATA: SLAM/Nav2 launch sonlandi; logs/nav2.log dosyasini inceleyin'; false; }
    if timeout 5 ros2 lifecycle get "$node" 2>/dev/null | grep -Fxq 'active [3]'; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { msg "HATA: lifecycle active degil: $node"; false; }
  msg "ACTIVE $node"
done
wait_ros /tf || { msg 'HATA: /tf yok'; false; }
wait_ros /map || { msg 'HATA: /map yok'; false; }
wait_tf_chain || false
# Yalnizca kontrol modu; hareket istegi yayinlanmaz.
if ! timeout 25 python3 "$ROOT/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py" --mode check > "$LOG/bridge_check.log" 2>&1; then
  msg 'UYARI: Nav2 Watchdog kontrolu sonucunu inceleyin: logs/bridge_check.log'
fi
unique_check || false

# 7) Nav2 -> Collision Monitor -> Watchdog guvenlik koprusu
msg "GUVENLIK KOPRUSU BASLATILIYOR"
launch_stage gate env RESCUE_SIM_BACKUP=1 python3 -u \
  "$ROOT/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py" \
  --mode bridge --execute-sim
gate_ready=0
for ((i=0; i<20; i++)); do
  valid_stage "$RUN/gate.pid" || { msg "HATA: Guvenlik koprusu durdu"; false; }
  graph="$(timeout 5 ros2 topic info /rescue_ugv/cmd_vel_request -v 2>/dev/null || true)"
  cmd_graph="$(timeout 5 ros2 topic info /cmd_vel -v 2>/dev/null || true)"
  if grep -Fq 'Publisher count: 1' <<< "$graph" &&
     grep -Fq 'Subscription count: 1' <<< "$graph" &&
     grep -Fq 'Node name: rescue_nav2_watchdog_bridge' <<< "$graph" &&
     grep -Fq 'Node name: rescue_safety_watchdog_v2' <<< "$graph" &&
     grep -Fq 'Publisher count: 1' <<< "$cmd_graph" &&
     grep -Fq 'Node name: collision_monitor' <<< "$cmd_graph"; then
    gate_ready=1; break
  fi
  sleep 1
done
[[ "$gate_ready" == 1 ]] || { msg "HATA: Guvenlik koprusu ROS baglantisi dogrulanamadi"; false; }
msg "GUVENLIK KOPRUSU HAZIR"
unique_check || false

trap - ERR INT TERM
msg 'OTURUM HAZIR. Robot hareketi BASLATILMADI. ./rescue_durum.sh ile denetle.'
