#!/usr/bin/env bash
# RESCUE V10: VLA ile disaridan yonetilen, surekli calisan hava-kara kazazede arama sistemi. TEK KOMUT.
#
#   bash rescue_vla_baslat.sh                 # sistemi baslatir ve Ctrl+C'ye kadar calisir
#   bash rescue_vla_baslat.sh --test          # ayrica TEST komut oynaticisini calistirir, bitince kapanir
#
# Baslatilanlar (sirayla): Gazebo (Sahra enkaz dunyasi, sunucu) + ROS kopruleri + safety_watchdog_v2 + odom TF +
#   LiDAR TF + harita + AMCL + Nav2 + Nav2 hiz koprusu (Watchdog uzerinden) + algilama dugumu (V9.2, degismedi) +
#   canli panel [hepsi nav2_amcl_baslat.sh --sim]  ve
#   hava araci kesif dugumu, VLA sensor arayuzu, Sahra R18 baglantisi (--nav adapter: test bagdastiricisi),
#   VLA gorev yoneticisi.
# Secenekler:
#   --nav adapter|sahra  adapter (varsayilan): Sahra R18 konu sozlesmesini Nav2 ile uygulayan TEST bagdastiricisi.
#                        sahra: bagdastirici baslatilmaz; Sahra'nin r18_bridge.py'si ayni konulara baglanir.
#   --world F.sdf        [Sahra view03 test.sdf]   --reg F.json  World->Map registration [testte: TEST kimlik]
#   --panel-port N       [8765]   --session S   [vla]   --test   --test-args "..."
# AMCL lokalizasyonu V9.1 canli Nav2 testindeki gibi kabul edilmis sayilir (--map-validated).
# Kayitlar: $LOG (varsayilan reports/vla_canli/<zaman>). Durdurmak: Ctrl+C.
# Guvenlik: hiz zinciri Nav2 -> rescue_nav2_watchdog_bridge -> safety_watchdog_v2 (degismedi). VLA katmani hiz
# yayinlamaz, Watchdog/STOP kilitlerine dokunmaz; tum ciktilarda motion_authorized=false.
set -o pipefail
source /opt/ros/jazzy/setup.bash
R=$(cd "$(dirname "$0")" && pwd)
ROOT=${RESCUE_PROJECT_ROOT:-$HOME/rescue_ugv}
NAV=adapter; WORLD=$ROOT/sahra_view03_teslim/fixture/test.sdf; REG=""; PORT=8765; SESSION=vla; TEST=0; TARGS=""
while [[ $# -gt 0 ]]; do case "$1" in
  --nav) NAV=$2; shift 2;; --world) WORLD=$2; shift 2;; --reg) REG=$2; shift 2;; --panel-port) PORT=$2; shift 2;;
  --session) SESSION=$2; shift 2;; --test) TEST=1; shift;; --test-args) TARGS=$2; shift 2;;
  *) echo "bilinmeyen secenek $1"; exit 2;; esac; done
export LOG=${LOG:-$R/reports/vla_canli/$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG"; echo "LOG=$LOG"
W=$(grep -o '<world name="[^"]*"' "$WORLD" | head -1 | cut -d'"' -f2)
PY=$ROOT/.venv_runtime/bin/python; [[ -x $PY ]] || PY=python3
# Dunya dosyasi: yalniz yerel varlik yollari duzeltilir (sdf_local.py). Kazazede konumu hicbir dugumce okunmaz.
cp -- "$WORLD" "$LOG/world_local.sdf" > "$LOG/sdf_local.log" 2>&1 || { cat "$LOG/sdf_local.log"; exit 1; }
if [[ -z $REG ]]; then                 # Sahra dunyasinda tasarim geregi World = Map (TEST registration)
  REG=$LOG/registration_test.json
  cat > "$REG" <<EOF
{"world_from_map": {"xy_m": [0.0, 0.0], "yaw_deg": 0.0}, "registration_validated": true, "p90_nn_error_m": 0.05,
 "source": "sahra_view03_designed_world_equals_map_TEST"}
EOF
fi
pids=()
cleanup() { trap - INT TERM EXIT; echo "kapatiliyor"; for p in "${pids[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 4
            for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; done; sleep 2
            pkill -9 -f "gz sim -s -r $LOG" 2>/dev/null; echo "KAPANDI LOG=$LOG"; }
trap cleanup INT TERM EXIT
setsid bash "$R/nav2_amcl_baslat.sh" --sim "$LOG/world_local.sdf" --map "$HOME/R30_blt2p4ip/enkaz.yaml" --amcl "$HOME/R27_VLA/amcl.yaml" --nav2 "$HOME/rescue_ugv/rescue_nav2_jazzy_integration/config/rescue_nav2_params_rpp.yaml" --reg "$REG" --map-validated --panel-port "$PORT" > "$LOG/baslat.out" 2>&1 &
pids+=($!)
for i in $(seq 300); do grep -q "^HAZIR" "$LOG/baslat.out" && break; sleep 1; done
grep -q "^HAZIR" "$LOG/baslat.out" || { echo "YIGIN HAZIR DEGIL"; tail -5 "$LOG/baslat.out"; exit 1; }
B=$R/vla_bridge
setsid python3 -u "$B/aerial_explorer.py" --world "$W" > "$LOG/aerial.log" 2>&1 & pids+=($!)
setsid python3 -u "$B/vla_sensor_bridge.py" --ros-args -p use_sim_time:=true -p registration_json:="$REG" > "$LOG/sensor_bridge.log" 2>&1 & pids+=($!)
if [[ $NAV == adapter ]]; then
  setsid python3 -u "$B/r18_nav2_adapter.py" > "$LOG/r18_adapter.log" 2>&1 & pids+=($!)
fi
setsid python3 -u "$B/vla_mission_manager.py" --log-dir "$LOG" --session "$SESSION" > "$LOG/mission.log" 2>&1 & pids+=($!)
for f in aerial.log:AERIAL_EXPLORER_READY sensor_bridge.log:VLA_SENSOR_BRIDGE_READY mission.log:VLA_MISSION_MANAGER_READY; do
  for i in $(seq 60); do grep -q "${f#*:}" "$LOG/${f%%:*}" && break; sleep 1; done
done
[[ $NAV == adapter ]] && for i in $(seq 60); do grep -q R18_TEST_ADAPTER_READY "$LOG/r18_adapter.log" && break; sleep 1; done
echo "SISTEM_HAZIR nav=$NAV panel=http://127.0.0.1:$PORT/live.html"
echo "  karar  : /rescue/vla/decision   (ornek: python3 $B/vla_send.py $B/test_komutlari/01_explore.json)"
echo "  cikis  : /rescue/vla/victims /rescue/vla/mission_status /rescue/vla/events /rescue/vla/reports /rescue/vla/sensor_sync"
if [[ $TEST == 1 ]]; then
  python3 -u "$B/vla_test_player.py" --out "$LOG" $TARGS 2>&1 | tee "$LOG/test_player.log"
  exit 0
fi
wait
