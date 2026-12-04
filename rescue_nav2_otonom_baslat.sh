#!/usr/bin/env bash
set -eo pipefail
cd "$HOME/rescue_ugv"
source /opt/ros/jazzy/setup.bash
if [ -f .venv_flir/bin/activate ]; then
  source .venv_flir/bin/activate
fi
set -u
BRIDGE="$PWD/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py"
MISSION="$PWD/rescue_nav2_otonom_arama.py"
LOG="/tmp/rescue_nav2_otonom_bridge.log"
if [ ! -f "$BRIDGE" ] || [ ! -f "$MISSION" ]; then
  echo "HATA: Nav2 bridge veya otonom arama dosyasi eksik"
  exit 1
fi
if ps -eo args= | grep -E '^python3 .*rescue_nav2_watchdog_bridge.py --mode bridge --execute-sim' | grep -q .; then
  echo "DURDU: Mevcut bir Nav2-Watchdog koprusu var. Once kendi terminalinden kapat."
  exit 2
fi
echo "=== NAV2 GUVENLIK VE SENSOR DENETIMI ==="
CHECK="$(python3 "$BRIDGE" --mode check 2>&1)"
printf '%s\n' "$CHECK"
if ! grep -q 'Sonuc: BAGLANTI_UYGUN' <<< "$CHECK"; then
  echo "DURDU: Nav2, ROS bridge veya Watchdog uygun degil"
  exit 2
fi
BRIDGE_PID=""
cleanup() {
  if [ -n "$BRIDGE_PID" ] && kill -0 "$BRIDGE_PID" 2>/dev/null; then
    kill -INT "$BRIDGE_PID" 2>/dev/null || true
    sleep 1
    if kill -0 "$BRIDGE_PID" 2>/dev/null; then
      kill -TERM "$BRIDGE_PID" 2>/dev/null || true
    fi
    wait "$BRIDGE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
python3 -u "$BRIDGE" --mode bridge --execute-sim > "$LOG" 2>&1 &
BRIDGE_PID="$!"
READY=0
for i in {1..30}; do
  if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
    break
  fi
  if grep -q 'NAV2_KOMUT_BEKLENIYOR' "$LOG" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.5
done
if [ "$READY" -ne 1 ]; then
  echo "DURDU: Watchdog bridge hazir olmadi"
  tail -n 30 "$LOG"
  exit 2
fi
echo "=== VLA + NAV2 OTONOM KESIF BASLIYOR ==="
python3 -u "$MISSION" --execute-sim "$@"
