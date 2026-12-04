#!/usr/bin/env bash
cd "$HOME/rescue_ugv"
source /opt/ros/jazzy/setup.bash
set -euo pipefail
PROGRAM="$PWD/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py"
LOG="/tmp/rescue_nav2_watchdog_bridge_tek_komut.log"
if [ ! -f "$PROGRAM" ]; then
  echo "HATA: Bridge dosyasi yok: $PROGRAM"
  exit 1
fi
echo "=== HAREKETSIZ BAGLANTI DENETIMI ==="
CHECK_OUTPUT="$(python3 "$PROGRAM" --mode check 2>&1)"
printf '%s\n' "$CHECK_OUTPUT"
if ! grep -q 'Sonuc: BAGLANTI_UYGUN' <<< "$CHECK_OUTPUT"; then
  echo "DURDU: Nav2, sensorler veya Watchdog hazir degil. Eski bridge aciksa kendi terminalinde kapat."
  exit 1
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
trap cleanup EXIT
python3 -u "$PROGRAM" --mode bridge --execute-sim > "$LOG" 2>&1 &
BRIDGE_PID=$!
echo "Kopru basladi (PID $BRIDGE_PID). Guvenli baglanti bekleniyor."
READY=0
for i in {1..20}; do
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
  echo "Kopru hazir olmadi. Log:"
  tail -n 30 "$LOG"
  exit 1
fi
echo "=== ILK NAV2 HEDEFI: 0.8 METRE ==="
python3 "$PROGRAM" --mode goal --distance 0.8 --execute-sim
