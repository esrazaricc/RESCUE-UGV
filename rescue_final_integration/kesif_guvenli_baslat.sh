#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source /opt/ros/jazzy/setup.bash
if [[ -f "$ROOT/.venv_flir/bin/activate" ]]; then
  source "$ROOT/.venv_flir/bin/activate"
fi
set -u
CHECK="$ROOT/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py"
MISSION="$ROOT/rescue_nav2_otonom_arama.py"
if [[ ! -f "$CHECK" || ! -f "$MISSION" ]]; then
  echo 'BASLATMA_ENGELLENDI: mevcut VLA/Nav2 dosyalari bulunamadi' >&2
  exit 2
fi
if pgrep -af '^python3 .*rescue_nav2_watchdog_bridge\.py --mode bridge --execute-sim' >/dev/null; then
  echo 'BASLATMA_ENGELLENDI: baska bir komut koprusu calisiyor' >&2
  exit 2
fi
READY=0
for i in 1 2 3 4 5 6 7 8; do
  CHECK_OUTPUT="$(python3 "$CHECK" --mode check 2>&1 || true)"
  if grep -q 'Sonuc: BAGLANTI_UYGUN' <<< "$CHECK_OUTPUT"; then
    READY=1
    break
  fi
  echo "DDS_GUVENLIK_KONTROLU: $i/8 BAGLANTI_BEKLENIYOR"
  sleep 1
 done
if [[ "$READY" != '1' ]]; then
  printf '%s\n' "$CHECK_OUTPUT"
  echo 'BASLATMA_ENGELLENDI: sensor veya guvenlik baglantisi kurulamadı' >&2
  exit 2
fi
printf '%s\n' "$CHECK_OUTPUT"
LOG="/tmp/rescue_final_nav2_watchdog_bridge_$$.log"
BRIDGE_PID=''
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$BRIDGE_PID" ]] && kill -0 "$BRIDGE_PID" 2>/dev/null; then
    kill -INT "$BRIDGE_PID" 2>/dev/null || true
    for i in 1 2 3 4 5 6; do
      if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then break; fi
      sleep 0.5
    done
    if kill -0 "$BRIDGE_PID" 2>/dev/null; then
      kill -TERM "$BRIDGE_PID" 2>/dev/null || true
    fi
    wait "$BRIDGE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM
python3 -u "$CHECK" --mode bridge --execute-sim > "$LOG" 2>&1 &
BRIDGE_PID="$!"
READY=0
for i in {1..36}; do
  if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
    break
  fi
  if grep -q 'NAV2_KOMUT_BEKLENIYOR' "$LOG" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.5
done
if [[ "$READY" != '1' ]]; then
  echo 'BASLATMA_ENGELLENDI: hareket komut koprusu hazir degil' >&2
  tail -n 30 "$LOG" 2>/dev/null || true
  exit 2
fi
echo 'VLA_NAV2_KESIF_BASLIYOR | guvenlik=WATCHDOG+COLLISION_MONITOR'
python3 -u "$MISSION" --execute-sim "$@"
