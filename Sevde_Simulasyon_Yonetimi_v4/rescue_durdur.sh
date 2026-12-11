#!/usr/bin/env bash
# Bu oturumun baslattigi surecleri sirayla ve guvenle kapatir.
#   ./rescue_durdur.sh                   oturuma ait surecleri kapat
#   ./rescue_durdur.sh --kalanlari-kapat ayrica geride kalan Rescue/Nav2/Gazebo
#                                        sureclerini listeleyip kapat
set -Eeuo pipefail
BASE="$(cd "$(dirname "$0")" && pwd)"
CLEAN_LEFTOVERS=0
case "${1:-}" in
  "") ;;
  --kalanlari-kapat) CLEAN_LEFTOVERS=1 ;;
  *) echo "Kullanim: ./rescue_durdur.sh [--kalanlari-kapat]" >&2; exit 2 ;;
esac
source "$BASE/session_lib.sh"
# rescue_baslat.sh ile ayni kilit.
exec 9>"$RUN/lock"
flock -w 15 9 || {
  echo 'Kilit alinamadi: baslatma suruyor olabilir. Bitmesini bekleyin ya da baslatma terminalinde Ctrl+C yapin (oturum otomatik geri alinir).'
  exit 2
}
stop_stages
sleep 1
left="$(leftover_procs)"
if [[ -n "$left" && "$CLEAN_LEFTOVERS" == 1 ]]; then
  msg "GERIDE KALAN SURECLER KAPATILIYOR:"
  echo "$left" | tee -a "$LOG/session.log"
  awk '{print $1}' <<< "$left" | xargs -r kill -TERM 2>/dev/null || true
  sleep 3
  left2="$(leftover_procs)"
  [[ -z "$left2" ]] || awk '{print $1}' <<< "$left2" | xargs -r kill -KILL 2>/dev/null || true
  sleep 1
  left="$(leftover_procs)"
fi
if command -v ros2 >/dev/null 2>&1 || [[ -f /opt/ros/jazzy/setup.bash ]]; then
  ( set +u; source /opt/ros/jazzy/setup.bash 2>/dev/null; ros2 daemon stop >/dev/null 2>&1 ) || true
fi
if [[ -n "$left" ]]; then
  msg "UYARI: Geride kalan surecler var (oturuma ait olmayabilir):"
  echo "$left" | tee -a "$LOG/session.log"
  echo "Kapatmak icin: ./rescue_durdur.sh --kalanlari-kapat"
  exit 1
fi
msg 'OTURUM KAPANDI, GERIDE SUREC YOK'
