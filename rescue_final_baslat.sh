#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo 'HATA: /opt/ros/jazzy/setup.bash bulunamadi' >&2
  exit 2
fi
source /opt/ros/jazzy/setup.bash
if [[ -f "$ROOT/.venv_flir/bin/activate" ]]; then
  source "$ROOT/.venv_flir/bin/activate"
fi
set -u
if [[ ! -f "$ROOT/rescue_nav2_otonom_baslat.sh" ]]; then
  echo 'HATA: Mevcut rescue_nav2_otonom_baslat.sh dosyasi bulunamadi' >&2
  exit 2
fi
if [[ ! -f "$ROOT/rescue_final_integration/victim_detector.py" ]]; then
  echo 'HATA: Arzu algilayicisi bulunamadi' >&2
  exit 2
fi
if [[ "$(pgrep -fc '^gz sim server$' || true)" != '1' ]]; then
  echo 'HATA: Tam olarak 1 Gazebo sunucusu calismali' >&2
  exit 2
fi
if pgrep -af '(^|/)(rescue_insan_arama|victim_detector|rescue_nav2_otonom_arama)\.py' >/dev/null; then
  echo 'HATA: Baska bir otonom arama veya YOLO algilayicisi calisiyor' >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo 'HATA: flock komutu bulunamadi' >&2
  exit 2
fi
exec 9>"$ROOT/.rescue_final_integration.lock"
if ! flock -n 9; then
  echo 'HATA: Zaten bir rescue_final_baslat.sh oturumu calisiyor' >&2
  exit 2
fi
export PYTHONUNBUFFERED=1
exec python3 -u "$ROOT/rescue_final_integration/final_supervisor.py" "$@"
