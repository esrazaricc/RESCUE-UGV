#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
set +u
source /opt/ros/jazzy/setup.bash
if [[ -f "$ROOT/.venv_flir/bin/activate" ]]; then source "$ROOT/.venv_flir/bin/activate"; fi
set -u
if [[ ! -f rescue_final_baslat.sh || ! -f rescue_final_integration/victim_detector_live.py || ! -f rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py ]]; then
    echo 'HATA: Önce mevcut v3 entegrasyon ve ana RescueUGV dosyalari gerekli' >&2
    exit 2
fi
if [[ "$(pgrep -fc '^gz sim server$' || true)" != '1' ]]; then
    echo 'HATA: Tek Gazebo sunucusu bulunmadi' >&2
    exit 2
fi
if pgrep -af '[p]ython3 .*rescue_final_integration/(final_supervisor|victim_approach)\.py' >/dev/null; then
    echo 'HATA: Baska bir final arama veya yaklasma sureci calisiyor' >&2
    exit 2
fi
mkdir -p runs/rescue_vla_nav2/final_integration
PREV="$(find runs/rescue_vla_nav2/final_integration -name final_report.json -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
echo '=== ASAMA 1: VLA + NAV2 KESIF + ARZU YOLO ==='
set +e
bash "$ROOT/rescue_final_baslat.sh" "$@"
SEARCH_RC=$?
set -e
LATEST="$(find runs/rescue_vla_nav2/final_integration -name final_report.json -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
if [[ -z "$LATEST" || "$LATEST" == "$PREV" ]]; then
    echo 'DURDU: Bu calistirmaya ait yeni kesif raporu olusmadi' >&2
    exit 3
fi
python3 - "$LATEST" "$SEARCH_RC" <<'PY'
import json,sys
p=json.load(open(sys.argv[1],encoding='utf-8'))
rc=int(sys.argv[2]); res=p.get('result')
if rc!=0 or res not in ('VICTIM_CANDIDATE_STOP','DETECTED_BEFORE_MOTION') or not p.get('odometry_stopped_verified'):
    print('DURDU: Kesifte teyitli aday + dogrulanmis durus yok:',res,'cikis=',rc,flush=True)
    sys.exit(3)
if res=='VICTIM_CANDIDATE_STOP' and not p.get('nav2_cancel_confirmed'):
    print('DURDU: Nav2 iptalinin tamamlandigi dogrulanamadi',flush=True)
    sys.exit(3)
if p.get('odom_large_jumps',0) or p.get('errors'):
    print('DURDU: Konum veya sensor hatasi mevcut',p.get('errors'),flush=True)
    sys.exit(3)
print('KESIF_BASARILI: Aday algilandi ve robot durdu. Yakindan yeniden dogrulama basliyor',flush=True)
PY
if [[ "$?" != '0' ]]; then exit 3; fi
echo '=== ASAMA 2: KAMERA + LIDAR + NAV2 GORSEL YAKLASMA ==='
python3 -u "$ROOT/rescue_final_integration/victim_approach.py"
