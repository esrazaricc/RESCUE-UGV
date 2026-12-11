#!/usr/bin/env bash
# Oturumun ve guvenlik hattinin durumunu gosterir. Hicbir sureci degistirmez.
# Cikis kodu: 0 = temel denetimler uygun / oturum kapali, 1 = eksik var
set -Eeuo pipefail
BASE="$(cd "$(dirname "$0")" && pwd)"
source "$BASE/session_lib.sh"
ros_env

active_count=0
for label in "${STAGES[@]}"; do
  [[ "$(stage_state "$RUN/$label.pid")" == YOK ]] || active_count=$((active_count + 1))
done

if (( active_count == 0 )); then
  echo "OTURUM KAPALI"
  echo "Gazebo, Bridge, Watchdog, Nav2 ve Guvenlik koprusu oturuma ait surecleri calismiyor."
  left="$(leftover_procs)"
  if [[ -n "$left" ]]; then
    echo "UYARI: Oturum disi / geride kalan surecler:"
    echo "$left"
    echo "Kapatmak icin: ./rescue_durdur.sh --kalanlari-kapat"
    exit 1
  fi
  echo "Geride kalan Rescue/Nav2/Gazebo sureci yok."
  exit 0
fi

ok=1
for label in "${STAGES[@]}"; do
  state="$(stage_state "$RUN/$label.pid")"
  case "$state" in
    CALISIYOR) echo "SUREC $label: CALISIYOR" ;;
    YETIM) echo "SUREC $label: YETIM (ana surec yok, alt surecler calisiyor)"; ok=0 ;;
    *) echo "SUREC $label: YOK"; ok=0 ;;
  esac
done
for topic in "${SENSOR_TOPICS[@]}" /tf /map; do
  count="$(timeout 6 ros2 topic info "$topic" 2>/dev/null | awk '/Publisher count:/{print $3;exit}' || true)"
  if [[ "$count" =~ ^[0-9]+$ ]] && ((count>0)); then
    if [[ "$topic" == /tf || "$topic" == /map ]]; then
      echo "TOPIC $topic: VAR ($count yayin)"
    elif timeout 10 ros2 topic echo --once --field "$(data_field "$topic")" "$topic" >/dev/null 2>&1; then
      echo "TOPIC $topic: VAR ($count yayin, veri geliyor)"
    else
      echo "TOPIC $topic: YAYINCI VAR AMA VERI YOK"; ok=0
    fi
  else
    echo "TOPIC $topic: EKSİK"; ok=0
  fi
done
for node in "${LIFECYCLE_NODES[@]}"; do
  state="$(timeout 6 ros2 lifecycle get "$node" 2>/dev/null || true)"
  [[ "$state" == *'active [3]'* ]] && echo "NODE $node: ACTIVE" || { echo "NODE $node: HAZIR DEGIL ($state)"; ok=0; }
done
if unique_check >/dev/null 2>&1; then
  echo 'MOTOR HATTI: TEK YAYINCI (Watchdog), TEKRARLANAN DUGUM YOK'
else
  echo 'MOTOR HATTI / DUGUMLER: TEKRAR VEYA EKSIK YAYINCI VAR (logs/session.log)'; unique_check || true; ok=0
fi
for t in /rescue_ugv/camera/camera_info /rescue_ugv/thermal/camera_info /rescue_ugv/depth/camera_info; do
  c="$(timeout 6 ros2 topic info "$t" 2>/dev/null | awk '/Publisher count:/{print $3;exit}' || true)"
  if [[ "$c" == 1 ]]; then echo "KAMERA BILGISI $t: VAR"; else echo "KAMERA BILGISI $t: EKSIK"; ok=0; fi
done
if [[ "$(stage_state "$RUN/gui.pid")" == CALISIYOR ]]; then echo "ARAYUZ: ACIK (ayri surec)"; else echo "ARAYUZ: KAPALI"; fi
echo "GRAFIK: $(gpu_desc)"
request_graph="$(timeout 6 ros2 topic info /rescue_ugv/cmd_vel_request 2>/dev/null || true)"
if grep -Fq 'Publisher count: 1' <<< "$request_graph" &&
   grep -Fq 'Subscription count: 1' <<< "$request_graph"; then
  echo 'GUVENLIK ISTEK HATTI: HAZIR (1 yayin, 1 abone)'
else
  echo 'GUVENLIK ISTEK HATTI: HAZIR DEGIL'; ok=0
fi
if tf_once; then
  echo 'TF: map -> rescue_ugv/chassis BAGLI'
else
  echo 'TF: map -> rescue_ugv/chassis DOGRULANAMADI'; ok=0
fi
if ((ok)); then echo 'OZET: TEMEL DENETIMLER UYGUN'; else echo 'OZET: EKSIK / INCELEME GEREKIYOR'; fi
exit $((1-ok))
