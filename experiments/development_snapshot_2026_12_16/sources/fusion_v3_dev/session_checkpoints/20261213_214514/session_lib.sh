#!/usr/bin/env bash
set -Eeuo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$BASE/.run"
LOG="$BASE/logs"
mkdir -p "$RUN" "$LOG"
WORLD_REL="sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf"

# Rescue-UGV proje koku (bilgisayara ozel yol pakete yazilmaz):
#   1) RESCUE_PROJECT_ROOT ortam degiskeni
#   2) ayarlar.env icindeki RESCUE_PROJECT_ROOT satiri
#   3) Ev dizininde otomatik arama (tek sonuc bulunursa ayarlar.env'ye yazilir)
is_project_root(){
  [[ -f "$1/$WORLD_REL" && -f "$1/scripts/safety_watchdog_v2.py" && -d "$1/rescue_nav2_jazzy_integration" ]]
}
resolve_root(){
  local r="${RESCUE_PROJECT_ROOT:-}" cfg="$BASE/ayarlar.env" f
  local -a found=()
  if [[ -z "$r" && -f "$cfg" ]]; then
    r="$(sed -n 's/^[[:space:]]*RESCUE_PROJECT_ROOT=//p' "$cfg" | tail -1 | tr -d "\"'" )"
    r="${r/#\~/$HOME}"
  fi
  if [[ -n "$r" ]]; then echo "$r"; return 0; fi
  while IFS= read -r f; do
    f="${f%/$WORLD_REL}"
    is_project_root "$f" && found+=("$f")
  done < <(find "$HOME" -maxdepth 7 -type f -path "*/$WORLD_REL" 2>/dev/null)
  if (( ${#found[@]} == 1 )); then
    # Yalnizca RESCUE_PROJECT_ROOT satiri guncellenir; diger ayarlar korunur.
    if [[ -f "$cfg" ]] && grep -q '^[[:space:]]*RESCUE_PROJECT_ROOT=' "$cfg"; then
      local tmp="$cfg.tmp.$$"
      awk -v v="${found[0]}" '/^[[:space:]]*RESCUE_PROJECT_ROOT=/{print "RESCUE_PROJECT_ROOT=" v; next} {print}' "$cfg" > "$tmp" && mv "$tmp" "$cfg"
    else
      printf 'RESCUE_PROJECT_ROOT=%s\n' "${found[0]}" >> "$cfg"
    fi
    echo "${found[0]}"
  fi
}
ROOT="$(resolve_root)"
export RESCUE_PROJECT_ROOT="$ROOT"
# Gazebo arayuzu: 1 = acik (varsayilan), 0 = yalnizca sunucu (sensorler ayni, daha az yuk).
# Sunucu modunda arayuzu sonradan acmak icin: gz sim -g
if [[ -z "${RESCUE_GUI:-}" && -f "$BASE/ayarlar.env" ]]; then
  RESCUE_GUI="$(sed -n 's/^[[:space:]]*RESCUE_GUI=//p' "$BASE/ayarlar.env" | tail -1 | tr -d "\"' ")"
fi
RESCUE_GUI="${RESCUE_GUI:-1}"

# Ekran karti (WSL D3D12): RESCUE_GPU=auto (varsayilan) | 1 | 0
#   auto: /dev/dxg varsa (WSL ekran karti erisimi) Gazebo sensor cizimi ekran kartinda yapilir.
#   Olculen: RTF 0,45 -> 0,98; sensor goruntuleri yazilimsal cizimle ayni (results/ ve README).
cfg_get(){ [[ -f "$BASE/ayarlar.env" ]] && sed -n "s/^[[:space:]]*$1=//p" "$BASE/ayarlar.env" | tail -1 | tr -d "\"' " || true; }
RESCUE_GPU="${RESCUE_GPU:-$(cfg_get RESCUE_GPU)}"; RESCUE_GPU="${RESCUE_GPU:-auto}"
RESCUE_GPU_ADAPTER="${RESCUE_GPU_ADAPTER:-$(cfg_get RESCUE_GPU_ADAPTER)}"
GPU_ACTIVE=0
if [[ "$RESCUE_GPU" == 1 || ( "$RESCUE_GPU" == auto && -e /dev/dxg ) ]]; then
  export GALLIUM_DRIVER="${GALLIUM_DRIVER:-d3d12}"
  if [[ -z "${MESA_D3D12_DEFAULT_ADAPTER_NAME:-}" ]]; then
    if [[ -z "$RESCUE_GPU_ADAPTER" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      RESCUE_GPU_ADAPTER=NVIDIA
    fi
    [[ -n "$RESCUE_GPU_ADAPTER" ]] && export MESA_D3D12_DEFAULT_ADAPTER_NAME="$RESCUE_GPU_ADAPTER"
  fi
  GPU_ACTIVE=1
fi
gpu_desc(){
  if (( GPU_ACTIVE )); then echo "ekran karti (GALLIUM_DRIVER=$GALLIUM_DRIVER${MESA_D3D12_DEFAULT_ADAPTER_NAME:+, $MESA_D3D12_DEFAULT_ADAPTER_NAME})"
  else echo "varsayilan OpenGL surucusu"; fi
}

# Gazebo'yu baslatir. Ekran karti etkinse ya da arayuz kapaliysa simulasyon yalnizca
# sunucu olarak acilir; arayuz istenirse start_gui ayri surec olarak acar.
start_gazebo(){
  local world="$1" gui="${2:-$RESCUE_GUI}"
  if (( GPU_ACTIVE )) || [[ "$gui" == 0 ]]; then
    launch_stage gazebo gz sim -s -r "$world"
  else
    launch_stage gazebo gz sim -r "$world"
  fi
}
# Ekran kartiyla birlesik "gz sim -r" arayuzu baslayamadi (olculdu). Arayuz bu yuzden
# ayri surec olarak ve varsayilan surucuyle acilir; sensorler ekran kartinda kalir.
# Arayuz acilamazsa simulasyon etkilenmez.
start_gui(){
  local gui="${1:-$RESCUE_GUI}"
  (( GPU_ACTIVE )) && [[ "$gui" != 0 ]] || return 0
  if launch_stage gui env -u GALLIUM_DRIVER -u MESA_D3D12_DEFAULT_ADAPTER_NAME gz sim -g; then
    msg "Gazebo arayuzu ayri surec olarak acildi"
  else
    msg "UYARI: Gazebo arayuzu acilamadi; simulasyon arayuzsuz devam ediyor (logs/gui.log)"
    rm -f "$RUN/gui.pid"
  fi
}
WORLD="${RESCUE_WORLD_FILE:-$ROOT/$WORLD_REL}"
require_root(){
  if [[ -z "$ROOT" ]] || ! is_project_root "$ROOT"; then
    echo "HATA: Rescue-UGV proje koku bulunamadi${ROOT:+: $ROOT}" >&2
    echo "  $BASE/ayarlar.env dosyasina su satiri yazin:" >&2
    echo "  RESCUE_PROJECT_ROOT=/tam/yol/RESCUE-UGV-main" >&2
    return 1
  fi
}
SENSOR_TOPICS=(/clock /rescue_ugv/camera /rescue_ugv/depth /rescue_ugv/thermal /rescue_ugv/scan /model/rescue_ugv/odometry)
LIFECYCLE_NODES=(/controller_server /planner_server /collision_monitor /velocity_smoother /slam_toolbox)
STAGES=(gazebo bridge bridge_scan bridge_odom bridge_rgb bridge_depth bridge_thermal bridge_motor kamera watchdog nav2 gate)
OPTIONAL_STAGES=(gui bridge_aerial_rgb bridge_aerial_depth bridge_aerial_thermal)
ros_env(){
  [[ -f /opt/ros/jazzy/setup.bash ]] || { echo 'ROS 2 Jazzy kurulu degil' >&2; return 1; }
  set +u; source /opt/ros/jazzy/setup.bash; set -u
}
msg(){ echo "$(date -Is) $*" | tee -a "$LOG/session.log"; }
# pid, process-group, kernel start time (PID reuse safeguard)
# Surec adi (comm) bosluk icerebilir; son ')' sonrasindan sayilir (alan 22 = 20.).
proc_stamp(){ [[ -r "/proc/$1/stat" ]] && sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | awk '{print $20}' || true; }
valid_stage(){
  local f="$1" pid pg stamp actual actual_pg actual_stamp
  [[ -f "$f" ]] || return 1
  read -r pid pg stamp < "$f" || return 1
  [[ "$pid" =~ ^[0-9]+$ && "$pg" =~ ^[0-9]+$ && "$stamp" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  # Zombi (Z) surec calisiyor sayilmaz.
  [[ "$(sed 's/^.*) //' "/proc/$pid/stat" 2>/dev/null | awk '{print $1}')" != Z ]] || return 1
  actual_pg="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
  actual_stamp="$(proc_stamp "$pid")"
  [[ "$actual_pg" == "$pg" && "$actual_stamp" == "$stamp" && "$pg" == "$pid" ]]
}
fail_if_external(){
  local x
  # Don't attach to existing uncontrolled ROS or Gazebo sessions.
  if pgrep -af '(^|/)(gz sim|parameter_bridge|safety_watchdog_v2.py|rescue_nav2_low_lidar_rpp.launch.py|rescue_nav2_watchdog_bridge.py)' | grep -v -E '(pgrep -af|grep -v)' >/dev/null; then
    echo 'DURDU: Mevcut Gazebo/ROS oturumu olabilir. Once kapatip yeniden deneyin.' >&2
    return 1
  fi
  for x in /controller_server /planner_server /slam_toolbox /collision_monitor /rescue_safety_watchdog_v2; do
    if timeout 7 ros2 node list 2>/dev/null | grep -Fxq "$x"; then
      echo "DURDU: Mevcut ROS dugumu: $x" >&2; return 1
    fi
  done
}
LAUNCHING_PID=""
LAUNCHING_STAMP=""
launch_stage(){
  local label="$1"; shift
  local f="$RUN/$label.pid" pid pg stamp i
  msg "BASLIYOR $label: $*"
  ( exec 9>&-; cd "$ROOT"; exec setsid "$@" ) >"$LOG/$label.log" 2>&1 &
  pid=$!
  LAUNCHING_PID="$pid"
  # PID dosyasi hemen yazilir: Ctrl+C bu noktada gelse bile surec sahipsiz kalmaz.
  for ((i=0; i<20; i++)); do
    stamp="$(proc_stamp "$pid")"; pg="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    [[ "$pg" == "$pid" && -n "$stamp" ]] && break
    sleep 0.05
  done
  LAUNCHING_STAMP="$stamp"
  [[ "$pg" == "$pid" && -n "$stamp" ]] || { msg "HATA $label surec grubu dogrulanamadi"; kill_launching; return 1; }
  printf '%s %s %s\n' "$pid" "$pg" "$stamp" >"$f"
  LAUNCHING_PID=""
  sleep 1
  valid_stage "$f" || { msg "HATA $label hemen durdu. $LOG/$label.log"; return 1; }
  msg "PID $label=$pid"
}
# PID dosyasi yazilamadan kesilen son baslatmayi kapatir.
kill_launching(){
  [[ -n "${LAUNCHING_PID:-}" ]] || return 0
  if [[ -n "${LAUNCHING_STAMP:-}" ]]; then
    [[ -n "$(group_members "$LAUNCHING_PID" "$LAUNCHING_STAMP")" ]] && kill -KILL -- "-$LAUNCHING_PID" 2>/dev/null
  else
    kill -KILL "$LAUNCHING_PID" 2>/dev/null
  fi
  LAUNCHING_PID=""
  return 0
}

# Track the Gazebo server created by this session.
track_gz_server(){
  local pid stamp start_stamp
  local -a servers=()
  mapfile -t servers < <(pgrep -f '^gz sim server$' || true)

  if (( ${#servers[@]} == 0 )); then
    # Yalnizca sunucu modunda (gz sim -s) sunucu ayri surec olarak acilmayabilir;
    # o durumda surec grubu kapatmasi yeterlidir.
    msg "Gazebo sunucusu ayri surec degil (sunucu modu); grup takibi kullanilacak"
    return 0
  fi
  if (( ${#servers[@]} != 1 )); then
    msg "HATA: Birden fazla Gazebo sunucusu var: ${servers[*]}"
    return 1
  fi

  pid="${servers[0]}"
  stamp="$(proc_stamp "$pid")"

  local gazebo_pid gazebo_pg
  read -r gazebo_pid gazebo_pg start_stamp < "$RUN/gazebo.pid"

  if [[ ! "$stamp" =~ ^[0-9]+$ ]] ||
     (( stamp < start_stamp )); then
    msg "HATA: Gazebo server oturuma ait degil"
    return 1
  fi

  printf '%s %s\n' "$pid" "$stamp" > "$RUN/gz_server.pid"
  msg "GAZEBO SERVER PID=$pid"
}

stop_gz_server(){
  local f="$RUN/gz_server.pid"
  local pid stamp current cmd

  [[ -f "$f" ]] || return 0
  read -r pid stamp < "$f"

  if [[ "$pid" =~ ^[0-9]+$ &&
        "$stamp" =~ ^[0-9]+$ ]]; then
    current="$(proc_stamp "$pid")"
    cmd="$(ps -o args= -p "$pid" 2>/dev/null || true)"

    if [[ "$current" == "$stamp" &&
          "$cmd" == "gz sim server" ]]; then
      msg "DURDURULUYOR Gazebo server PID=$pid"
      kill -TERM "$pid" 2>/dev/null || true

      for ((i=0;i<15;i++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
          break
        fi
        sleep 0.2
      done

      if [[ "$(proc_stamp "$pid")" == "$stamp" ]]; then
        kill -KILL "$pid" 2>/dev/null || true
      fi
    else
      msg "ZATEN KAPALI Gazebo server PID=$pid"
    fi
  fi

  rm -f "$f"
}

# Surec grubunun lideri olmese bile oturuma ait alt surecler yasiyor mu?
# Grup uyelerinin baslangic zamani, kaydedilen lider zamanindan once olamaz
# (PGID yeniden kullanimina karsi koruma).
group_members(){
  local pg="$1" stamp="$2" p s
  while read -r p; do
    [[ "$p" =~ ^[0-9]+$ ]] || continue
    s="$(proc_stamp "$p")"
    [[ "$s" =~ ^[0-9]+$ ]] && (( s >= stamp )) && echo "$p"
  done < <(ps -eo pid=,pgid= 2>/dev/null | awk -v g="$pg" '$2==g{print $1}')
}

stage_state(){
  # CALISIYOR | YETIM (lider yok, alt surecler var) | YOK
  local f="$1" pid pg stamp
  if valid_stage "$f"; then echo CALISIYOR; return; fi
  [[ -f "$f" ]] || { echo YOK; return; }
  read -r pid pg stamp < "$f" 2>/dev/null || { echo YOK; return; }
  [[ "$pg" =~ ^[0-9]+$ && "$stamp" =~ ^[0-9]+$ ]] || { echo YOK; return; }
  if [[ -n "$(group_members "$pg" "$stamp")" ]]; then echo YETIM; else echo YOK; fi
}

stop_one(){
  local name="$1" wait_s="${2:-5}" sig="${3:-TERM}" f pid pg stamp state i
  f="$RUN/$name.pid"
  [[ -f "$f" ]] || return 0
  state="$(stage_state "$f")"
  if [[ "$state" == YOK ]]; then
    msg "ZATEN KAPALI $name"
    rm -f "$f"; return 0
  fi
  read -r pid pg stamp < "$f"
  msg "DURDURULUYOR $name PID=$pid ($state)"
  kill -"$sig" -- "-$pg" 2>/dev/null || true
  for ((i=0; i<wait_s*5; i++)); do
    [[ -z "$(group_members "$pg" "$stamp")" ]] && break
    sleep 0.2
  done
  if [[ "$sig" != TERM && -n "$(group_members "$pg" "$stamp")" ]]; then
    kill -TERM -- "-$pg" 2>/dev/null || true
    for ((i=0; i<15; i++)); do [[ -z "$(group_members "$pg" "$stamp")" ]] && break; sleep 0.2; done
  fi
  if [[ -n "$(group_members "$pg" "$stamp")" ]]; then
    msg "ZORLA KAPATILIYOR $name"
    kill -KILL -- "-$pg" 2>/dev/null || true
    sleep 0.5
  fi
  rm -f "$f"
}

# Bu paketin baslattigi turden ROS/Gazebo surecleri hala var mi?
LEFTOVER_RE='gz sim|parameter_bridge|kamera_bilgisi\.py|safety_watchdog_v2\.py|rescue_nav2_watchdog_bridge\.py|rescue_odom_tf\.py|controller_server|planner_server|bt_navigator|behavior_server|smoother_server|velocity_smoother|collision_monitor|waypoint_follower|lifecycle_manager|slam_toolbox|rescue_lidar_static_tf'
leftover_procs(){
  pgrep -af -- "$LEFTOVER_RE" 2>/dev/null | grep -v -E "pgrep|rescue_(durdur|durum|baslat|test_dongusu)\.sh" || true
}

# Sirali kapatma: once komut ureten katmanlar (gate, Nav2) kapanir.
# Watchdog komut zaman asiminda (0,55 s) kendi sifir hiz cikisini verir;
# motor hattina bu betikten hicbir komut gonderilmez.
stop_stages(){
  kill_launching
  stop_one gate 5
  stop_one nav2 12
  if [[ "$(stage_state "$RUN/watchdog.pid")" != YOK ]]; then
    msg "Watchdog'un sifir hiz zaman asimi icin 1,5 s bekleniyor"
    sleep 1.5
  fi
  stop_one watchdog 5
  stop_one kamera 3
  local b
  for b in bridge_motor bridge_aerial_thermal bridge_aerial_depth bridge_aerial_rgb \
           bridge_thermal bridge_depth bridge_rgb bridge_odom bridge_scan bridge; do
    stop_one "$b" 5
  done
  stop_one gui 3 INT
  # Gazebo once Ctrl+C (INT) ile kapatilir: ekran karti surucusuyle TERM'de cokme goruldu.
  stop_one gazebo 8 INT
  stop_gz_server
  rm -f "$RUN"/*.pid
}

wait_tf_chain(){
  local attempt
  local outfile="$LOG/tf_check.log"

  for attempt in 1 2 3; do
    timeout 12s ros2 run tf2_ros tf2_echo \
      map rescue_ugv/chassis \
      --ros-args -p use_sim_time:=true \
      >"$outfile" 2>&1 || true

    if grep -Eq 'At time [1-9][0-9]*([.]|$)' "$outfile" &&
       grep -Fq 'Translation:' "$outfile" &&
       grep -Fq 'Rotation:' "$outfile"; then
      msg "TF HAZIR: map -> rescue_ugv/chassis"
      return 0
    fi

    msg "TF kontrolu bekleniyor ($attempt/3)"
    sleep 2
  done

  msg "HATA: map -> rescue_ugv/chassis TF baglantisi dogrulanamadi"
  return 1
}

tf_once(){
  local out
  out="$(timeout 12s ros2 run tf2_ros tf2_echo map rescue_ugv/chassis \
    --ros-args -p use_sim_time:=true 2>&1 || true)"
  grep -Eq 'At time [1-9][0-9]*([.]|$)' <<< "$out" && grep -Fq 'Translation:' <<< "$out"
}

# Topic'te yayinci olmasi yetmez: gercekten mesaj gelmeli.
wait_data(){
  local topic="$1" field="${2:-header}" t
  for ((t=0;t<6;t++)); do
    if timeout 10 ros2 topic echo --once --field "$field" "$topic" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  return 1
}
data_field(){
  [[ "$1" == /clock ]] && echo clock || echo header
}

wait_gz(){
  local t
  for ((t=0;t<80;t++)); do
    if timeout 4 gz topic -l 2>/dev/null | grep -Fxq '/rescue_ugv/scan'; then return 0; fi
    sleep 2
  done
  return 1
}
wait_ros(){
  local topic="$1" t n
  for ((t=0;t<60;t++)); do
    n="$(timeout 6 ros2 topic info "$topic" 2>/dev/null | awk '/Publisher count:/{print $3;exit}' || true)"
    [[ "$n" =~ ^[0-9]+$ ]] && (( n>0 )) && return 0
    sleep 2
  done
  return 1
}
unique_check(){
  local dup count
  dup="$(timeout 8 ros2 node list 2>/dev/null | sort | uniq -d || true)"
  [[ -z "$dup" ]] || { msg "HATA: tekrarlanan dugum: $dup"; return 1; }
  # Watchdog must be the sole publisher to the Gazebo motor bridge input.
  count="$(timeout 8 ros2 topic info /model/rescue_ugv/cmd_vel 2>/dev/null | awk '/Publisher count:/{print $3;exit}' || true)"
  [[ "$count" == 1 ]] || { msg "HATA: motor cikis yayinci sayisi $count (beklenen 1)"; return 1; }
}
