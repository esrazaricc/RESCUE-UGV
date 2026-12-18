#!/usr/bin/env bash
# V10+real VLA; SIMULATION TEST ADAPTER ONLY. No hardware, no SSH.
set -eo pipefail
: "${R48_FIXTURE:?Set R48_FIXTURE to the generated scenario folder}"
if [[ ${1:-} != --execute-sim-test-adapter ]]; then echo 'Explicit simulation test adapter consent required'; exit 2; fi
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=83 ROS_LOCALHOST_ONLY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export RESCUE_SIM_BACKUP=0 RESCUE_SIM_ESCAPE_V64=0 RESCUE_SIM_ROUTE_V63=0
HERE=$(cd "$(dirname "$0")" && pwd)
D=/mnt/c/Users/Esra/Downloads
ROOT=$HOME/rescue_ugv
export RESCUE_PY=$ROOT/.venv_flir/bin/python
export PYTHONPATH="${PYTHONPATH:-}:$ROOT/v7_kaynak/syspath:/usr/lib/python3/dist-packages"
if pgrep -af '^gz sim '; then echo 'R46_CLOSE_PREVIOUS_GAZEBO_NORMALLY_FIRST'; exit 2; fi
if ss -ltn | grep -qE ':8765[[:space:]]'; then echo 'R46_PANEL_PORT_IN_USE'; exit 2; fi
/usr/bin/python3 "$HOME/R27_VLA/isolated_ros_check.py"
"$RESCUE_PY" -c 'import sys; from pathlib import Path; sys.path.insert(0,str(Path.home()/"R27_VLA")); import rclpy,onnxruntime; from gz.transport13 import Node; from gz.msgs10.image_pb2 import Image; from vla_runtime import Runtime; Runtime(); print("R46_LOCAL_MODEL_NATIVE_PASS")'
Z=$(find "$D" -maxdepth 1 -type f -name 'ARZU_V10_20261217*.zip' -print -quit)
test -n "$Z"
RUN=$(mktemp -d "$HOME/R46_RUN_XXXXXX")
/usr/bin/python3 "$HERE/prepare.py" "$Z" "$RUN"
V=$RUN/ARZU_V10_20261217/rescue_vla_v10
export GZ_PARTITION=$(basename "$RUN")
export R46_SESSION=$(basename "$RUN") R46_LEASE=$RUN/mission.lease LOG=$RUN/log
mkdir -p "$LOG"
launcher= gui= controller=
cleanup(){
    trap - INT TERM EXIT
    rm -f "$R46_LEASE"
    if [[ -n $controller ]]; then kill -INT "$controller" 2>/dev/null || true; wait "$controller" 2>/dev/null || true; fi
    if [[ -n $gui ]]; then kill -TERM "$gui" 2>/dev/null || true; fi
    if [[ -n $launcher ]]; then kill -TERM "$launcher" 2>/dev/null || true; wait "$launcher" 2>/dev/null || true; fi
    echo "R46_LOGS $RUN"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$V"
bash rescue_vla_baslat.sh --world "$R48_FIXTURE/test.sdf" --reg "$V/r46_fixture_registration.json" --nav adapter --panel-port 8765 --session "$R46_SESSION" >"$LOG/launch.log" 2>&1 &
launcher=$!
for i in $(seq 1 420); do
    kill -0 "$launcher" 2>/dev/null || { tail -40 "$LOG/launch.log"; exit 2; }
    if grep -q 'SISTEM_HAZIR' "$LOG/launch.log" && grep -q R46_NATIVE_VLA_READY "$LOG/perception.log" 2>/dev/null && grep -q R18_TEST_ADAPTER_READY "$LOG/r18_adapter.log" 2>/dev/null && grep -q VLA_MISSION_MANAGER_READY "$LOG/mission.log" 2>/dev/null; then break; fi
    if ((i%20==0)); then echo "R46_STARTING $LOG"; tail -5 "$LOG/launch.log"; fi
    sleep 1
done
grep -q 'SISTEM_HAZIR' "$LOG/launch.log"
grep -q R46_NATIVE_VLA_READY "$LOG/perception.log"
grep -q R18_TEST_ADAPTER_READY "$LOG/r18_adapter.log"
grep -q VLA_MISSION_MANAGER_READY "$LOG/mission.log"
/usr/bin/python3 -c 'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); from arrival_config import verify_live; verify_live(Path(sys.argv[2]))' "$HERE" "$LOG"
gz sim -g >"$LOG/gui.log" 2>&1 & gui=$!
echo "R46_SIM_TEST_ADAPTER_READY $LOG"
python3 -u "$V/r46_controller.py" --session "$R46_SESSION" --log "$LOG/hybrid.jsonl" & controller=$!
wait "$controller"; controller=
echo "R46_POLICY_EXIT $LOG"
echo 'Gazebo açık; kapatmak için ENTER.'
read -r _ || true
