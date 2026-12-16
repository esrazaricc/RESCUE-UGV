#!/usr/bin/env bash
set -eo pipefail
[ "$#" -eq 0 ] || { echo "READ_ONLY: no arguments"; exit 2; }
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
source "$HOME/rescue_v72_ws/install/setup.bash"
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c MODEL.sha256
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
/usr/bin/python3 -c 'import rclpy, scipy, cv2, tf2_ros, nav2_msgs'
for py in /usr/bin/python3 "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$PWD/env/bin/python"; do
  [ -x "$py" ] || continue
  if "$py" -c 'import onnxruntime, PIL' 2>/dev/null; then
    export EXTRA_SITE="$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
    if /usr/bin/python3 -c 'import sys,os;sys.path.append(os.environ["EXTRA_SITE"]);import capture69,onnxruntime' 2>/dev/null; then break; fi
    unset EXTRA_SITE
  fi
done
if [ -z "${EXTRA_SITE:-}" ]; then
  echo "ONNXRuntime/PIL ortamı bulunamadı" >&2; exit 1
fi
echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}"
# Passive executable only. No frontier_explorer is started.
CFG=$(mktemp /tmp/rescue72_observer.XXXXXX.yaml)
OBS_PID=""
cleanup() {
  if [ -n "$OBS_PID" ]; then kill -INT "$OBS_PID" 2>/dev/null || true; wait "$OBS_PID" 2>/dev/null || true; fi
  rm -f "$CFG"
}
trap cleanup EXIT
/usr/bin/python3 - "$CFG" <<'PYCFG'
import sys,yaml
from pathlib import Path
src=Path.home()/"rescue_v72_ws/src/frontier_exploration_ros2/config/params.yaml"
p=yaml.safe_load(src.read_text())["frontier_explorer"]["ros__parameters"]
p.update(use_sim_time=True, robot_base_frame="rescue_ugv/chassis", global_frame="map", autostart=False)
Path(sys.argv[1]).write_text(yaml.safe_dump({"frontier_debug_observer":{"ros__parameters":p}}))
PYCFG
# Execute the installed binary directly so cleanup signals the observer itself.
OBS_BIN="$(ros2 pkg prefix frontier_exploration_ros2)/lib/frontier_exploration_ros2/frontier_debug_observer"
"$OBS_BIN" --ros-args --params-file "$CFG" > v72_observer_bridge.log 2>&1 &
OBS_PID=$!
/usr/bin/python3 -u -c 'import sys,os,runpy;sys.path.append(os.environ["EXTRA_SITE"]);runpy.run_path("bridge72.py",run_name="__main__")' "$@"
