#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c MODEL.sha256
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
/usr/bin/python3 -c 'import rclpy, scipy, cv2, tf2_ros, nav2_msgs'
for py in /usr/bin/python3 "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$PWD/env/bin/python"; do
  [ -x "$py" ] || continue
  if "$py" -c 'import onnxruntime, PIL' 2>/dev/null; then
    export EXTRA_SITE="$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
    if /usr/bin/python3 -c 'import sys,os;sys.path.append(os.environ["EXTRA_SITE"]);import observe64,onnxruntime' 2>/dev/null; then break; fi
    unset EXTRA_SITE
  fi
done
if [ -z "${EXTRA_SITE:-}" ]; then
  /usr/bin/python3 -m venv --system-site-packages env
  env/bin/python -m pip install 'onnxruntime==1.20.1' pillow
  export EXTRA_SITE="$(env/bin/python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
fi
echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}"
/usr/bin/python3 -u -c 'import sys,os,runpy;sys.path.append(os.environ["EXTRA_SITE"]);runpy.run_path("observe64.py",run_name="__main__")' "$@"
