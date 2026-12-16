#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
case "${1:---audit}" in
 --test) python3 stack/test13.py; (cd stack/nav/supervisor_nav && python3 -m unittest test_supervisor_nav); exit;;
 --audit|--offline) exec python3 -u stack/r13.py "$@";;
 --plan|--execute-sim) ;;
 *) echo 'Use --audit, --test, --offline, --plan or --execute-sim'; exit 1;;
esac
cd stack
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1
unset EXTRA_SITE
for py in /usr/bin/python3 "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python" "$PWD/env/bin/python"; do
  [ -x "$py" ] || continue
  if "$py" -c 'import onnxruntime, PIL' 2>/dev/null; then
    export EXTRA_SITE="$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
    if /usr/bin/python3 -c 'import sys,os;sys.path.append(os.environ["EXTRA_SITE"]);import live13,onnxruntime' 2>/dev/null; then break; fi
    unset EXTRA_SITE
  fi
done
test -n "${EXTRA_SITE:-}" || { echo HOLD_ONNX; exit 3; }
exec /usr/bin/python3 -u r13.py "$@"
