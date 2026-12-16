#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
if [ "$#" = 0 ] || [ "$1" = --check ]; then work=$(mktemp -d); trap 'rm -rf -- "$work"' EXIT; python3 prepare.py "$HOME/rescue_r13" "$work"; python3 observe.py --check "$work" "$work";exit;fi
if [ "$#" != 1 ] || [ "$1" != --execute-sim ]; then exit 2;fi
out=$(mktemp -d "$HOME/R162_XXXXXXXX")
dest=/mnt/c/Users/Esra/Downloads
[ -d "$dest" ] || dest=$HOME
work=$(mktemp -d)
finish(){
 rc=$?
 echo "EXIT $rc" | tee -a "$out/console.log"
 rm -rf -- "$work"
 /usr/bin/python3 -m zipfile -c "$dest/${out##*/}.zip" "$out" && echo "KANIT $dest/${out##*/}.zip"
}
trap finish EXIT
(
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=1
base="$HOME/rescue_r13"
(cd "$base" && sha256sum -c --quiet SHA256SUMS)
/usr/bin/python3 prepare.py "$base" "$work"
unset EXTRA_SITE
for py in /usr/bin/python3 "$HOME/rescue_ugv/.venv_flir/bin/python" "$HOME/.venv_flir/bin/python" "$HOME/rescue_edge/.venv_flir/bin/python" "$HOME/rescue_ugv/.venv/bin/python" "$HOME/rescue_blind_v631/env/bin/python"; do
 [ -x "$py" ] || continue
 if "$py" -c 'import onnxruntime,PIL' 2>/dev/null; then
 export EXTRA_SITE="$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
 if (cd "$work/stack" && /usr/bin/python3 -c 'import sys,os;sys.path.append(os.environ["EXTRA_SITE"]);import live13,onnxruntime' 2>/dev/null);then break;fi
 unset EXTRA_SITE
 fi
done
test -n "${EXTRA_SITE:-}" || { echo HOLD_ONNX; exit 3; }
/usr/bin/python3 -Bu observe.py --execute-sim "$out" "$work"
) 2>&1 | tee "$out/console.log"
