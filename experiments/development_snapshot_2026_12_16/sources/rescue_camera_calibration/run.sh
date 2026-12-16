#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source "$HOME/rescue_ugv/.venv_flir/bin/activate"
cd "$(dirname "$0")"
python -u calibrate.py "$@"
