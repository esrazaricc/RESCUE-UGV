#!/usr/bin/env bash
set -eo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$HOME/rescue_ugv/.venv_flir/bin/activate"
export RESCUE_SIM_ROUTE_V63=0 RESCUE_SIM_ESCAPE_V64=0 RESCUE_SIM_BACKUP=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# User's existing ROS 2 simulation and safety stack remain unchanged.
python -c 'import numpy, scipy, cv2, rclpy; from nav2_msgs.action import FollowPath, ComputePathToPose' 
if [[ ! -f "$HOME/rescue_ugv/rescue_nav2_otonom_arama.py" ]]; then
  echo 'MISSING_EXISTING_RESCUE_NAV2_STACK'; exit 2
fi
if [[ $# -eq 0 ]]; then
  set -- --resume-mission "$HOME/fusion_v3_dev/persistent_mission_runs/20261213_064456/MISSION_REPORT.json"
fi
exec python -u "$BASE/rescue_mission_final.py" "$@" --same-session --execute-sim --max-segments 20
