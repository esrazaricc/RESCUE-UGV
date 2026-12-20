#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$(realpath "$0")")"

source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-87}"
export GZ_PARTITION="${GZ_PARTITION:-sevde_simulation_v5}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

ROOT="${RESCUE_PANEL_RESULTS:-$HOME/Sevde_Simulasyon_Altyapisi_V5/RESCUE-UGV/Sevde_Simulasyon_Yonetimi_v4/logs}"

REPORT="${RESCUE_VLA_RESULT:-$HOME/Sevde_Simulasyon_Altyapisi_V5/RESCUE-UGV/vla_research/2026-12-08-edge-temporal/evidence/v4/mission/MISSION_REPORT.json}"

VICTIM="${RESCUE_VICTIM_RESULT:-$REPORT}"

exec python3 -B -u panel.py "$ROOT" \
    --vla-result "$REPORT" \
    --victim-result "$VICTIM" "$@"
