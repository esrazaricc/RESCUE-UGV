#!/usr/bin/env bash
set -e

cd "$HOME/fusion_v3_dev"

export RESCUE_SIM_ROUTE_V63=0
export RESCUE_SIM_ESCAPE_V64=0

python -c "import rclpy"

RUN="standoff_mission/$(date +%Y%m%d_%H%M%S)"

echo "MISSION_DIR: $RUN"

echo "ASAMA 1: ILK ALGILAMA"
python -u rescue_verify_localize_v1.py --frames 3 --timeout 60 --outdir "$RUN/before"

echo "ASAMA 2: IKINCI GOZLEM NOKTASI"
python -u rescue_observation_execute_v1.py --report "$RUN/before/VERIFY_LOCALIZE_REPORT.json" --execute-sim

echo "ASAMA 3: IKINCI ALGILAMA"
python -u rescue_verify_localize_v1.py --frames 3 --timeout 60 --outdir "$RUN/after"

echo "ASAMA 4: GUVENLI YAKLASMA"
python -u rescue_standoff_step_v1.py --report "$RUN/after/VERIFY_LOCALIZE_REPORT.json" --execute-sim --controlled-fixture

echo "ASAMA 5: SON ALGILAMA"
python -u rescue_verify_localize_v1.py --frames 3 --timeout 60 --outdir "$RUN/post"

echo "ASAMA 6: RAPORLAMA"
python -u rescue_standoff_report_v1.py --run "$RUN"

echo "MISSION_CHAIN_COMPLETE: $RUN"
