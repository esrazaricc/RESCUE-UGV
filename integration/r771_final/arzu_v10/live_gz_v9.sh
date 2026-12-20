#!/bin/bash
# V9 canli deney: Gazebo dunyasini baslatir (arka planda), tek deneyi calistirir, temizler (her deney taze Gazebo).
# kullanim: bash live_gz_v9.sh D2 E2E [ek argumanlar: --reg-offset 0.35 0 1.5 --tag E2E_KAYIK | --pair-gap 0.9]
source /opt/ros/jazzy/setup.bash
export RESCUE_WORKSPACE=$HOME/rescue_ugv
export PYTHONPATH=$PYTHONPATH:$HOME/rescue_ugv/v7_kaynak/syspath
PY=$HOME/rescue_ugv/.venv_runtime/bin/python
R=$(cd "$(dirname "$0")" && pwd)
declare -A WF=([W1]=worlds/W1_rescue_disaster_world_v6_derived.sdf [W2]=worlds/W2_B2_city_ruins.sdf [D2]=worlds/D2_sevde_dunya2_v5_derived.sdf)
W=$1; E=$2; shift 2
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge; sleep 3
mkdir -p $R/sim_test/logs
(cd $R/sim_test && exec gz sim -s -r ${WF[$W]} > logs/gz_v9_$W.log 2>&1) &
sleep 25
(cd $R/sim_test/tools && $PY live_runner_v9.py --world $W --exp $E "$@")
RC=$?
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge
echo LIVE_V9_BITTI rc=$RC $(date +%T)
