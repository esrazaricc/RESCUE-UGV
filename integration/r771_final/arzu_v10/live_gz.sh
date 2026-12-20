#!/bin/bash
# V8 canli deney: Gazebo dunyasini baslatir (arka planda), deneyleri calistirir, temizler.
# kullanim: bash live_gz.sh W1 E1_takip E2_duvar ...
source /opt/ros/jazzy/setup.bash
export RESCUE_WORKSPACE=$HOME/rescue_ugv
export PYTHONPATH=$PYTHONPATH:$HOME/rescue_ugv/v7_kaynak/syspath
PY=$HOME/rescue_ugv/.venv_runtime/bin/python
R=$HOME/rescue_ugv/perception_runtime_v8
declare -A WF=([W1]=worlds/W1_rescue_disaster_world_v6_derived.sdf [W2]=worlds/W2_B2_city_ruins.sdf [D2]=worlds/D2_sevde_dunya2_v5_derived.sdf)
W=$1; shift
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge; sleep 3
(cd $R/sim_test && exec gz sim -s -r ${WF[$W]} > logs/gz_v8_$W.log 2>&1) &
sleep 25
(cd $R/sim_test/tools && $PY live_runner_v8.py --world $W --exp "$@")
pkill -f "gz sim -s -r"; pkill -f gz-sim-server; pkill -f parameter_bridge
echo LIVE_BITTI $(date +%T)
