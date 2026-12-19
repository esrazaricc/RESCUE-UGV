#!/bin/bash
# Tum V8 canli deneyleri: her deney taze Gazebo ile (uzun acik kalinca yavaslama).
cd $HOME/rescue_ugv/perception_runtime_v8
for e in E1_takip E2_duvar E3_ortulme E4_kayip E5_tekrar E6_yakin E7_sensor E8_uc_kazazede; do bash live_gz.sh W1 $e; done
for e in E1_takip E4_kayip E6_yakin E7_sensor E8_uc_kazazede; do bash live_gz.sh D2 $e; done
echo HEPSI_BITTI $(date +%T)
