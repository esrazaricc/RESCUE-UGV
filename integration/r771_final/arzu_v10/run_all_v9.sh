#!/bin/bash
# V9 canli deney dizisi (her deney taze Gazebo). Sonuclar reports/live_v9/<dunya>/, kayitlar reports/live_v9/run_*.log
# 1) D2 E2E           uc dunya kazazedesi + sicak radyator, tum alan (28x28 m) taramasi, tum R18 gorevleri
# 2) W1 E2E           iki V7 kazazedesi + dunya kazazedesi + kopek, tum alan
# 3) D2 E2E_KAYIK     E2E + kasitli hatali World->Map kaydi (+0.35 m, +1.5 derece; kayit 'dogrulanmis' der)
# 4) W1 ID_09 / ID_13 iki kazazede govde merkezleri 0.9 m / 1.3 m (kimlik incelemesi; kucuk tarama alani)
# 5) D2/W1 E2E_EK     E2E + uzatilmis gozlem (iki bakis turu; Supervisor ek gozlem istegi benzetimi)
R=$(cd "$(dirname "$0")" && pwd)
L=$R/reports/live_v9
mkdir -p $L
run() { local W=$1 E=$2 T=$3; shift 3; bash $R/live_gz_v9.sh $W $E --tag $T "$@" > $L/run_${W}_${T}.log 2>&1;
        grep -v bogus $L/run_${W}_${T}.log | grep -v 'karesi gelmedi' | tail -6; }
case "${1:-all}" in
  all)
    run D2 E2E E2E
    run W1 E2E E2E
    run D2 E2E E2E_KAYIK --reg-offset 0.35 0.0 1.5
    run W1 ID_YAKIN ID_09 --pair-gap 0.9 --area -12 -14 4 -4
    run W1 ID_YAKIN ID_13 --pair-gap 1.3 --area -12 -14 4 -4
    run D2 E2E E2E_EK --obs-repeat 2
    run W1 E2E E2E_EK --obs-repeat 2
    ;;
  kalan)
    run D2 E2E E2E_KAYIK --reg-offset 0.35 0.0 1.5
    run W1 ID_YAKIN ID_09 --pair-gap 0.9 --area -12 -14 4 -4
    run W1 ID_YAKIN ID_13 --pair-gap 1.3 --area -12 -14 4 -4
    run W1 E2E E2E
    run D2 E2E E2E_EK --obs-repeat 2
    run W1 E2E E2E_EK --obs-repeat 2
    ;;
  ek)
    run W1 E2E E2E
    run D2 E2E E2E_EK --obs-repeat 2
    run W1 E2E E2E_EK --obs-repeat 2
    ;;
esac
echo RUN_ALL_V9_BITTI $(date +%T)
