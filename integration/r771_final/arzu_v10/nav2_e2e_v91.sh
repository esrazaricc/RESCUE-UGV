#!/usr/bin/env bash
# V9.1 canli Nav2 uctan uca testi (Sahra enkaz dunyasi, hazir harita + AMCL + Nav2; robot Nav2 ile surulur).
#   bash nav2_e2e_v91.sh            -> reports/live_v91/NAV2_E2E/<zaman>/NAV2_E2E.json
# World->Map: bu dunyada tasarim geregi world = map (Sahra WORLD_MAP_REPORT: DESIGNED_WORLD_TO_MAP [0,0,0]).
# Test icin bu tasarim donusumu "registration_validated": true olarak verilir (kaynak adinda TEST yazar); Esra'nin
# gercek kaydi dogrulanmadikca gercek sistemde gorev uretilmez.
source /opt/ros/jazzy/setup.bash
ROOT=$HOME/rescue_ugv
R=$(cd "$(dirname "$0")" && pwd)
SRC=$ROOT/sahra_view03_teslim/fixture/test.sdf
export LOG=$R/reports/live_v91/NAV2_E2E/$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG"
# Sahra SDF varlik yollari /home/esra/... (SDF_ASSET_URIS.txt: MAY_REQUIRE_PATH_REMAP) -> yerel kopya
SDF=$LOG/world_local.sdf
python3 "$R/sim_test/tools/sdf_local.py" "$SRC" "$SDF" "$ROOT"
pkill -9 -f "gz sim -s -r"; pkill -9 -f gz-sim-server; pkill -f parameter_bridge; sleep 2
cat > "$LOG/registration_test.json" <<EOF
{"world_from_map": {"xy_m": [0.0, 0.0], "yaw_deg": 0.0}, "registration_validated": true, "p90_nn_error_m": 0.05,
 "source": "sahra_view03_designed_world_equals_map_TEST"}
EOF
setsid bash "$R/nav2_amcl_baslat.sh" --sim "$SDF" --reg "$LOG/registration_test.json" --map-validated --panel-port 8765 \
  > "$LOG/baslat.out" 2>&1 &
BP=$!
for i in $(seq 240); do grep -q "^HAZIR" "$LOG/baslat.out" && break; sleep 1; done
cat "$LOG/baslat.out"
RP=""
if [ -n "$E2E_REC" ]; then python3 -u "$R/sim_test/tools/rec_envelope.py" "$LOG/envelopes.jsonl.gz" > "$LOG/rec.log" 2>&1 & RP=$!; fi
QP=""
if [ -n "$E2E_RAW" ]; then python3 -u "$R/sim_test/tools/rec_raw_ground.py" "$LOG/raw_ground" $E2E_RAW > "$LOG/rawrec.log" 2>&1 & QP=$!; fi
python3 -u "$R/sim_test/tools/aerial_sweep_tf.py" --world rescue_disaster_30x30_v4 --lanes="-16,-6,16,-6;16,-3,-16,-3" \
  --alt 15 --speed 1.0 --park 0 0 30 > "$LOG/sweep.log" 2>&1 &
SP=$!
python3 -u "$R/sim_test/tools/nav2_e2e_v91.py" --out "$LOG" --sdf "$SDF" --sweep-done-file "$LOG/sweep.log" \
  --wait-tasks-s 300 --expect 3 ${NAV2_E2E_ARGS:---views 4 --all-views-first} 2>&1 | tee "$LOG/driver.log"
kill $SP 2>/dev/null
[ -n "$QP" ] && { kill -INT $QP 2>/dev/null; sleep 2; }
[ -n "$RP" ] && { kill -INT $RP 2>/dev/null; sleep 3; }
cp -r "$LOG/panel" "$LOG/panel_son" 2>/dev/null
kill -INT -- -$BP 2>/dev/null; sleep 6; kill -TERM -- -$BP 2>/dev/null
pkill -9 -f "gz sim -s -r"; pkill -9 -f gz-sim-server; pkill -f parameter_bridge; pkill -f live_node.py
echo "NAV2_E2E_BITTI LOG=$LOG $(date +%T)"
