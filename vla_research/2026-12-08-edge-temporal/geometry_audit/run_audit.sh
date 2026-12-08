#!/usr/bin/env bash
set -euo pipefail
BASE=$(cd "$(dirname "$0")" && pwd)
ROOT="$HOME/rescue_ugv"
D="${RESCUE_DOWNLOADS:-$HOME/Downloads}"
source "$ROOT/.venv_flir/bin/activate"
OUT="$HOME/rescue_geometry_audit_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
trap '(cd "$OUT" && zip -qr "$D/RESCUE_GEOMETRY_AUDIT_KANIT_$(basename "$OUT").zip" .); echo "KANIT: $D/RESCUE_GEOMETRY_AUDIT_KANIT_$(basename "$OUT").zip"' EXIT
ARGS=()
OLD="$D/RESCUE_BUYUK_DUNYA_UZMAN_KANIT_large_20261208_150719_7199.zip"
if [[ -f "$OLD" ]]; then ARGS+=(--evidence "$OLD"); fi
python -u "$BASE/audit.py" --source "$ROOT/sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf" --out "$OUT" "${ARGS[@]}" 2>&1 | tee "$OUT/audit.log"
