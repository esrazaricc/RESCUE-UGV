"""Proje dışı dosyaların yerleri. Mutlak yol yok: ortam değişkeniyle verilir, verilmezse proje klasörüne göreli.

  RESCUE_WORKSPACE   ortak çalışma klasörü (varsayılan: bu projenin bir üst klasörü)
  RESCUE_UGV_REPO    ekip deposu RESCUE-UGV (varsayılan: $RESCUE_WORKSPACE/RESCUE-UGV_esra)
  RESCUE_V2_PROJECT  V2 modelinin bulunduğu proje (varsayılan: $RESCUE_WORKSPACE/arzu_yolo_guvenilirlik)
"""
import math
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("RESCUE_WORKSPACE", ROOT.parent))
RESCUE_UGV_REPO = Path(os.environ.get("RESCUE_UGV_REPO", WORKSPACE / "RESCUE-UGV_esra"))
V2_PROJECT = Path(os.environ.get("RESCUE_V2_PROJECT", WORKSPACE / "arzu_yolo_guvenilirlik"))
V3_PROJECT = Path(os.environ.get("RESCUE_V3_PROJECT", WORKSPACE / "arzu_v3_hava"))     # yalnız okunur
PAZARTESI = WORKSPACE / "pazartesi_teslim"
# Sevde'nin güncel dünyası (masaüstündeki rescue_thermal_world_aerial_exact_normals_lidar1440_45m.sdf'in kopyası)
WORLD_SDF = Path(os.environ.get("RESCUE_WORLD_SDF",
                                ROOT / "sim/worlds/rescue_thermal_world_aerial_exact_normals_lidar1440_45m.sdf"))
WORLD = os.environ.get("RESCUE_WORLD_NAME", "rescue_disaster_30x30_v4")   # eğitimde kullanılmamış dünyalarda değişir
THERMAL_CALIBRATION = ROOT / "config/thermal_calibration.json"
EDGE_TEST = RESCUE_UGV_REPO / "vla_research/2026-12-08-edge-temporal/gemstone/pilot/edge_test.py"


def rel(p):
    """Rapor/manifest için proje köküne göreli yol (dışarıdaysa yalnız dosya adı)."""
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return p.name


def gz_service(service, reqtype, reptype, req, timeout_ms=5000):
    cmd = ["gz", "service", "-s", service, "--reqtype", reqtype, "--reptype", reptype,
           "--timeout", str(timeout_ms), "--req", req]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_ms / 1000 + 5)
    return "data: true" in r.stdout, r.stdout + r.stderr


def rpy_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)
