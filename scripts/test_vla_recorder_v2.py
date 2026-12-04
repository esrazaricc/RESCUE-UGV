import os
import signal
import subprocess
import time
from pathlib import Path

BASE = Path.home() / "rescue_ugv"

BAG = BASE / "data/rosbags/vla_recorder_test_002"
LOG = BASE / "data/vla_tasks/vla_recorder_test_002.log"

if BAG.exists():
    raise SystemExit(
        "HATA: Test kaydi zaten var. Eski kayit korunuyor."
    )

LOG.parent.mkdir(parents=True, exist_ok=True)
BAG.parent.mkdir(parents=True, exist_ok=True)

command = [
    "ros2", "bag", "record",
    "-o", str(BAG),
    "/rescue_ugv/camera",
    "/rescue_ugv/scan",
    "/model/rescue_ugv/odometry",
    "/rescue_ugv/cmd_vel_request",
    "/model/rescue_ugv/cmd_vel",
]

print("=== VLA RECORDER V2 TEST ===", flush=True)
print("Robot hareket ettirilmeyecek.", flush=True)
print("Kayit baslatiliyor...", flush=True)

with LOG.open("w") as log:
    process = subprocess.Popen(
        command,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    try:
        time.sleep(5)

        if process.poll() is not None:
            raise RuntimeError(
                "Rosbag beklenmedik sekilde kapandi."
            )

        print("Kayit sonlandiriliyor...", flush=True)

        os.killpg(process.pid, signal.SIGINT)

        try:
            process.wait(timeout=10)
            print("SIGINT ile kayit kapandi.", flush=True)

        except subprocess.TimeoutExpired:
            print("SIGTERM deneniyor...", flush=True)

            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=8)

    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                print(
                    "UYARI: Zorla kapatma gerekti. "
                    "Kayit butunlugu kontrol edilmeli.",
                    flush=True
                )

print("\n=== ROSBAG DOGRULAMA ===", flush=True)

result = subprocess.run(
    ["ros2", "bag", "info", str(BAG)],
    text=True,
    capture_output=True
)

print(result.stdout, flush=True)

if result.returncode != 0:
    print("HATA:", result.stderr)
    print("Kayit logu:", LOG)
else:
    print("KAYIT TESTI TAMAMLANDI")
    print("Dosya:", BAG)
    print("Log:", LOG)
