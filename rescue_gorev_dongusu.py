import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

SEARCH = ROOT / "runs/rescue_vla_nav2/final_integration"
APPROACH = ROOT / "runs/rescue_vla_nav2/visual_approach"

RUN = ROOT / "runs/rescue_vla_nav2/mission_loop" / datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

RUN.mkdir(parents=True, exist_ok=True)

history = []

def save():
    (RUN / "mission_loop_report.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2)
    )

def reports(folder, name):
    return set(folder.glob(f"*/{name}"))

def latest(folder, name, previous):
    paths = reports(folder, name) - previous

    if len(paths) != 1:
        return None, {}

    path = next(iter(paths))
    return path, json.loads(path.read_text())

def main():
    env = dict(os.environ)
    env.pop("RESCUE_RECOVERY_HISTORY", None)

    for cycle in range(1, 4):

        print(f"=== OTONOM GOREV DONGUSU {cycle}/3 ===", flush=True)

        old_search = reports(SEARCH, "final_report.json")
        old_approach = reports(APPROACH, "approach_report.json")

        rc = subprocess.run([
            "bash",
            str(ROOT / "rescue_tam_otonom_baslat.sh"),
            "--max-goals", "36",
            "--max-minutes", "20"
        ], env=env).returncode

        search_path, search = latest(
            SEARCH, "final_report.json", old_search
        )

        approach_path, approach = latest(
            APPROACH, "approach_report.json", old_approach
        )

        item = {
            "cycle": cycle,
            "command": env.get("RESCUE_VLA_COMMAND"),
            "exit_code": rc,
            "search_report": str(search_path),
            "approach_report": str(approach_path),
            "candidate": search.get("victim_candidate"),
            "search_result": search.get("result"),
            "approach_result": approach.get("outcome"),
            "approach_reason": approach.get("reason")
        }

        history.append(item)

        if (
            rc == 0
            and approach.get("odometry_stopped_verified") is True
            and approach.get("visual_candidate_revalidated") is True
        ):
            item["decision"] = "GORSEL_YAKLASMA_TAMAMLANDI"
            save()
            print("GORSEL_YAKLASMA_TAMAMLANDI", flush=True)
            return 0

        resume = (
            rc == 3
            and search.get("result") in (
                "VICTIM_CANDIDATE_STOP",
                "DETECTED_BEFORE_MOTION"
            )
            and search.get("odometry_stopped_verified") is True
            and (
                search.get("result") == "DETECTED_BEFORE_MOTION"
                or search.get("nav2_cancel_confirmed") is True
            )
            and not search.get("errors")
            and not search.get("odom_large_jumps")
            and not search.get("operator_interrupted")
            and approach.get("candidate_deferred") is True
            and approach.get("odometry_stopped_verified") is True
            and approach.get("reason") ==
                "BEKLEME_ZAMAN_ASIMI:YOLO_YENIDEN_DOGRULAMA"
        )

        if not resume:
            item["decision"] = "OTOMATIK_DEVAM_YASAK"
            save()
            print("GOREV_GUVENLI_DURDU", flush=True)
            return rc or 3

        item["decision"] = "DOGRULANAMAYAN_ADAY_ERTELENDI"
        save()

        print("ADAY_GOREV_HAFIZASINA_KAYDEDILDI", flush=True)

        if cycle < 3:
            print("VLA_KESFE_OTOMATIK_DEVAM", flush=True)

    print("GOREV_DONGUSU_LIMITI_DOLDU", flush=True)
    return 3

with (ROOT / ".rescue_mission_loop.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Baska gorev dongusu calisiyor")

    try:
        code = main()
    except KeyboardInterrupt:
        print("OPERATOR_DURDURDU", flush=True)
        code = 130
    finally:
        save()
        print("GOREV_DONGUSU_RAPORU:", RUN, flush=True)

sys.exit(code)
