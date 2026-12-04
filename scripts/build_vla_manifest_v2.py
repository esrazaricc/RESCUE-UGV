import json
import math
from pathlib import Path
from collections import Counter

BASE = Path.home() / "rescue_ugv"
OUT = BASE / "data/vla_dataset/vla_manifest_v2.jsonl"

DEMOS = {
    "demo_001": (
        "verified_candidates.jsonl",
        "vla_forward_001_trimmed.json"
    ),
    "demo_002": (
        "reviewed_candidates.jsonl",
        "vla_left_002.json"
    ),
    "demo_003": (
        "reviewed_candidates.jsonl",
        "vla_forward_003.json"
    ),
    "demo_004": (
        "reviewed_candidates.jsonl",
        "vla_right_004_retry.json"
    ),
    "demo_005": (
        "reviewed_candidates.jsonl",
        "vla_left_005.json"
    ),
}

if OUT.exists():
    raise SystemExit(
        "HATA: Manifest zaten mevcut. Eski dosya korunuyor."
    )

def action_label(action):
    v = float(action["linear_x"])
    w = float(action["angular_z"])

    if v > 0.001 and abs(w) < 0.001:
        return "ILERI"
    if w > 0.001 and abs(v) < 0.001:
        return "SOLA"
    if w < -0.001 and abs(v) < 0.001:
        return "SAGA"
    if abs(v) < 0.001 and abs(w) < 0.001:
        return "DUR"

    return "DIGER"

def task_progress(task, odom):
    if "target_distance_m" in task:
        target = float(task["target_distance_m"])
        start = task["start_pose"]

        dx = float(odom["x"]) - float(start[0])
        dy = float(odom["y"]) - float(start[1])
        yaw0 = float(start[2])

        traveled = (
            dx * math.cos(yaw0)
            + dy * math.sin(yaw0)
        )

        return {
            "type": "forward_distance",
            "target": target,
            "progress": round(traveled, 5),
            "remaining": round(
                max(0.0, target - traveled), 5
            )
        }

    if "target_yaw_change_deg" in task:
        target = math.radians(
            float(task["target_yaw_change_deg"])
        )
        initial = float(task["initial_yaw_rad"])
        current = float(odom["yaw_rad"])

        change = math.atan2(
            math.sin(current - initial),
            math.cos(current - initial)
        )

        fraction = change / target

        return {
            "type": "turn_angle",
            "target_rad": round(target, 5),
            "progress_rad": round(change, 5),
            "progress_fraction": round(fraction, 5),
            "remaining_fraction": round(
                max(0.0, 1.0 - fraction), 5
            )
        }

    return {
        "type": "unspecified",
        "target": None,
        "progress": None
    }

manifest = []
counts = Counter()
goal_counts = Counter()

print("=== VLA DATASET V1 ===")

for demo, (filename, task_filename) in DEMOS.items():
    root = BASE / "data/vla_dataset" / demo
    source = root / filename
    task_path = BASE / "data/vla_tasks" / task_filename

    if not source.is_file() or not task_path.is_file():
        raise SystemExit(f"Eksik dosya: {demo}")

    task = json.loads(
        task_path.read_text(encoding="utf-8")
    )

    samples = [
        json.loads(line)
        for line in source.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    for sample in samples:
        image_path = root / sample["image"]

        if not image_path.is_file():
            raise SystemExit(
                f"Eksik goruntu: {image_path}"
            )

        label = action_label(
            sample["applied_action"]
        )

        if label == "DIGER":
            raise SystemExit(
                f"Desteklenmeyen hareket: {demo}"
            )

        goal = task_progress(
            task,
            sample["odometry"]
        )

        item = {
            "episode": demo,
            "sample_id": sample["sample_id"],
            "image": str(
                image_path.relative_to(BASE)
            ),
            "instruction": sample["instruction"],
            "observation": {
                "lidar_front_m":
                    sample["lidar"]["front_min_m"],
                "x": sample["odometry"]["x"],
                "y": sample["odometry"]["y"],
                "yaw_rad": sample["odometry"].get("yaw_rad")
            },
            "goal_state": goal,
            "target_action": label,
            "target_velocity": {
                "linear_x":
                    sample["applied_action"]["linear_x"],
                "angular_z":
                    sample["applied_action"]["angular_z"]
            },
            "goal_state_available":
                goal["type"] != "unspecified",
            "final_training_approved": False
        }

        manifest.append(item)
        counts[label] += 1
        goal_counts[goal["type"]] += 1

    print(f"{demo}: {len(samples)} aday")

with OUT.open("w", encoding="utf-8") as f:
    for item in manifest:
        f.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )

print("\n=== GENEL SONUC ===")
print("Toplam aday:", len(manifest))
print("Ileri:", counts["ILERI"])
print("Sola:", counts["SOLA"])
print("Saga:", counts["SAGA"])
print("Dur:", counts["DUR"])

print("\n=== GOREV DURUMU ===")
print("Mesafe hedefli:", goal_counts["forward_distance"])
print("Aci hedefli:", goal_counts["turn_angle"])
print("Sayisal hedefi olmayan:", goal_counts["unspecified"])

print("\nManifest:", OUT)
print("Nihai egitim onayi: HAYIR")
print("Orijinal veriler korundu.")
print("Robot hareket ettirilmedi.")
