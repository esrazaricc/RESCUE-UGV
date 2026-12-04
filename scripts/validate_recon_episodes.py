
import csv
import math
import pickletools
import struct
from pathlib import Path

BASE = Path.home() / "rescue_ugv/data/recon"
EPISODES = BASE / "episodes"
OUTPUT = BASE / "episodes_validation.csv"

FIELDS = {
    "action": 2,
    "action_angle": 3,
    "position": 2,
    "state": 3,
    "yaw": 1,
}

KEY_OPS = ("SHORT_BINUNICODE", "BINUNICODE")
BYTE_OPS = ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8")
REF_OPS = ("BINGET", "LONG_BINGET")


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def process_episode(source):
    ops = list(pickletools.genops(source.read_bytes()))

    memo = {}
    memo_index = 0
    previous = None
    key_ids = {}

    # Alan adlarinin memo referanslarini bul
    for op, arg, _ in ops:
        if op.name in KEY_OPS:
            previous = arg

        elif op.name == "MEMOIZE":
            if previous in FIELDS:
                key_ids.setdefault(previous, memo_index)
            memo_index += 1
            previous = None

        else:
            previous = None

    if len(key_ids) != len(FIELDS):
        raise ValueError("Eksik alan anahtari")

    records = {name: [] for name in FIELDS}

    for i, (op, arg, _) in enumerate(ops):
        for name, size in FIELDS.items():
            is_key = op.name in KEY_OPS and arg == name
            is_ref = (
                op.name in REF_OPS
                and arg == key_ids[name]
            )

            if not (is_key or is_ref):
                continue

            raw = []

            for next_op, value, _ in ops[i + 1:i + 120]:
                if next_op.name in BYTE_OPS:
                    if isinstance(value, bytes):
                        if len(value) == size * 8:
                            raw.append(value)

                if next_op.name == "BUILD" and raw:
                    break

            if len(raw) != 1:
                raise ValueError(
                    f"{name} verisi ayrıştırılamadı"
                )

            values = struct.unpack(
                "<" + "d" * size, raw[0]
            )

            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"{name} gecersiz sayi")

            records[name].append(values)

    n = len(records["position"])

    if n < 2 or any(len(v) != n for v in records.values()):
        raise ValueError("Alan sayilari uyusmuyor")

    errors_xy = []
    errors_yaw = []

    for i in range(n):
        x, y = records["position"][i]
        state = records["state"][i]
        yaw = records["yaw"][i][0]

        if (
            math.hypot(state[0] - x, state[1] - y) > 1e-4
            or abs(wrap(state[2] - yaw)) > 1e-4
        ):
            raise ValueError(f"State uyumsuz: {i}")

    for i in range(n - 1):
        x1, y1 = records["position"][i]
        x2, y2 = records["position"][i + 1]
        yaw1 = records["yaw"][i][0]
        yaw2 = records["yaw"][i + 1][0]

        dx = x2 - x1
        dy = y2 - y1

        local_x = math.cos(yaw1) * dx + math.sin(yaw1) * dy
        local_y = -math.sin(yaw1) * dx + math.cos(yaw1) * dy

        action = records["action"][i]
        angle = records["action_angle"][i]

        errors_xy.append(
            math.hypot(
                local_x - action[0],
                local_y - action[1]
            )
        )

        errors_yaw.append(
            abs(wrap(wrap(yaw2 - yaw1) - angle[2]))
        )

        if (
            abs(action[0] - angle[0]) > 1e-5
            or abs(action[1] - angle[1]) > 1e-5
        ):
            raise ValueError(f"Action uyumsuz: {i}")

    max_xy = max(errors_xy)
    max_yaw = max(errors_yaw)

    status = (
        "PASS"
        if max_xy < 1e-4 and max_yaw < 1e-4
        else "FAIL"
    )

    return {
        "episode": source.name,
        "steps": n,
        "transitions": n - 1,
        "max_xy_error": max_xy,
        "max_yaw_error": max_yaw,
        "status": status,
    }


results = []

print("RECON EPISODE DOGRULAMA")
print("-" * 65)

for source in sorted(EPISODES.glob("*.data.pickle")):
    try:
        result = process_episode(source)
    except Exception as exc:
        result = {
            "episode": source.name,
            "steps": 0,
            "transitions": 0,
            "max_xy_error": "",
            "max_yaw_error": "",
            "status": f"ERROR: {exc}",
        }

    results.append(result)

    print(
        result["episode"][:26],
        "|", result["steps"],
        "steps |", result["status"]
    )

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=[
            "episode", "steps", "transitions",
            "max_xy_error", "max_yaw_error", "status"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

print("-" * 65)
print("Toplam:", len(results))
print("PASS:", sum(r["status"] == "PASS" for r in results))
print("Rapor:", OUTPUT)
