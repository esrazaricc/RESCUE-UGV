
import csv
import math
import pickletools
import struct
from pathlib import Path

BASE = Path.home() / "rescue_ugv/data/recon"
SOURCE = BASE / "episodes"
DEST = BASE / "processed"
REPORT = BASE / "multi_episode_manifest.csv"
PAIRS = BASE / "multi_episode_goal_pairs.csv"

FIELDS = {
    "action": 2,
    "action_angle": 3,
    "image": None,
    "position": 2,
    "state": 3,
    "yaw": 1,
}

ORDER = list(FIELDS)
KEY_OPS = {"SHORT_BINUNICODE", "BINUNICODE"}
REF_OPS = {"BINGET", "LONG_BINGET"}
BYTE_OPS = {"SHORT_BINBYTES", "BINBYTES", "BINBYTES8"}


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def read_array(ops, start, end, size):
    candidates = []

    for op, value, _ in ops[start:end]:
        if op.name in BYTE_OPS:
            if isinstance(value, bytes) and len(value) == size * 8:
                candidates.append(value)

        if op.name == "BUILD" and candidates:
            break

    if len(candidates) != 1:
        raise ValueError(
            f"NumPy array: {len(candidates)} aday"
        )

    return struct.unpack(
        "<" + "d" * size, candidates[0]
    )


def extract_episode(source):
    ops = list(pickletools.genops(source.read_bytes()))

    memo = {}
    next_id = 0
    pending_string = None
    events = []

    for i, (op, value, _) in enumerate(ops):
        name = op.name

        if name in KEY_OPS:
            pending_string = value
            if value in FIELDS:
                events.append((value, i))

        elif name == "MEMOIZE":
            if pending_string is not None:
                memo[next_id] = pending_string
            next_id += 1
            pending_string = None

        elif name in REF_OPS:
            referenced = memo.get(value)
            if referenced in FIELDS:
                events.append((referenced, i))
            pending_string = None

        else:
            pending_string = None

    if len(events) % 6 != 0:
        raise ValueError("Alan sayisi 6'nin kati degil")

    n = len(events) // 6
    if n < 2:
        raise ValueError("Cok kisa episode")

    rows = []
    images = []

    for step in range(n):
        group = events[step * 6:(step + 1) * 6]

        if [name for name, _ in group] != ORDER:
            raise ValueError(
                f"Step {step}: alan sirasi uyusmuyor"
            )

        extracted = {}

        for j, (name, index) in enumerate(group):
            end = (
                group[j + 1][1]
                if j + 1 < 6
                else (
                    events[(step + 1) * 6][1]
                    if step + 1 < n
                    else len(ops)
                )
            )

            if name == "image":
                jpgs = [
                    value
                    for op, value, _ in ops[index:end]
                    if op.name in BYTE_OPS
                    and isinstance(value, bytes)
                    and value.startswith(b"\xff\xd8\xff")
                    and value.endswith(b"\xff\xd9")
                ]

                if len(jpgs) != 1:
                    raise ValueError(
                        f"Step {step}: JPEG bulunamadi"
                    )

                images.append(jpgs[0])

            else:
                extracted[name] = read_array(
                    ops, index, end, FIELDS[name]
                )

        x, y = extracted["position"]
        yaw = extracted["yaw"][0]
        state = extracted["state"]

        if math.hypot(state[0] - x, state[1] - y) > 1e-4:
            raise ValueError("State-position uyumsuz")

        if abs(wrap(state[2] - yaw)) > 1e-4:
            raise ValueError("State-yaw uyumsuz")

        a = extracted["action"]
        aa = extracted["action_angle"]

        if math.hypot(a[0] - aa[0], a[1] - aa[1]) > 1e-5:
            raise ValueError("Action-angle uyumsuz")

        rows.append({
            "step": step,
            "x": x,
            "y": y,
            "yaw": yaw,
            "action_0": a[0],
            "action_1": a[1],
            "delta_yaw": aa[2],
        })

    # Hareket etiketlerini yeniden dogrula.
    for i in range(n - 1):
        a = rows[i]
        b = rows[i + 1]

        dx = b["x"] - a["x"]
        dy = b["y"] - a["y"]
        yaw = a["yaw"]

        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy

        err_xy = math.hypot(
            lx - a["action_0"],
            ly - a["action_1"]
        )

        err_yaw = abs(wrap(
            wrap(b["yaw"] - yaw) - a["delta_yaw"]
        ))

        if err_xy >= 1e-4 or err_yaw >= 1e-4:
            raise ValueError(
                f"Step {i}: hareket dogrulanamadi"
            )

    return rows, images


manifest = []
pairs = []
horizons = (5, 10, 20)

DEST.mkdir(parents=True, exist_ok=True)

files = sorted(SOURCE.glob("*.data.pickle"))

for source in files:
    episode_id = source.name.split(".")[0]
    print("Isleniyor:", episode_id)

    try:
        rows, images = extract_episode(source)

        folder = DEST / episode_id / "images"
        folder.mkdir(parents=True, exist_ok=True)

        for i, jpg in enumerate(images):
            path = folder / f"step_{i:03d}.jpg"
            path.write_bytes(jpg)

            row = {
                "episode_id": episode_id,
                "image_path": str(path),
                **rows[i],
            }
            manifest.append(row)

        for i in range(len(rows) - 1):
            for h in horizons:
                j = i + h
                if j >= len(rows):
                    continue

                pairs.append({
                    "episode_id": episode_id,
                    "current_step": i,
                    "goal_step": j,
                    "horizon": h,
                    "current_image": str(
                        folder / f"step_{i:03d}.jpg"
                    ),
                    "goal_image": str(
                        folder / f"step_{j:03d}.jpg"
                    ),
                    "action_0": rows[i]["action_0"],
                    "action_1": rows[i]["action_1"],
                    "delta_yaw": rows[i]["delta_yaw"],
                })

        print("  PASS -", len(rows), "goruntu")

    except Exception as exc:
        print("  ERROR:", exc)
        raise


manifest_columns = [
    "episode_id", "step", "image_path",
    "x", "y", "yaw",
    "action_0", "action_1", "delta_yaw",
]

pair_columns = [
    "episode_id", "current_step", "goal_step",
    "horizon", "current_image", "goal_image",
    "action_0", "action_1", "delta_yaw",
]

with REPORT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=manifest_columns
    )
    writer.writeheader()
    writer.writerows(manifest)

with PAIRS.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=pair_columns
    )
    writer.writeheader()
    writer.writerows(pairs)

print("\nRECON DATASET HAZIR")
print("Episode:", len(files))
print("Manifest satiri:", len(manifest))
print("Hedef-goruntu cifti:", len(pairs))
print("Manifest:", REPORT)
print("Goal pairs:", PAIRS)
print("NOT: Bu veri henuz train/test olarak ayrilmadi.")


