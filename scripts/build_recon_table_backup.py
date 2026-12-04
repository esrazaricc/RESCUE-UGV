
import csv
import math
import pickletools
import struct
from pathlib import Path

BASE = Path.home() / "rescue_ugv/data/recon"
SOURCE = BASE / "sample_000000000000.data.pickle"
OUTPUT = BASE / "recon_training_candidate.csv"

FIELDS = {
    "action": (8, 2),
    "action_angle": (29, 3),
    "position": (73, 2),
    "state": (80, 3),
    "yaw": (87, 1),
}

ops = list(pickletools.genops(SOURCE.read_bytes()))
records = {name: [] for name in FIELDS}


def get_array(start, name, size):
    """
    NumPy'nin pickle icerisindeki iki BUILD islemini
    takip ederek ham float64 degerlerini bulur.
    """
    expected_length = size * 8
    raw = []
    build_count = 0

    for op, value, _ in ops[start + 1:start + 120]:
        if op.name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8"):
            if isinstance(value, bytes):
                if len(value) == expected_length:
                    raw.append(value)

        if op.name == "BUILD":
            build_count += 1
            if build_count == 2:
                break

    if build_count != 2 or len(raw) != 1:
        raise RuntimeError(
            f"{name}, islem {start}: "
            f"BUILD={build_count}, aday={len(raw)}"
        )

    values = struct.unpack("<" + "d" * size, raw[0])

    if not all(math.isfinite(v) for v in values):
        raise RuntimeError(f"{name}: gecersiz deger")

    return values


for i, (op, arg, _) in enumerate(ops):
    for name, (memo_id, size) in FIELDS.items():
        literal = (
            op.name in ("SHORT_BINUNICODE", "BINUNICODE")
            and arg == name
        )
        reference = (
            op.name in ("BINGET", "LONG_BINGET")
            and arg == memo_id
        )

        if literal or reference:
            records[name].append(get_array(i, name, size))


print("ALAN SAYILARI")
for name, values in records.items():
    print(name, len(values))
    if len(values) != 115:
        raise RuntimeError(f"{name}: 115 kayit bulunamadi")


# Ilk konumu onceki bagimsiz ciktiyla karsilastir
first_x, first_y = records["position"][0]

assert abs(first_x - (-115.98097229)) < 0.001
assert abs(first_y - (-46.88126755)) < 0.001

# Son konumu da kontrol et
last_x, last_y = records["position"][-1]

assert abs(last_x - (-103.67734528)) < 0.001
assert abs(last_y - (-67.35341644)) < 0.001


rows = []

for step in range(115):
    x, y = records["position"][step]
    yaw = records["yaw"][step][0]
    state = records["state"][step]
    action = records["action"][step]
    angle = records["action_angle"][step]

    # Ayni adimdaki konum ve yonelim uyusmali
    if not (
        abs(state[0] - x) < 1e-5
        and abs(state[1] - y) < 1e-5
        and abs(state[2] - yaw) < 1e-5
    ):
        raise RuntimeError(
            f"Step {step}: state-position-yaw uyumsuz"
        )

    rows.append([
        step,
        x, y, yaw,
        action[0], action[1],
        angle[0], angle[1], angle[2]
    ])


columns = [
    "step", "x", "y", "yaw",
    "action_0", "action_1",
    "action_angle_0",
    "action_angle_1",
    "action_angle_2",
]

with OUTPUT.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    writer.writerows(rows)

print("\nBASARILI")
print("Ilk satir:", rows[0])
print("Son satir:", rows[-1])
print("CSV:", OUTPUT)
print("NOT: Pickle semantigi ve action anlamlari henuz tam dogrulanmadi.")
