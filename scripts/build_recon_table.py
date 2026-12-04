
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

KEY_OPS = ("SHORT_BINUNICODE", "BINUNICODE")
REF_OPS = ("BINGET", "LONG_BINGET")
BYTE_OPS = ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8")


def get_array(start, name, size):
    expected_length = size * 8
    raw = []

    # Ilgili NumPy dizisinin ham verisini ara
    for op, value, _ in ops[start + 1:start + 120]:

        if op.name in BYTE_OPS:
            if isinstance(value, bytes):
                if len(value) == expected_length:
                    raw.append(value)

        # Ham veri bulunduktan sonraki BUILD,
        # bu NumPy dizisinin sonunu gosterir.
        if op.name == "BUILD" and raw:
            break

    if len(raw) != 1:
        raise RuntimeError(
            f"{name}, islem {start}: "
            f"aday sayisi={len(raw)}"
        )

    values = struct.unpack(
        "<" + "d" * size,
        raw[0]
    )

    if not all(math.isfinite(v) for v in values):
        raise RuntimeError(
            f"{name}: gecersiz sayisal deger"
        )

    return values


print("RECON VERI ANALIZI")
print("-" * 45)

for i, (op, arg, _) in enumerate(ops):

    for name, (memo_id, size) in FIELDS.items():

        literal = (
            op.name in KEY_OPS
            and arg == name
        )

        reference = (
            op.name in REF_OPS
            and arg == memo_id
        )

        if literal or reference:
            values = get_array(i, name, size)
            records[name].append(values)


print("\nALAN SAYILARI")
print("-" * 45)

for name, values in records.items():
    print(f"{name}: {len(values)}")

    if len(values) != 115:
        raise RuntimeError(
            f"{name}: 115 kayit bekleniyordu."
        )


# Onceki analizde elde ettigimiz konumlarla karsilastir
first_x, first_y = records["position"][0]
last_x, last_y = records["position"][-1]

assert abs(first_x - (-115.98097229)) < 0.001
assert abs(first_y - (-46.88126755)) < 0.001

assert abs(last_x - (-103.67734528)) < 0.001
assert abs(last_y - (-67.35341644)) < 0.001


rows = []

for step in range(115):

    x, y = records["position"][step]
    yaw = records["yaw"][step][0]

    state = records["state"][step]
    action = records["action"][step]
    angle = records["action_angle"][step]

    # Ayni zamandaki konum ve yonelim bilgileri
    # birbiriyle tutarli olmali.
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
        x,
        y,
        yaw,
        action[0],
        action[1],
        angle[0],
        angle[1],
        angle[2]
    ])


columns = [
    "step",
    "x",
    "y",
    "yaw",
    "action_0",
    "action_1",
    "action_angle_0",
    "action_angle_1",
    "action_angle_2"
]


with OUTPUT.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    writer.writerows(rows)


print("\nBASARILI")
print("Toplam satir:", len(rows))
print("Ilk satir:", rows[0])
print("Son satir:", rows[-1])
print("CSV:", OUTPUT)

print(
    "\nUYARI: Veriler henuz VLA egitimi icin "
    "tam olarak dogrulanmadi."
)
