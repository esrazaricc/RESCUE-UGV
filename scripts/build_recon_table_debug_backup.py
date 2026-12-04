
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

KEY_OPS = ("SHORT_BINUNICODE", "BINUNICODE")
REF_OPS = ("BINGET", "LONG_BINGET")
BYTE_OPS = ("BINBYTES", "SHORT_BINBYTES")

print("RECON VERI ANALIZI")
print("-" * 45)

ops = list(pickletools.genops(SOURCE.read_bytes()))
records = {name: [] for name in FIELDS}


def extract_values(start_index, name, size):
    expected_bytes = size * 8
    candidates = []

    for next_op, value, _ in ops[start_index + 1:start_index + 65]:

        if next_op.name in BYTE_OPS:
            if isinstance(value, bytes):
                if len(value) == expected_bytes:
                    candidates.append(value)

        if next_op.name == "BUILD":
            break

    if len(candidates) != 1:
        print("\nAYRISTIRMA HATASI")
        print("Alan:", name)
        print("Islem indeksi:", start_index)
        print("Bulunan aday:", len(candidates))

        print("\nSonraki pickle islemleri:")

        for debug_op, debug_arg, _ in ops[
            start_index + 1:start_index + 45
        ]:
            if debug_op.name in BYTE_OPS:
                print(
                    debug_op.name,
                    "byte sayisi:",
                    len(debug_arg)
                )
            else:
                print(
                    debug_op.name,
                    repr(debug_arg)[:65]
                )

        raise RuntimeError(
            f"{name} verisi cozumlenemedi."
        )

    values = struct.unpack(
        "<" + "d" * size,
        candidates[0]
    )

    if not all(math.isfinite(v) for v in values):
        raise RuntimeError(
            f"{name}: gecersiz sayisal deger"
        )

    return values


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

        if not (literal or reference):
            continue

        values = extract_values(i, name, size)
        records[name].append(values)


print("\nALAN SAYILARI")
print("-" * 45)

for name, values in records.items():
    print(f"{name}: {len(values)}")

    if len(values) != 115:
        raise RuntimeError(
            f"{name}: 115 kayit bekleniyordu."
        )


rows = []

for i in range(115):

    x, y = records["position"][i]
    yaw = records["yaw"][i][0]

    action_0, action_1 = records["action"][i]
    angle = records["action_angle"][i]
    state = records["state"][i]

    if not (
        abs(state[0] - x) < 0.0001
        and abs(state[1] - y) < 0.0001
        and abs(state[2] - yaw) < 0.0001
    ):
        raise RuntimeError(
            f"Step {i}: state uyumsuz"
        )

    rows.append([
        i,
        x,
        y,
        yaw,
        action_0,
        action_1,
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
print("Ilk satir:", rows[0])
print("Son satir:", rows[-1])
print("CSV:", OUTPUT)
print("NOT: Veriler henuz egitim icin tam dogrulanmadi.")

