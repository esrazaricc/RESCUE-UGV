
import pickletools
import struct
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path.home() / "rescue_ugv/data/recon"
SOURCE = BASE / "sample_000000000000.data.pickle"

# Pickle dosyasini calistirmadan islemlerini oku
ops = list(pickletools.genops(SOURCE.read_bytes()))

positions = []

# Onceki analizde position anahtarinin memo ID'si 73 bulundu.
POSITION_MEMO = 73

key_ops = ("SHORT_BINUNICODE", "BINUNICODE")
ref_ops = ("BINGET", "LONG_BINGET")
byte_ops = ("BINBYTES", "SHORT_BINBYTES")

for i, (op, arg, pos) in enumerate(ops):

    is_first = op.name in key_ops and arg == "position"

    is_reference = (
        op.name in ref_ops and arg == POSITION_MEMO
    )

    if not (is_first or is_reference):
        continue

    candidates = []

    for next_op, value, _ in ops[i + 1:i + 30]:

        if next_op.name in byte_ops:
            if isinstance(value, bytes) and len(value) == 16:
                candidates.append(value)

        if next_op.name == "BUILD":
            break

    if len(candidates) != 1:
        raise RuntimeError(
            f"Position kaydi cozumlenemedi: {i}, "
            f"aday sayisi={len(candidates)}"
        )

    x, y = struct.unpack("<dd", candidates[0])

    if not (math.isfinite(x) and math.isfinite(y)):
        raise RuntimeError("Gecersiz koordinat bulundu.")

    positions.append((x, y))

print("Bulunan konum sayisi:", len(positions))

if len(positions) != 115:
    raise RuntimeError(
        f"115 konum bekleniyordu, {len(positions)} bulundu."
    )

# Daha once buldugumuz ilk konumla karsilastir
assert abs(positions[0][0] - (-115.98097229)) < 0.001
assert abs(positions[0][1] - (-46.88126755)) < 0.001

# CSV dosyasi olustur
csv_path = BASE / "recon_trajectory_candidate.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "x", "y"])

    for step, (x, y) in enumerate(positions):
        writer.writerow([step, x, y])

# Robotun hareket yolunu ciz
xs = [p[0] for p in positions]
ys = [p[1] for p in positions]

plt.figure(figsize=(8, 6))

plt.plot(xs, ys, marker=".", markersize=3)
plt.scatter(xs[0], ys[0], label="Baslangic")
plt.scatter(xs[-1], ys[-1], label="Bitis")

plt.xlabel("X konumu")
plt.ylabel("Y konumu")
plt.title("RECON - Aday Robot Trajektorisi")

plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

plot_path = BASE / "recon_trajectory_candidate.png"

plt.savefig(plot_path, dpi=160)
plt.close()

print("Ilk konum:", positions[0])
print("Son konum:", positions[-1])
print("CSV:", csv_path)
print("Grafik:", plot_path)

print("UYARI: Trajektori yapisal olarak henuz tam dogrulanmadi.")
