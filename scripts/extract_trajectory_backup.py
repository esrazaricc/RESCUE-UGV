
import csv
import pickletools
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path.home() / "rescue_ugv/data/recon"
SOURCE = BASE / "sample_000000000000.data.pickle"

# Dosyayi calistirmadan pickle islemlerini oku
ops = list(pickletools.genops(SOURCE.read_bytes()))

# Step ve observation sozluklerini ayirt etmek icin
# her birinin sonlandigi islemi kontrol ediyoruz.
positions = []
current = None
inside_observation = False

for i, (op, arg, pos) in enumerate(ops):
    if op.name in ("SHORT_BINUNICODE", "BINUNICODE"):
        if arg == "observation":
            inside_observation = True
        elif arg == "position" and inside_observation:
            current = "position"

    # NumPy dizilerindeki aday iki float64 degeri
    if current == "position" and op.name in (
        "BINBYTES", "SHORT_BINBYTES"
    ):
        if isinstance(arg, bytes) and len(arg) == 16:
            x, y = struct.unpack("<dd", arg)
            positions.append((x, y))
            current = None

print("Bulunan aday konum sayisi:", len(positions))

if not positions:
    raise SystemExit("Konum bulunamadi. Ayrisici gelistirilmeli.")

# Aday koordinatlari CSV'ye yaz
csv_path = BASE / "recon_trajectory_candidate.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["index", "x", "y"])
    for i, (x, y) in enumerate(positions):
        writer.writerow([i, x, y])

xs = [p[0] for p in positions]
ys = [p[1] for p in positions]

plt.figure(figsize=(8, 6))
plt.plot(xs, ys, marker=".", markersize=3)
plt.scatter(xs[0], ys[0], label="Baslangic")
plt.scatter(xs[-1], ys[-1], label="Bitis")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("RECON - Aday Robot Trajektorisi")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

plot_path = BASE / "recon_trajectory_candidate.png"
plt.savefig(plot_path, dpi=160)

print("CSV:", csv_path)
print("Grafik:", plot_path)
print("UYARI: Konumlar henuz tam yapisal olarak dogrulanmadi.")

