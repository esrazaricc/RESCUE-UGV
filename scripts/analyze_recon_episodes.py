
import pickletools
import csv
from pathlib import Path

BASE = Path.home() / "rescue_ugv/data/recon"
EPISODES = BASE / "episodes"
OUTPUT = BASE / "episodes_analysis.csv"

files = sorted(EPISODES.glob("*.data.pickle"))

results = []

print("RECON COKLU BOLUM ANALIZI")
print("-" * 65)

for source in files:
    counts = {
        "image": 0,
        "action": 0,
        "action_angle": 0,
        "position": 0,
        "state": 0,
        "yaw": 0,
    }

    memo = {}
    memo_index = 0
    previous_string = None
    jpeg_count = 0

    try:
        for op, arg, _ in pickletools.genops(source.read_bytes()):
            name = op.name

            if name in ("SHORT_BINUNICODE", "BINUNICODE"):
                previous_string = arg

                if arg in counts:
                    counts[arg] += 1

            elif name == "MEMOIZE":
                if previous_string is not None:
                    memo[memo_index] = previous_string

                memo_index += 1
                previous_string = None

            elif name in ("BINGET", "LONG_BINGET"):
                referenced = memo.get(arg)

                if referenced in counts:
                    counts[referenced] += 1

                previous_string = None

            else:
                previous_string = None

            if name in (
                "SHORT_BINBYTES",
                "BINBYTES",
                "BINBYTES8"
            ):
                if isinstance(arg, bytes):
                    if arg.startswith(b"\xff\xd8\xff"):
                        jpeg_count += 1

        n = counts["position"]

        valid = (
            n > 1
            and jpeg_count == n
            and all(
                counts[field] == n
                for field in counts
            )
        )

        status = "CANDIDATE" if valid else "CHECK"

        results.append({
            "episode": source.stem,
            "steps": n,
            "jpeg_count": jpeg_count,
            "action_count": counts["action"],
            "yaw_count": counts["yaw"],
            "status": status,
        })

        print(
            f"{source.name[:25]:25s} "
            f"steps={n:4d} "
            f"jpeg={jpeg_count:4d} "
            f"status={status}"
        )

    except Exception as exc:
        print(source.name, "ERROR:", str(exc))

        results.append({
            "episode": source.stem,
            "steps": 0,
            "jpeg_count": 0,
            "action_count": 0,
            "yaw_count": 0,
            "status": "ERROR",
        })


with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "episode",
            "steps",
            "jpeg_count",
            "action_count",
            "yaw_count",
            "status",
        ],
    )
    writer.writeheader()
    writer.writerows(results)

print("-" * 65)
print("Toplam bolum:", len(results))
print(
    "Aday bolum:",
    sum(r["status"] == "CANDIDATE" for r in results)
)
print("Rapor:", OUTPUT)
print("NOT: CANDIDATE tam veri dogrulamasi degildir.")
