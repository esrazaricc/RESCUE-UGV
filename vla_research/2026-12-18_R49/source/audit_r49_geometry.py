import sys, json, math, hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import distance_transform_edt, label

H = Path.home()
WORLD = H / "R30_blt2p4ip/test.sdf"
HELPERS = H / "R27_VLA"
OUT = H / "R49_GEOMETRY_AUDIT"

EXPECTED = "c6321b9b54f718e420a5c9417140be104190117a9a32895cc665472578b08e6f"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

if not WORLD.is_file():
    raise SystemExit("WORLD_MISSING")

actual = sha(WORLD)
if actual != EXPECTED:
    raise SystemExit("BASE_WORLD_HASH_MISMATCH " + actual)

sys.path.insert(0, str(HELPERS))
from build_map import build, R, O
from enkaz import pose, center

doc = ET.parse(WORLD)
w = doc.find("world")
robot = pose(w.find("model[@name='rescue_ugv']"))

victims = [
    m for m in w.findall("model")
    if m.get("name", "").startswith("victim_")
]
covers = [
    m.get("name") for m in w.findall("model")
    if m.get("name", "").startswith("collapsed_cover_")
]

debris = [
    m.get("name") for m in w.findall("model")
    if m.get("name", "").startswith(
        ("a1_", "a2_rubble_", "a2_center_large_")
    )
]

OUT.mkdir(parents=True, exist_ok=True)
grid = build(WORLD, OUT)
clear = distance_transform_edt(grid == 0) * R

structure = np.ones((3, 3), dtype=np.uint8)
cc65, _ = label(clear >= 0.65, structure=structure)
cc110, _ = label(clear >= 1.10, structure=structure)

def cell(p):
    x = int((p[0] - O) / R)
    y = int((p[1] - O) / R)
    if not (0 <= x < grid.shape[1] and 0 <= y < grid.shape[0]):
        return None
    return x, y

def ray_clear(a, b, ignore_end=0.55):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dist = float(np.linalg.norm(b-a))
    n = max(2, int(dist / (R*0.5)))

    for t in np.linspace(0, 1, n):
        if dist*(1-t) < ignore_end:
            continue
        c = cell(a + (b-a)*t)
        if c is None:
            return False
        x, y = c
        if grid[y, x] > 0:
            return False
    return True

start = cell(robot[:2])
if start is None:
    raise SystemExit("ROBOT_START_OUTSIDE_MAP")

sx, sy = start
start65 = cc65[sy, sx]
start110 = cc110[sy, sx]

def ring_info(p):
    visible = 0
    narrow = 0

    for angle in np.linspace(0, 2*math.pi, 24, endpoint=False):
        q = np.asarray(p) + 2.2*np.array([
            math.cos(angle), math.sin(angle)
        ])
        c = cell(q)
        if c is None:
            continue

        x, y = c
        if clear[y, x] < 0.65 or cc65[y, x] != start65:
            continue

        if ray_clear(q, p):
            visible += 1
            if cc110[y, x] != start110:
                narrow += 1

    return visible, narrow

truth = []
for m in victims:
    p = center(m, WORLD)
    blocked = not ray_clear(robot[:2], p)
    ring, narrow = ring_info(p)

    row = {
        "id": m.get("name"),
        "xy": list(map(float, p)),
        "ground_view_blocked_from_start": blocked,
        "reachable_visible_observation_points": ring,
        "narrow_component_points": narrow
    }
    truth.append(row)

print("\n===== MEVCUT KAZAZEDELER =====")
for x in truth:
    print(json.dumps(x, ensure_ascii=False))

# New candidate positions: free, hidden from initial ground viewpoint,
# but reachable from at least three visible observation points.
hidden = []
narrow_candidates = []
open_candidates = []

existing = [np.array(x["xy"]) for x in truth]

for y in range(20, grid.shape[0]-20, 8):
    for x in range(20, grid.shape[1]-20, 8):
        if clear[y, x] < 0.45:
            continue

        p = np.array([
            O+(x+0.5)*R,
            O+(y+0.5)*R
        ])

        distance = float(np.linalg.norm(p-np.asarray(robot[:2])))
        if not 3.5 <= distance <= 19.0:
            continue

        if any(np.linalg.norm(p-v) < 2.5 for v in existing):
            continue

        ring, narrow = ring_info(p)
        if ring < 3:
            continue

        row = {
            "xy": [round(float(v), 3) for v in p],
            "distance_m": round(distance, 2),
            "clearance_m": round(float(clear[y, x]), 2),
            "observation_points": ring,
            "narrow_component_points": narrow
        }

        if not ray_clear(robot[:2], p):
            hidden.append(row)
            if narrow > 0:
                narrow_candidates.append(row)
        else:
            open_candidates.append(row)

hidden.sort(key=lambda a: (-a["observation_points"], a["distance_m"]))
narrow_candidates.sort(
    key=lambda a: (-a["observation_points"], a["distance_m"])
)
open_candidates.sort(key=lambda a: a["distance_m"])

report = {
    "world_sha256": actual,
    "robot_xy": robot[:2],
    "victim_results": truth,
    "hidden_candidates": hidden[:15],
    "narrow_candidates": narrow_candidates[:15],
    "open_candidates": open_candidates[:10],
    "nav2_footprint_reference_m": [1.14, 1.12],
    "clearance_thresholds_m": [0.65, 1.10],
    "note": "Offline 2D geometry proxy; not a Nav2 path or camera detection proof."
}

(OUT/"R49_GEOMETRY.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n===== ENKAZ =====")
print("COVERS:", covers)
print("DEBRIS MODELS:", len(debris))
print("EXISTING VICTIMS:", len(victims))

print("\n===== HIDDEN CANDIDATES =====")
for x in hidden[:10]:
    print(x)

print("\n===== NARROW CANDIDATES =====")
for x in narrow_candidates[:10]:
    print(x)

print("\n===== OPEN CANDIDATES =====")
for x in open_candidates[:5]:
    print(x)

print("\nR49_GEOMETRY_AUDIT_COMPLETE")
print("REPORT:", OUT/"R49_GEOMETRY.json")
