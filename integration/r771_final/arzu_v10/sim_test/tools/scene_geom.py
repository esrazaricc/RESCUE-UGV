"""Senaryo nesnelerinin geometrisi: kazazede gercek merkezi (yalnizca degerlendirme), ortucu pozlari, ayak izleri."""
import math

from scene import HUMANS, Scene, body_frame, pose_geom

DECOYS = Scene.DECOYS
BLOCKS = Scene.BLOCK_SIZES
OCCS = Scene.OCC_SIZES


def victim_gt(v):
    f = body_frame(v["kind"], v["x"], v["y"], v["yaw"], v["pose"])
    g = pose_geom(v["kind"], v["pose"])
    cx, cy = (f["foot"][0] + f["head"][0]) / 2, (f["foot"][1] + f["head"][1]) / 2
    return {"id": v["id"], "kind": v["kind"], "pose": v["pose"], "center": [cx, cy, g["height"] / 2],
            "foot": list(f["foot"]), "head": list(f["head"]), "axis": list(f["axis"]), "length_m": f["length"],
            "height_m": g["height"], "width_m": f["width"], "clothing": HUMANS[v["kind"]]["clothing"],
            "occluders": [list(o) for o in v.get("occluders", [])]}


def occluder_poses(v):
    """Ortucu nesnelerin dunya pozlari: (tur, idx, x, y, z, yaw, tilt, boyut)."""
    f = body_frame(v["kind"], v["x"], v["y"], v["yaw"], v["pose"])
    ax = f["axis"]
    yaw = math.atan2(ax[1], ax[0])
    out = []
    for o in v.get("occluders", []):
        t = o[2]
        px, py = f["foot"][0] + t * f["length"] * ax[0], f["foot"][1] + t * f["length"] * ax[1]
        if o[0] == "block":
            sz = BLOCKS[o[1] % len(BLOCKS)]
            out.append(("block", o[1], px, py, sz[2] / 2 - 0.02, yaw, 0.0, sz))
        else:
            sz = OCCS[o[1] % len(OCCS)]
            out.append(("plate", o[1], px, py, o[3], yaw, o[4], sz))
    return out


def _seg(cx, cy, yaw, half, step=0.25):
    n = max(1, int(2 * half / step))
    return [(cx + (-half + 2 * half * k / n) * math.cos(yaw), cy + (-half + 2 * half * k / n) * math.sin(yaw))
            for k in range(n + 1)]


def object_footprints(s):
    """(ad, noktalar, yaricap) listesi: carpisma denetimi ve onizleme icin."""
    fps = []
    for v in s["victims"]:
        f = body_frame(v["kind"], v["x"], v["y"], v["yaw"], v["pose"])
        pts = [(f["foot"][0] + t * f["length"] * f["axis"][0], f["foot"][1] + t * f["length"] * f["axis"][1])
               for t in [k / 8 for k in range(9)]]
        fps.append((f"victim:{v['id']}", pts, 0.35))
        for kind, idx, px, py, pz, yaw, tilt, sz in occluder_poses(v):
            fps.append((f"occ:{kind}{idx}", _seg(px, py, yaw, sz[0] / 2), sz[1] / 2))
    for idx, x, y, yaw in s["decoys"]:
        sx, sy, sz, t = DECOYS[idx]
        fps.append((f"decoy{idx}_{t}K", [(x, y)], math.hypot(sx, sy) / 2))
    for kind, x, y, yaw in s["likes"]:
        pts = [(x - u * math.sin(yaw), y + u * math.cos(yaw)) for u in (0.2, 0.6, 1.0, 1.4)]
        fps.append((f"like:{kind}", pts, 0.3))
    return fps
