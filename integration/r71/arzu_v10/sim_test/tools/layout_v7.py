#!/usr/bin/env python3
"""V7 sahne yerlesimi: koridor secimi (sonuca bakilmadan, ilk uygun aday), carpisma denetimi, plan goruntusu.
  python layout_v7.py  -> sim_test/plans/V7_layout.json, plans/V7_<W>.png
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traj  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402
from scenarios_v7 import (DISTRACTOR, DISTS, VIEWS, WORLD_VICTIMS, approach_cmds, find_corridors,  # noqa: E402
                          victim_for_view, wall_pose)
from scene_geom import victim_gt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, LIM = 0.1, 15.0


def seg_point(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def main():
    layout = {}
    for w, vics in WORLD_VICTIMS.items():
        hmap = np.load(ROOT / f"maps/{w}_height.npy")
        used = []
        for s in SCENARIOS[w]["starts"].values():
            used += [victim_gt(v)["center"][:2] for v in s["victims"]] + [(x, y) for _, x, y, _ in s.get("likes", [])]
        used += [wv["center"][:2] for wv in SCENARIOS[w]["world_victims"]]
        cands, free = find_corridors(w, used, hmap)
        chosen = []
        # sonuca bakilmadan: adaylar dunya adina bagli sabit tohumla karistirilir (koselere yigilmayi onler)
        import zlib
        order = np.random.default_rng(zlib.crc32(f"V7_{w}".encode())).permutation(len(cands))
        for x, y, ang in [cands[i] for i in order]:
            u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
            far = (x - 8.6 * u[0], y - 8.6 * u[1])
            ok = True
            for (x2, y2, u2, far2) in chosen:
                if (math.hypot(x - x2, y - y2) < 7.0 or seg_point((x2, y2), (x, y), far) < 2.5
                        or seg_point((x, y), (x2, y2), far2) < 2.5):
                    ok = False
            if ok:
                chosen.append((x, y, u, far))
            if len(chosen) == 2:
                break
        if len(chosen) < 2:
            raise SystemExit(f"{w}: koridor bulunamadi")
        # sicak dikkat dagitici: once ilk, sonra ikinci kazazedenin yaninda (2.2-4.2 m yanal), bos (0.7 m) ve diger
        # koridordan >= 2 m
        dpos, u = None, chosen[0][2]
        for ci in (0, 1):
            x, y, u, far = chosen[ci]
            lat = (-u[1], u[0])
            for off in (2.2, 2.6, 3.0, 3.4, 3.8, 4.2):
                for s in (1.0, -1.0):
                    p = (x + s * off * lat[0], y + s * off * lat[1])
                    if free(p[0], p[1], 0.7) and seg_point(p, chosen[1 - ci][:2], chosen[1 - ci][3]) >= 2.0:
                        dpos = p
                        break
                if dpos:
                    break
            if dpos:
                break
        wl = {"distractor": {"kind": DISTRACTOR[w], "x": round(dpos[0], 3), "y": round(dpos[1], 3),
                             "yaw": round(math.atan2(u[1], u[0]), 6)} if dpos else None, "victims": []}
        for (vid, kind, pose), (x, y, u, far) in zip(vics, chosen):
            cmds, tags = approach_cmds((x, y), u)
            ent = {"id": vid, "kind": kind, "pose": pose, "center": [x, y], "approach_unit": [round(u[0], 6), round(u[1], 6)],
                   "start": [round(x - 8.6 * u[0], 3), round(y - 8.6 * u[1], 3), round(math.atan2(u[1], u[0]), 6)],
                   "cmds": cmds, "tags": tags, "views": {}}
            for view in VIEWS:
                v = victim_for_view(vid, kind, pose, (x, y), u, view)
                g = victim_gt(v)
                ent["views"][view] = {"victim": v, "center_gt": g["center"],
                                      "wall": wall_pose(v, (x, y), u) if view == "ortulu" else None}
            tr = traj.generate(tuple(ent["start"]), cmds)
            ent["kinematic_check"] = traj.check_limits(tr)
            # carpisma: harita + diger kazazede + dikkat dagitici + levha (robot yaricapi 0.45 m)
            coll = 0
            for t, px, py, th in tr[::20]:
                if not free(px, py, 0.45):
                    coll += 1
                obst = [(c[0], c[1], 1.0) for c in chosen if (c[0], c[1]) != (x, y)]
                if dpos:
                    obst.append((dpos[0], dpos[1], 0.9))
                for ox, oy, r in obst:
                    if math.hypot(px - ox, py - oy) < 0.45 + r:
                        coll += 1
                wp = ent["views"]["ortulu"]["wall"]
                if math.hypot(px - wp["x"], py - wp["y"]) < 0.45 + 0.6:
                    coll += 1
            ent["collisions"] = coll
            wl["victims"].append(ent)
        layout[w] = wl
        # onizleme
        img = cv2.imread(str(ROOT / f"maps/{w}_rgb.png"))
        n = img.shape[0]
        px_ = lambda a, b: (int((a + LIM) / RES), int(n - 1 - (b + LIM) / RES))  # noqa: E731
        for ent in wl["victims"]:
            cx, cy = ent["center"]
            cv2.circle(img, px_(cx, cy), 9, (0, 0, 255), 2)
            for d in DISTS:
                u = ent["approach_unit"]
                cv2.circle(img, px_(cx - d * u[0], cy - d * u[1]), 4, (0, 255, 0), -1)
            wp = ent["views"]["ortulu"]["wall"]
            cv2.circle(img, px_(wp["x"], wp["y"]), 5, (255, 255, 0), -1)
        if dpos:
            cv2.circle(img, px_(*dpos), 7, (0, 165, 255), 2)
        cv2.imwrite(str(ROOT / f"plans/V7_{w}.png"), cv2.resize(img, (n * 2, n * 2), interpolation=cv2.INTER_NEAREST))
        print(w, [(e["id"], e["center"], e["approach_unit"], e["collisions"], e["kinematic_check"]["ok"])
                  for e in wl["victims"]], "distractor", wl["distractor"])
    json.dump(layout, open(ROOT / "plans/V7_layout.json", "w"), indent=1)


if __name__ == "__main__":
    main()
