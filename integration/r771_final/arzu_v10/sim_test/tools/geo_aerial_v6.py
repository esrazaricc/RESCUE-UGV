#!/usr/bin/env python3
"""V6 geometrik lokalizasyon (IHA): derinlik kaynagi 'kutunun tum pikselleri' (V5) ve 'eslesen termal bolgenin gecerli
derinlik pikselleri' (V6) karsilastirmasi. Veri: dataset_hava_v4 test (133 kare). 640 model (priority 1) adaylari
gercek kutuyla eslenir; map konumu iki derinlik kaynagiyla hesaplanir, gercek govde merkezine (scenes.jsonl) yatay hata.
Kategoriler: ortulme (acik / kismi / levha), 2 m icinde sicak nesne (decoy/like) var mi, kutudaki derinlik yayilimi
(arka plan karisimi gostergesi: kutu derinlik p90-p10 > 0.5 m)."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
import perception_runtime as prt  # noqa: E402
from aerial_cascade import AerialCascade  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = Path(a.data)
    man = [m for m in json.load(open(data / "dataset_hava_v4/manifest.json")) if m["split"] == "test"]
    scenes = {}
    for f in (data / "data/raw").glob("*/scenes.jsonl"):
        for line in open(f):
            s = json.loads(line)
            scenes[s["scene"]] = s
    cas = AerialCascade(ROOT / "aerial_cascade_config.json")
    st = cas.cfg["localization"]["static_tf_map_from_optical"]
    cas.loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    rows = []
    for k, m in enumerate(man):
        img = data / "dataset_hava_v4/test_yeni/images" / Path(m["file"]).name
        base = img.parent.parent
        rgb = prt.load_rgb_png(img)
        th = prt.load_thermal_png_centikelvin(base / "thermal" / img.name)
        d = prt.load_depth_png_mm_as_m(base / "depth" / img.name)
        s = (k + 1) * 1_000_000_000
        o = cas.verify.infer("aerial", s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns={"rgb": s, "thermal": s, "depth": s})
        D = d.astype(np.float32, copy=True)
        D[~np.isfinite(D) | (D <= 0)] = np.nan
        sc = scenes.get(m["scene"], {})
        hum = {f'{h["kind"]}#{h["idx"]}': h for h in sc.get("humans", [])}
        hot = [(x["x"], x["y"]) for x in sc.get("decoys", [])] + [(x["x"], x["y"]) for x in sc.get("likes", [])]
        used = set()
        for c in [c for c in o["candidates"] if c["priority"] == 1]:
            cx, cy = (c["bbox_xyxy"][0] + c["bbox_xyxy"][2]) / 2, (c["bbox_xyxy"][1] + c["bbox_xyxy"][3]) / 2
            hit = None
            for j, b in enumerate(m["boxes"]):
                x0, y0, x1, y1 = b["bbox"]
                if j not in used and x0 - 5 <= cx <= x1 + 5 and y0 - 5 <= cy <= y1 + 5:
                    hit = j
                    break
            if hit is None:
                continue
            used.add(hit)
            h = hum.get(m["boxes"][hit]["who"])
            if h is None:
                continue
            pm, _ = cas._locate(c, s, D, th)
            pb, _ = cas._locate(c, s, D, None)
            if pm is None or pb is None:
                continue
            g = h["center"]
            em = math.hypot(pm["xyz_m"][0] - g[0], pm["xyz_m"][1] - g[1])
            eb = math.hypot(pb["xyz_m"][0] - g[0], pb["xyz_m"][1] - g[1])
            x0, y0, x1, y1 = [int(round(v)) for v in c["bbox_xyxy"]]
            reg = D[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
            reg = reg[np.isfinite(reg)]
            spread = float(np.percentile(reg, 90) - np.percentile(reg, 10)) if reg.size else 0.0
            near_hot = any(math.hypot(g[0] - x, g[1] - y) <= 2.0 for x, y in hot)
            rows.append({"frame": m["id"], "who": m["boxes"][hit]["who"], "occlusion": h.get("occlusion", "acik"),
                         "near_hot_object": near_hot, "box_depth_spread_m": round(spread, 3),
                         "err_mask_m": round(em, 3), "err_box_m": round(eb, 3), "depth_src": pm.get("depth_pixels"),
                         "range_mask_m": pm["range_m"], "range_box_m": pb["range_m"]})

    def summ(sel):
        if not sel:
            return None
        em = np.array([r["err_mask_m"] for r in sel]); eb = np.array([r["err_box_m"] for r in sel])
        return {"n": len(sel), "box_median": round(float(np.median(eb)), 3), "box_p90": round(float(np.percentile(eb, 90)), 3),
                "mask_median": round(float(np.median(em)), 3), "mask_p90": round(float(np.percentile(em, 90)), 3),
                "mask_better_fraction": round(float(np.mean(em < eb - 1e-3)), 3),
                "mask_worse_fraction": round(float(np.mean(em > eb + 1e-3)), 3)}
    res = {"note": __doc__.strip().splitlines()[0], "all": summ(rows),
           "by_occlusion": {k: summ([r for r in rows if r["occlusion"] == k]) for k in sorted({r["occlusion"] for r in rows})},
           "near_hot_object": summ([r for r in rows if r["near_hot_object"]]),
           "background_mixing_box_spread_gt_0.5m": summ([r for r in rows if r["box_depth_spread_m"] > 0.5]),
           "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
