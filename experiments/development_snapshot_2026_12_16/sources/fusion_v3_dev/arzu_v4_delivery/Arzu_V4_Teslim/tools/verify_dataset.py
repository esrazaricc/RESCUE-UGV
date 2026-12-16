#!/usr/bin/env python3
"""V4 veri ayrımı denetimi -> reports/veri_denetimi_v4.json (başarısızsa çıkış kodu 1).

Görüntü düzeyi : piksel SHA-256 ve 80x60 gri ortalama mutlak fark (<= 3 = neredeyse aynı)
   - V4 eğitim seti (dataset_v4_egitim train+val)  <->  eski test, yeni test (kara)
   - yeni test <-> eski test
   - hava: yeni hava test <-> V3 hava eğitim/val ve eski hava testi; yeni val <-> yeni test
Dünya düzeyi   : dünya D yalnız yeni testte; eğitim/val yalnız Sevde'nin dünyasında; V3 eğitiminde de Sevde dışı dünya yok
Sahne düzeyi   : bir sahneden hem eğitim/val hem test görüntüsü yok; V4 sahne kimlikleri V3'tekilerle çakışmaz;
                 Sevde dünyasında her sahnenin insanları ve nesneleri kendi bölümünün hücrelerinde (V3 ile aynı hücre
                 ayrımı: eğitim hücresi hiçbir sürümde test olmadı); test-yalnız türler eğitim/val sahnelerinde yok
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from build_dataset import NEAR_DUP_MAD, min_mad
from collect import SPLIT_KINDS, SPLITS, cell_of
from paths import ROOT, V3_PROJECT
from scene import LIKE_OBJECTS

TEST_ONLY_KINDS = set(SPLIT_KINDS["test"]) - set(SPLIT_KINDS["train"]) - set(SPLIT_KINDS["val"])
TEST_ONLY_LIKES = {k for k, v in LIKE_OBJECTS.items() if v[1] == ("test",)}


def imgs(d):
    d = Path(d)
    return sorted(d.glob("*.png")) + sorted(d.glob("*.jpg"))


def sha(p):
    return hashlib.sha256(np.ascontiguousarray(cv2.imread(str(p), cv2.IMREAD_COLOR)).tobytes()).hexdigest()


def thumb(p):
    return cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)


def cross(a, b):
    sa, sb = {sha(p) for p in a}, {sha(p) for p in b}
    m = min_mad([thumb(p) for p in a], [thumb(p) for p in b])
    return {"ayni_piksel": len(sa & sb), "neredeyse_ayni": int((m <= NEAR_DUP_MAD).sum()),
            "en_kucuk_fark": round(float(m.min()), 3) if len(m) else None, "a": len(a), "b": len(b)}


def scene_objects(p):
    pts = [("insan_merkez", h["kind"], *h["center"]) for h in p["humans"]]
    pts += [("sicak_kutu", "", d["x"], d["y"]) for d in p["decoys"]]
    pts += [("benzer", l["kind"], l["x"], l["y"]) for l in p["likes"]]
    return pts


def main():
    fails, rep = [], {}
    K, V3K = ROOT / "dataset_kara_v4", V3_PROJECT / "dataset_kara"
    train = imgs(ROOT / "dataset_v4_egitim/train/images") + imgs(ROOT / "dataset_v4_egitim/val/images")
    old_t, new_t = imgs(V3K / "test/images"), imgs(K / "test_yeni/images")
    rep["kara_goruntu"] = {
        "v4_egitim__eski_test": cross(train, old_t),
        "v4_egitim__yeni_test": cross(train, new_t),
        "yeni_test__eski_test": cross(new_t, old_t),
    }
    for k, v in rep["kara_goruntu"].items():
        if v["ayni_piksel"] or v["neredeyse_ayni"]:
            fails.append(f"kara {k}: {v}")
    H, V3H = ROOT / "dataset_hava_v4", V3_PROJECT / "dataset_hava"
    v3h = imgs(V3H / "train/images") + imgs(V3H / "val/images")
    rep["hava_goruntu"] = {
        "yeni_test__v3_egitim_val": cross(imgs(H / "test_yeni/images"), v3h),
        "yeni_test__eski_test": cross(imgs(H / "test_yeni/images"), imgs(V3H / "test/images")),
        "yeni_val__yeni_test": cross(imgs(H / "val/images"), imgs(H / "test_yeni/images")),
    }
    for k, v in rep["hava_goruntu"].items():
        if v["ayni_piksel"]:
            fails.append(f"hava {k}: {v}")
    # ---- dünya düzeyi
    man = json.loads((K / "manifest.json").read_text())
    hman = json.loads((H / "manifest.json").read_text())
    worlds = Counter((m["dataset_split"], m["world"]) for m in man + hman)
    rep["dunya_bolum"] = {f"{s}|{w}": n for (s, w), n in sorted(worlds.items())}
    for (s, w), n in worlds.items():
        if w != "sevde" and not s.startswith("test"):
            fails.append(f"görülmemiş dünya {w} eğitim/val'de: {s} {n}")
    v3_worlds = {m["world"] for m in json.loads((V3K / "manifest.json").read_text()) if m["dataset_split"] != "test"}
    rep["v3_egitim_dunyalari"] = sorted(v3_worlds)
    if v3_worlds - {"sevde"}:
        fails.append(f"V3 eğitiminde Sevde dışı dünya: {v3_worlds}")
    # ---- sahne düzeyi
    sc_split = {}
    for m in man + hman:
        s = "test" if m["dataset_split"].startswith("test") else "egitim_val"
        sc_split.setdefault(m["scene"], set()).add(s)
    mixed = [k for k, v in sc_split.items() if len(v) > 1]
    rep["hem_egitim_hem_test_goruntusu_olan_sahne"] = len(mixed)
    if mixed:
        fails.append(f"sahne karışık: {mixed[:5]}")
    v3_scenes = {m["scene"] for m in json.loads((V3K / "manifest.json").read_text())}
    v3_scenes |= {m["scene"] for m in json.loads((V3H / "manifest.json").read_text())}
    ov = set(sc_split) & v3_scenes
    rep["v3_ile_ortak_sahne_kimligi"] = len(ov)
    if ov:
        fails.append(f"V3 ile ortak sahne: {sorted(ov)[:5]}")
    bad_cell, bad_kind, n_sc = [], [], 0
    for run in ("v4_normal", "v4_karanlik"):
        f = ROOT / "data/raw" / run / "scenes.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            p = json.loads(line)
            n_sc += 1
            for typ, kind, x, y in scene_objects(p):
                if SPLITS[cell_of(x, y)] != p["split"]:
                    bad_cell.append((p["scene"], typ, kind, round(x, 2), round(y, 2)))
            for typ, kind, x, y in scene_objects(p):
                if p["split"] != "test" and (kind in TEST_ONLY_KINDS or kind in TEST_ONLY_LIKES):
                    bad_kind.append((p["scene"], kind))
    rep["sevde_v4_sahne_sayisi"] = n_sc
    rep["bolum_hucresi_disinda_insan_veya_nesne"] = len(bad_cell)
    rep["egitim_val_sahnesinde_test_yalniz_tur"] = len(bad_kind)
    rep["test_yalniz_turler"] = sorted(TEST_ONLY_KINDS | TEST_ONLY_LIKES)
    if bad_cell:
        fails.append(f"bölüm hücresi dışında insan/nesne: {bad_cell[:5]}")
    if bad_kind:
        fails.append(f"test-yalnız tür eğitimde: {bad_kind[:5]}")
    names = {p.name.split("v3e_", 1)[-1] for p in train}
    rep["egitimde_eski_test_dosya_adi"] = len(names & {p.name for p in old_t})
    rep["egitimde_yeni_test_dosya_adi"] = len(names & {p.name for p in new_t})
    if rep["egitimde_eski_test_dosya_adi"] or rep["egitimde_yeni_test_dosya_adi"]:
        fails.append("eğitimde test dosya adı")
    rep["sonuc"] = "GECTI" if not fails else "BASARISIZ"
    rep["hatalar"] = fails
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/veri_denetimi_v4.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
