#!/usr/bin/env python3
"""V4 veri setleri (V2/V3 veri setlerine YAZMAZ; onları yalnız okur).

dataset_kara_v4/
  train/, val/     YENİ eğitim/val örnekleri (V4 toplaması; Sevde'nin dünyası, train/val hücreleri)
  test_yeni/       YENİ BAĞIMSIZ TEST (Sevde'nin dünyası test hücreleri + hiç kullanılmamış dünya D)
                   termal (16-bit, x0.01 K) ve derinlik (16-bit mm) dosyaları füzyon değerlendirmesi için yanında
  (eski test = V3 projesindeki dataset_kara/test; değiştirilmez, yalnız okunur)
dataset_v4_egitim/  V4 eğitimi = V3'ün eğitim seti (dataset_v3_egitim: V2 train/val + V3 train/val) + yeni train/val.
                    Eski test ve yeni test eğitime GİRMEZ.
dataset_hava_v4/
  val/, test_yeni/ hava kamerası yeni val (füzyon eşikleri) ve yeni bağımsız test (termal + derinlik yanında)

Ayrım kuralları:
  1. Bölüm = sahnenin hücre bölümü (V3 ile aynı SPLIT_SEED: eğitim hücreleri V3'te de eğitimdi, test hücreleri testti).
     Dünya D yalnız yeni testte. carlos/carlos_toz ve test-yalnız benzer nesne varyantları yalnız testte.
  2. Kara: yeni train/val kamerası, eski veya yeni test kamerasına < 1.0 m ve yön farkı < 45° ise atılır.
  3. Piksel SHA-256 ve 80x60 gri ortalama mutlak fark <= 3:
       yeni test  <-> tüm eğitim (V2 train/val/test/bagimsiz, V3 train/val, yeni train/val): test görüntüsü atılır
       yeni test  <-> eski test: yeni test görüntüsü atılır (iki test bağımsız kalsın)
       yeni train/val <-> eski test, yeni test: train/val görüntüsü atılır
  4. Kara: belirsiz etiketli (görünür insan < 20 px) görüntüler atılır. Hava: belirsiz kutu etikete yazılmaz.
"""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from paths import ROOT, V2_PROJECT, V3_PROJECT

RAW = ROOT / "data/raw"
RUNS = ("v4_normal", "v4_karanlik", "v4_dunyaD_sahra_esra_B2")
NEAR_DUP_MAD = 3.0


def load(kind):
    rows = {}
    for L in RUNS:
        f = RAW / L / kind / "meta.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "file" not in r:
                continue
            r["run"] = L
            r["path"] = RAW / L / r["file"]
            r["label_path"] = RAW / L / r["file"].replace("images", "labels").replace(".png", ".txt")
            rows[r["id"]] = r
    return list(rows.values())


def pixel_sha(p):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()


def thumb(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)


def min_mad(a_thumbs, b_thumbs, chunk=128):
    if not len(b_thumbs) or not len(a_thumbs):
        return np.full(len(a_thumbs), np.inf)
    B = np.stack(b_thumbs).reshape(len(b_thumbs), -1)
    best = []
    for i in range(0, len(a_thumbs), chunk):
        A = np.stack(a_thumbs[i:i + chunk]).reshape(-1, 1, B.shape[1])
        best.extend(np.abs(A - B[None]).mean(axis=2).min(axis=1))
    return np.array(best)


def imgs(d):
    return sorted(Path(d).glob("*.png")) + sorted(Path(d).glob("*.jpg"))


def training_images():
    """V4'ün eğitimde göreceği (veya V2/V3'ün görmüş olduğu) tüm eski görüntüler."""
    out = []
    for s in ("train", "val", "test", "bagimsiz"):
        out += imgs(V2_PROJECT / "dataset_v2" / s / "images")
    for s in ("train", "val"):
        out += imgs(V3_PROJECT / "dataset_kara" / s / "images")
    return out


def write_split(rows, dest, sensors=False):
    for sub in ("images", "labels") + (("thermal", "depth") if sensors else ()):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    for r in rows:
        shutil.copy2(r["path"], dest / "images" / r["path"].name)
        shutil.copy2(r["label_path"], dest / "labels" / r["label_path"].name)
        if sensors:
            for sub in ("thermal", "depth"):
                shutil.copy2(Path(str(r["path"]).replace("/images/", f"/{sub}/")), dest / sub / r["path"].name)


def ground_stats(rs):
    c = Counter()
    for r in rs:
        n = sum(1 for b in r["boxes"] if not b["uncertain"])
        c["goruntu"] += 1
        c["pozitif" if n else "negatif"] += 1
        c["kutu"] += n
        c[f"isik_{r['light']}"] += 1
        c[f"dunya_{r['world']}"] += 1
        if r.get("negative_type"):
            c[f"negatif_{r['negative_type']}"] += 1
        for b in r["boxes"]:
            if b["uncertain"]:
                continue
            c[f"kutu_{b['kind']}"] += 1
            for k in ("pose", "clothing", "occlusion", "visible_region"):
                if b.get(k):
                    c[f"kutu_{k}_{b[k]}"] += 1
            if b.get("yakin_grup"):
                c["kutu_yakin_grup"] += 1
    return dict(sorted(c.items()))


def build_ground(report):
    rows = load("ground")
    drop = Counter()
    rows = [r for r in rows if not r.get("uncertain") or drop.update([f"belirsiz_etiket_{r['split']}"])]
    test = [r for r in rows if r["split"] == "test"]
    tv = [r for r in rows if r["split"] != "test"]
    old_test_man = [m for m in json.loads((V3_PROJECT / "dataset_kara/manifest.json").read_text())
                    if m["dataset_split"] == "test"]
    old_test_paths = [V3_PROJECT / "dataset_kara" / m["image"] for m in old_test_man]
    # 2) kamera yakınlığı (yalnız Sevde dünyası; train/val yalnız orada)
    cams = [r["cam"] for r in test if r["world"] == "sevde"] + [m["cam"] for m in old_test_man
                                                                if m["world"] == "sevde"]
    tc = np.array([c[:2] for c in cams])
    tyaw = np.array([c[3] for c in cams])
    keep = []
    for r in tv:
        d = np.hypot(*(tc - np.array(r["cam"][:2])).T)
        dyaw = np.abs((tyaw - r["cam"][3] + np.pi) % (2 * np.pi) - np.pi)
        if np.any((d < 1.0) & (dyaw < np.radians(45))):
            drop[f"teste_yakin_kamera_{r['split']}"] += 1
            continue
        keep.append(r)
    tv = keep
    # 3) piksel SHA
    old_train = training_images()
    sha_train = {pixel_sha(p) for p in old_train}
    sha_oldtest = {pixel_sha(p) for p in old_test_paths}
    for r in test + tv:
        r["pix"] = pixel_sha(r["path"])
    seen, keep = set(), []
    for r in test:
        if r["pix"] in sha_train:
            drop["yenitest_egitim_verisiyle_ayni"] += 1
        elif r["pix"] in sha_oldtest:
            drop["yenitest_eski_testle_ayni"] += 1
        elif r["pix"] in seen:
            drop["yenitest_kendi_icinde_ayni"] += 1
        else:
            seen.add(r["pix"])
            keep.append(r)
    test = keep
    keep = []
    for r in tv:
        if r["pix"] in seen or r["pix"] in sha_oldtest or r["pix"] in sha_train:
            drop[f"ayni_piksel_{r['split']}"] += 1
            continue
        seen.add(r["pix"])
        keep.append(r)
    tv = keep
    # 4) neredeyse aynı
    th_train_old = [thumb(p) for p in old_train]
    th_oldtest = [thumb(p) for p in old_test_paths]
    tv_th = [thumb(r["path"]) for r in tv]
    m = np.minimum(min_mad([thumb(r["path"]) for r in test], th_train_old + tv_th),
                   min_mad([thumb(r["path"]) for r in test], th_oldtest))
    test = [r for r, mm in zip(test, m) if mm > NEAR_DUP_MAD or drop.update(["yenitest_egitime_veya_eski_teste_benzer"])]
    t_th = [thumb(r["path"]) for r in test]
    m = np.minimum(min_mad(tv_th, t_th), min_mad(tv_th, th_oldtest))
    tv = [r for r, mm in zip(tv, m) if mm > NEAR_DUP_MAD or drop.update([f"teste_benzer_{r['split']}"])]
    train = [r for r in tv if r["split"] == "train"]
    val = [r for r in tv if r["split"] == "val"]
    m = min_mad([thumb(r["path"]) for r in val], [thumb(r["path"]) for r in train])
    val = [r for r, mm in zip(val, m) if mm > NEAR_DUP_MAD or drop.update(["val_traine_benzer"])]
    out = ROOT / "dataset_kara_v4"
    if out.exists():
        shutil.rmtree(out)
    for s, rs in (("train", train), ("val", val), ("test_yeni", test)):
        write_split(rs, out / s, sensors=s != "train")
    manifest = [{k: v for k, v in r.items() if k not in ("path", "label_path")} | {"dataset_split": s,
                "image": f"{s}/images/{r['path'].name}"} for s, rs in (("train", train), ("val", val),
                                                                         ("test_yeni", test)) for r in rs]
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    # V4 eğitim seti = V3 eğitim seti (kopya) + yeni train/val
    v4 = ROOT / "dataset_v4_egitim"
    if v4.exists():
        shutil.rmtree(v4)
    for s, rs in (("train", train), ("val", val)):
        write_split(rs, v4 / s)
        src = V3_PROJECT / "dataset_v3_egitim" / s
        for sub in ("images", "labels"):
            for p in (src / sub).iterdir():
                shutil.copy2(p, v4 / s / sub / ("v3e_" + p.name))
    (v4 / "data.yaml").write_text("train: train/images\nval: val/images\nnc: 1\nnames:\n  0: person\n")
    report["kara"] = {"stats": {"yeni_train": ground_stats(train), "yeni_val": ground_stats(val),
                                "yeni_test": ground_stats(test)}, "dropped": dict(drop),
                      "v4_egitim": {s: len(list((v4 / s / "images").iterdir())) for s in ("train", "val")},
                      "eski_test_goruntu": len(old_test_paths)}


def build_aerial(report):
    rows = load("aerial")
    drop = Counter()
    old = [m for m in json.loads((V3_PROJECT / "dataset_hava/manifest.json").read_text())]
    old_sha = {m["pix"] for m in old}
    seen, keep = set(), []
    for r in rows:
        r["pix"] = pixel_sha(r["path"])
        if r["pix"] in old_sha:
            drop["v3_hava_verisiyle_ayni"] += 1
        elif r["pix"] in seen:
            drop["ayni_piksel"] += 1
        else:
            seen.add(r["pix"])
            keep.append(r)
    out = ROOT / "dataset_hava_v4"
    if out.exists():
        shutil.rmtree(out)
    by = defaultdict(list)
    for r in keep:
        by[r["split"]].append(r)
    names = {"train": "train", "val": "val", "test": "test_yeni"}
    for s, rs in by.items():
        write_split(rs, out / names[s], sensors=True)
    manifest = [{k: v for k, v in r.items() if k not in ("path", "label_path")} | {"dataset_split": names[r["split"]],
                 "image": f"{names[r['split']]}/images/{r['path'].name}"} for r in keep]
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))

    def stats(rs):
        c = Counter()
        for r in rs:
            c["goruntu"] += 1
            for b in r["boxes"]:
                c["kutu_belirsiz_yok_sayilan" if b["uncertain"] else "kutu"] += 1
            c["sicak_tuzak"] += len(r.get("decoys", []))
            c["benzer_nesne"] += len(r.get("likes", []))
            c[f"isik_{r['light']}"] += 1
            c[f"dunya_{r['world']}"] += 1
        return dict(sorted(c.items()))
    report["hava"] = {"stats": {names[s]: stats(rs) for s, rs in by.items()}, "dropped": dict(drop)}


def main():
    report = {}
    build_ground(report)
    build_aerial(report)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/veri_seti_ozeti_v4.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
