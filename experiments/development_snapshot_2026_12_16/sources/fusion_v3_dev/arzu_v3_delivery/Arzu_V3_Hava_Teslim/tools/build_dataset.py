#!/usr/bin/env python3
"""Ham toplamadan veri setleri.

dataset_kara/   yer kamerası 320x240
  test/         BAĞIMSIZ TEST (V2 ve V3 aynı sette karşılaştırılır; hiçbir eğitimde/eşik seçiminde kullanılmaz)
  train/, val/  yeni eğitim/val verisi (yalnız V3 için)
dataset_v3_egitim/  V3 eğitimi = V2'nin dataset_v2 train/val'i + dataset_kara train/val (V2 yeteneklerini korumak için)
dataset_hava/   hava kamerası 640x640: train/val/test

Ayrım kuralları (eğitim-test karışmasın):
  1. Bölüm = sahnenin hücre bölümü (collect.py: 5 m hücreler, her hücre tek bölüm). carlos yalnız testte.
  2. Yer: train/val kamera konumu herhangi bir test kamerasına < 1.0 m ve yön farkı < 45° ise atılır.
  3. Piksel SHA-256: aynı görüntü birden fazla yerde ise test dışındakiler atılır; V2'nin verisiyle aynı olan test
     görüntüsü testten atılır (V2 onu eğitimde görmüş olabilir).
  4. Neredeyse aynı (80x60 gri ortalama mutlak fark <= 3): test ile (yeni train/val + V2 train/val) arasında;
     yeni train/val tarafı atılır, V2 tarafıyla eşleşen test görüntüsü testten atılır.
  5. Kara: belirsiz etiketli (görünür insan < 20 px) görüntüler atılır. Hava: görüntü tutulur, belirsiz (< 12 px) kutu
     etiket dosyasına yazılmaz; değerlendirmede o bölgeye düşen tespit doğru/yanlış sayılmaz (manifest'te kayıtlı).
  6. Eğitimde kullanılmamış dünyalar (dunyaB_esra_v6, dunyaC_senaryoA) yalnız test; görülmemiş kıyafet (toz),
     görülmemiş model (carlos) ve görülmemiş benzer nesneler (kukla_ten, rulo_hali) yalnız testte (collect.py).
"""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from paths import ROOT, V2_PROJECT, rel

RAW = ROOT / "data/raw"
RUNS = ("normal", "los", "karanlik", "dunyaB_esra_v6", "dunyaC_senaryoA")
NEAR_DUP_MAD = 3.0


def load(kind):
    """Yarıda kesilip yeniden çekilen sahnelerde aynı kimlik iki kez yazılmış olabilir: son kayıt geçerlidir."""
    rows = {}
    for L in RUNS:
        f = RAW / L / kind / "meta.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "file" not in r:
                continue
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


def min_mad(a_thumbs, b_thumbs, chunk=256):
    """Her a için b içindeki en küçük ortalama mutlak fark ve indeksi."""
    if not len(b_thumbs):
        return np.full(len(a_thumbs), np.inf), np.full(len(a_thumbs), -1)
    B = np.stack(b_thumbs).reshape(len(b_thumbs), -1)
    best, idx = [], []
    for i in range(0, len(a_thumbs), chunk):
        A = np.stack(a_thumbs[i:i + chunk]).reshape(-1, 1, B.shape[1])
        d = np.abs(A - B[None]).mean(axis=2)
        best.extend(d.min(axis=1))
        idx.extend(d.argmin(axis=1))
    return np.array(best), np.array(idx)


def v2_images():
    out = {}
    for s in ("train", "val", "test", "bagimsiz"):
        d = V2_PROJECT / "dataset_v2" / s / "images"
        out[s] = sorted(d.glob("*.png")) + sorted(d.glob("*.jpg"))
    return out


def write_split(rows, dest, w, h):
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    for r in rows:
        shutil.copy2(r["path"], dest / "images" / r["path"].name)
        shutil.copy2(r["label_path"], dest / "labels" / r["label_path"].name)


def build_ground(report):
    rows = [r for r in load("ground")]
    drop = Counter()
    keep = []
    for r in rows:
        if r.get("uncertain"):
            drop[f"belirsiz_etiket_{r['split']}"] += 1
            continue
        keep.append(r)
    rows = keep
    test = [r for r in rows if r["split"] == "test"]
    tv = [r for r in rows if r["split"] != "test"]
    # 2) kamera konumu
    st = [r for r in test if r["world"] == "sevde"]      # train/val yalnız Sevde'nin dünyasında
    tc = np.array([r["cam"][:2] for r in st]) if st else np.zeros((0, 2))
    tyaw = np.array([r["cam"][3] for r in st]) if st else np.zeros(0)
    keep = []
    for r in tv:
        d = np.hypot(*(tc - np.array(r["cam"][:2])).T) if len(tc) else np.array([])
        dyaw = np.abs((tyaw - r["cam"][3] + np.pi) % (2 * np.pi) - np.pi) if len(tc) else np.array([])
        if len(d) and np.any((d < 1.0) & (dyaw < np.radians(45))):
            drop[f"teste_yakin_kamera_{r['split']}"] += 1
            continue
        keep.append(r)
    tv = keep
    # 3) piksel SHA
    v2 = v2_images()
    v2_sha = {}
    for s, ps in v2.items():
        for p in ps:
            v2_sha.setdefault(pixel_sha(p), s)
    seen = {}
    for r in test + tv:
        r["pix"] = pixel_sha(r["path"])
    test_sha = {r["pix"] for r in test}
    keep_test = []
    for r in test:
        if r["pix"] in v2_sha:
            drop["test_V2_verisiyle_ayni"] += 1
            continue
        if r["pix"] in seen:
            drop["test_kendi_icinde_ayni"] += 1
            continue
        seen[r["pix"]] = r
        keep_test.append(r)
    test = keep_test
    keep = []
    for r in tv:
        if r["pix"] in test_sha or r["pix"] in seen or r["pix"] in v2_sha:
            drop[f"ayni_piksel_{r['split']}"] += 1
            continue
        seen[r["pix"]] = r
        keep.append(r)
    tv = keep
    # 4) neredeyse aynı
    t_th = [thumb(r["path"]) for r in test]
    v2_tv = v2["train"] + v2["val"]
    m, _ = min_mad(t_th, [thumb(p) for p in v2_tv])
    keep_test = []
    for r, mm in zip(test, m):
        if mm <= NEAR_DUP_MAD:
            drop["test_V2_egitimine_benzer"] += 1
            continue
        keep_test.append(r)
    test = keep_test
    t_th = [thumb(r["path"]) for r in test]
    tv_th = [thumb(r["path"]) for r in tv]
    m, _ = min_mad(tv_th, t_th)
    tv = [r for r, mm in zip(tv, m) if mm > NEAR_DUP_MAD or drop.update([f"teste_benzer_{r['split']}"])]
    train = [r for r in tv if r["split"] == "train"]
    val = [r for r in tv if r["split"] == "val"]
    tr_th = [thumb(r["path"]) for r in train]
    m, _ = min_mad([thumb(r["path"]) for r in val], tr_th)
    val = [r for r, mm in zip(val, m) if mm > NEAR_DUP_MAD or drop.update(["val_traine_benzer"])]
    out = ROOT / "dataset_kara"
    if out.exists():
        shutil.rmtree(out)
    for s, rs in (("train", train), ("val", val), ("test", test)):
        write_split(rs, out / s, 320, 240)
    (out / "data_test.yaml").write_text("train: test/images\nval: test/images\nnc: 1\nnames:\n  0: person\n")
    manifest = []
    for s, rs in (("train", train), ("val", val), ("test", test)):
        for r in rs:
            manifest.append({k: v for k, v in r.items() if k not in ("path", "label_path")} | {"dataset_split": s,
                             "image": f"{s}/images/{r['path'].name}"})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    # V3 eğitim seti = V2 verisi + yeni train/val
    v3 = ROOT / "dataset_v3_egitim"
    if v3.exists():
        shutil.rmtree(v3)
    for s, rs in (("train", train), ("val", val)):
        write_split(rs, v3 / s, 320, 240)
        src = V2_PROJECT / "dataset_v2" / s
        for p in (src / "images").iterdir():
            shutil.copy2(p, v3 / s / "images" / ("v2_" + p.name))
        for p in (src / "labels").iterdir():
            shutil.copy2(p, v3 / s / "labels" / ("v2_" + p.name))
    (v3 / "data.yaml").write_text("train: train/images\nval: val/images\nnc: 1\nnames:\n  0: person\n")
    def stats(rs):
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
        return dict(sorted(c.items()))
    report["kara"] = {"stats": {"train": stats(train), "val": stats(val), "test": stats(test)},
                      "dropped": dict(drop),
                      "v3_egitim": {s: len(list((v3 / s / "images").iterdir())) for s in ("train", "val")}}


def build_aerial(report):
    rows = load("aerial")
    drop = Counter()
    seen = set()
    keep = []
    for r in rows:
        r["pix"] = pixel_sha(r["path"])
        if r["pix"] in seen:
            drop["ayni_piksel"] += 1
            continue
        seen.add(r["pix"])
        keep.append(r)
    out = ROOT / "dataset_hava"
    if out.exists():
        shutil.rmtree(out)
    by = defaultdict(list)
    for r in keep:
        by[r["split"]].append(r)
    for s, rs in by.items():
        write_split(rs, out / s, 640, 640)
    (out / "data.yaml").write_text("train: train/images\nval: val/images\nnc: 1\nnames:\n  0: person\n")
    manifest = [{k: v for k, v in r.items() if k not in ("path", "label_path")} | {"dataset_split": r["split"],
                 "image": f"{r['split']}/images/{r['path'].name}"} for r in keep]
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    def stats(rs):
        c = Counter()
        for r in rs:
            c["goruntu"] += 1
            for b in r["boxes"]:
                c["kutu_belirsiz_yok_sayilan" if b["uncertain"] else f"kutu_{b['kind']}"] += 1
                if not b["uncertain"]:
                    for k in ("pose", "clothing", "occlusion", "visible_region"):
                        if b.get(k):
                            c[f"kutu_{k}_{b[k]}"] += 1
            c["sicak_tuzak"] += len(r.get("decoys", []))
            c["benzer_nesne"] += len(r.get("likes", []))
            c[f"isik_{r['light']}"] += 1
            c[f"dunya_{r['world']}"] += 1
        return dict(sorted(c.items()))
    report["hava"] = {"stats": {s: stats(rs) for s, rs in by.items()}, "dropped": dict(drop)}


def main():
    report = {}
    build_ground(report)
    build_aerial(report)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/veri_seti_ozeti.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
