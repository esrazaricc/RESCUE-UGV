#!/usr/bin/env python3
"""Eğitim/test ayrımının bağımsız denetimi (build_dataset.py'den ayrı, sıfırdan hesaplar).

Kara (dataset_kara + dataset_v3_egitim + V2'nin dataset_v2'si):
  * test görüntülerinin hiçbiri V3 eğitim/val'inde veya V2'nin train/val/test/bağımsız setinde piksel olarak yok
  * test ile tüm eğitim/val görüntüleri arasında 80x60 ortalama mutlak fark <= 3 olan çift yok
  * yalnız-test öğeleri eğitim/val'de yok: carlos (görülmemiş model), *_toz (görülmemiş kıyafet),
    kukla_ten / rulo_hali (görülmemiş benzer nesne), dunyaB_esra_v6 / dunyaC_senaryoA (görülmemiş dünya)
  * test kamera konumlarına < 1.0 m ve < 45° yönle yakın eğitim/val kamerası yok
Hava (dataset_hava):
  * bölümler arası piksel SHA-256 çakışması yok
  * eklenen her insanın ve sıcak tuzağın dünya konumu, görüntünün bölümüne ait hücrede (karışma yok)
  * yalnız-test öğeleri (yukarıdaki) yalnız testte; benzer nesneler de bölüm hücresinde
Çıkış kodu 1 = başarısız. Rapor: reports/ayrim_denetimi.json
"""
import json
import sys
from collections import Counter

import numpy as np

from build_dataset import RUNS, min_mad, pixel_sha, thumb
from collect import SPLITS, cell_of
from paths import ROOT, V2_PROJECT

NEAR = 3.0
TEST_ONLY_KIND = lambda k: k == "carlos" or k.endswith("_toz")        # noqa: E731
TEST_ONLY_LIKE = {"kukla_ten", "rulo_hali"}
TEST_ONLY_WORLD = {"dunyaB_esra_v6", "dunyaC_senaryoA"}


def main():
    res = {"kara": {}, "hava": {}}
    man = json.loads((ROOT / "dataset_kara/manifest.json").read_text())
    test = [m for m in man if m["dataset_split"] == "test"]
    tv = [m for m in man if m["dataset_split"] != "test"]
    v3 = ROOT / "dataset_v3_egitim"
    v3_imgs = sorted((v3 / "train/images").iterdir()) + sorted((v3 / "val/images").iterdir())
    v2_all = [p for s in ("train", "val", "test", "bagimsiz")
              for p in sorted((V2_PROJECT / "dataset_v2" / s / "images").iterdir())]
    t_paths = [ROOT / "dataset_kara" / m["image"] for m in test]
    t_sha = {pixel_sha(p) for p in t_paths}
    other_sha = Counter(pixel_sha(p) for p in v3_imgs + v2_all)
    res["kara"]["test_goruntu"] = len(t_paths)
    res["kara"]["test_ile_egitim_veya_V2_piksel_ayni"] = sum(1 for s in t_sha if s in other_sha)
    res["kara"]["test_kendi_icinde_ayni"] = len(t_paths) - len(t_sha)
    m, _ = min_mad([thumb(p) for p in t_paths], [thumb(p) for p in v3_imgs])
    res["kara"]["test_ile_V3_egitim_val_MAD_le_3"] = int((m <= NEAR).sum())
    res["kara"]["test_ile_V3_egitim_val_en_kucuk_MAD"] = round(float(m.min()), 3) if len(m) else None
    res["kara"]["yalniz_test_turu_egitim_val_kutu"] = sum(1 for r in tv for b in r["boxes"] if TEST_ONLY_KIND(b["kind"]))
    res["kara"]["yalniz_test_nesnesi_egitim_val_bakis"] = sum(1 for r in tv if (r.get("negative_type") or "")
                                                              .replace("benzer_nesne_", "") in TEST_ONLY_LIKE)
    res["kara"]["gorulmemis_dunya_egitim_val"] = sum(1 for r in tv if r["world"] in TEST_ONLY_WORLD)
    st = [r for r in test if r["world"] == "sevde"]
    tc = np.array([r["cam"][:2] for r in st])
    ty = np.array([r["cam"][3] for r in st])
    close = 0
    for r in tv:
        d = np.hypot(*(tc - np.array(r["cam"][:2])).T)
        dy = np.abs((ty - r["cam"][3] + np.pi) % (2 * np.pi) - np.pi)
        close += int(np.any((d < 1.0) & (dy < np.radians(45))))
    res["kara"]["teste_yakin_egitim_kamerasi"] = close
    res["kara"]["gecti"] = all(res["kara"][k] == 0 for k in (
        "test_ile_egitim_veya_V2_piksel_ayni", "test_kendi_icinde_ayni", "test_ile_V3_egitim_val_MAD_le_3",
        "yalniz_test_turu_egitim_val_kutu", "yalniz_test_nesnesi_egitim_val_bakis", "gorulmemis_dunya_egitim_val",
        "teste_yakin_egitim_kamerasi"))

    hman = json.loads((ROOT / "dataset_hava/manifest.json").read_text())
    shas = {}
    for r in hman:
        shas.setdefault(pixel_sha(ROOT / "dataset_hava" / r["image"]), set()).add(r["dataset_split"])
    res["hava"]["bolumler_arasi_piksel_ayni"] = sum(1 for v in shas.values() if len(v) > 1)
    scenes = {}
    for L in RUNS:
        f = ROOT / "data/raw" / L / "scenes.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                p = json.loads(line)
                scenes[p["scene"]] = p
    wrong, only_out, world_out = 0, 0, 0
    for r in hman:
        p = scenes[r["scene"]]
        if r["world"] in TEST_ONLY_WORLD:
            world_out += r["dataset_split"] != "test"
            continue                                    # bu dünyalarda tüm hücreler test
        objs = ([(h["center"], h["kind"]) for h in p["humans"]] + [((d["x"], d["y"]), "tuzak") for d in p["decoys"]]
                + [((l["x"], l["y"]), "benzer_" + l["kind"]) for l in p.get("likes", [])])
        for (x, y), kind in objs:
            if SPLITS[cell_of(x, y)] != r["dataset_split"]:
                wrong += 1
            if (TEST_ONLY_KIND(kind) or kind.replace("benzer_", "") in TEST_ONLY_LIKE) and r["dataset_split"] != "test":
                only_out += 1
    res["hava"]["bolum_disi_hucrede_nesne"] = wrong
    res["hava"]["yalniz_test_ogesi_test_disinda"] = only_out
    res["hava"]["gorulmemis_dunya_test_disinda"] = world_out
    res["hava"]["gecti"] = (res["hava"]["bolumler_arasi_piksel_ayni"] == 0 and wrong == 0 and only_out == 0
                            and world_out == 0)
    res["gecti"] = res["kara"]["gecti"] and res["hava"]["gecti"]
    (ROOT / "reports/ayrim_denetimi.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    sys.exit(0 if res["gecti"] else 1)


if __name__ == "__main__":
    main()
