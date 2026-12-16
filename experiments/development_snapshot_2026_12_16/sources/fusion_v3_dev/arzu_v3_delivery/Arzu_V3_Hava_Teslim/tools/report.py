#!/usr/bin/env python3
"""reports/sonuclar.json + reports/veri_seti_ozeti.json + reports/ayrim_denetimi.json -> reports/KARSILASTIRMA.md"""
import json

from paths import ROOT

SC_TITLES = {
    "gorunur_bolge": "1) Kısmi görünürlük (hedef kişinin görünen bölgesi)",
    "ortulme": "1) Örtülme türü",
    "insan_modeli": "2) İnsan modeli (carlos yalnız testte)",
    "kiyafet": "2) Kıyafet (toz yalnız testte)",
    "poz": "2) Yatış pozisyonu",
    "mesafe": "3) Mesafe",
    "bakis_acisi": "3) Bakış açısı (gövde eksenine göre)",
    "isik": "4) Işık",
    "kontrast": "4) Hedef kutunun kontrastı (insan pikselleri / çevre parlaklık farkı)",
    "dunya": "6) Dünya (dunyaB/dunyaC eğitimde kullanılmadı)",
}


def f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def ci(c):
    return "" if not c or c[0] is None else f" [{max(c[0], 0.0):.2f}-{min(c[1], 1.0):.2f}]"


def main():
    r = json.loads((ROOT / "reports/sonuclar.json").read_text())
    ds = json.loads((ROOT / "reports/veri_seti_ozeti.json").read_text())
    au = json.loads((ROOT / "reports/ayrim_denetimi.json").read_text())
    k = r["kara"]
    v2, v3 = k["modeller"]["V2"], k["modeller"]["V3"]
    L = ["# V2 / V3 ve hava modeli karşılaştırması", "",
         f"Yöntem: {r['yontem']}. Köşeli parantez: %95 Wilson güven aralığı.", "",
         "## 1. Kara (yer kamerası 320x240): V2 ve V3 aynı bağımsız test setinde", "",
         f"Test: {k['test_goruntu']} görüntü ({k['test_pozitif_goruntu']} insanlı, {k['test_negatif_goruntu']} "
         f"insansız), {k['test_kutu']} insan kutusu. Ayrım denetimi: "
         f"{'GEÇTİ' if au['gecti'] else 'BAŞARISIZ'} (reports/ayrim_denetimi.json).", "",
         "| Model | Eşik (conf/NMS) | Precision | Recall | F1 | mAP50 | mAP50-95 | CPU 2 thread ms (medyan) | "
         "Gemstone tahmini ms |", "|---|---|---|---|---|---|---|---|---|"]
    for n, m in (("V2", v2), ("V3", v3)):
        g, t = m["genel"], m["sure"]
        L.append(f"| {n} | {m['conf']}/{m['nms_iou']} | {g['precision']:.3f}{ci(g['precision_ci95'])} | "
                 f"{g['recall']:.3f}{ci(g['recall_ci95'])} | {g['f1']:.3f} | {f(g['mAP50'])} | {f(g['mAP50_95'])} | "
                 f"{t['cpu2thread_ms_medyan']} | ~{t['gemstone_tahmini_ms']:.0f} |")
    L += ["", f"V2 eşikleri: {v2['esik_kaynagi']}. V3 eşikleri: {v3['esik_kaynagi']}.",
          f"Gemstone süresi: {v3['sure']['not']}.", "",
          "## 2. Kara: senaryo alt kümeleri (görüntü düzeyi; hedef kişi o özelliği taşıyan görüntüler)", ""]
    for key, title in SC_TITLES.items():
        a, b = v2["senaryo_goruntu_alt_kumeleri"].get(key, {}), v3["senaryo_goruntu_alt_kumeleri"].get(key, {})
        if not a:
            continue
        L += [f"### {title}", "", "| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | "
              "V3 F1 | V3 mAP50 | V3 mAP50-95 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in a:
            x, y = a[g], b[g]
            L.append(f"| {g} | {x['goruntu']} | {x['tp'] + x['fn']} | {x['precision']:.3f} | "
                     f"{x['recall']:.3f}{ci(x['recall_ci95'])} | {x['f1']:.3f} | {f(x['mAP50'])} | {f(x['mAP50_95'])} | "
                     f"{y['precision']:.3f} | {y['recall']:.3f}{ci(y['recall_ci95'])} | {y['f1']:.3f} | "
                     f"{f(y['mAP50'])} | {f(y['mAP50_95'])} |")
        L.append("")
    L += ["### 5) İnsana benzeyen nesneler ve diğer insansız görüntüler (yanlış alarm)", "",
          "| Negatif türü | Görüntü | V2 FP'li görüntü oranı | V2 FP kutu | V3 FP'li görüntü oranı | V3 FP kutu |",
          "|---|---|---|---|---|---|"]
    for g, x in v2["negatifler"].items():
        y = v3["negatifler"][g]
        L.append(f"| {g} | {x['toplam_goruntu']} | {x['fp_goruntu_orani']:.3f}{ci(x['fp_goruntu_orani_ci95'])} | "
                 f"{x['fp_kutu']} | {y['fp_goruntu_orani']:.3f}{ci(y['fp_goruntu_orani_ci95'])} | {y['fp_kutu']} |")
    L += ["", "kukla_ten ve rulo_hali eğitimde hiç kullanılmadı (yalnız test).", "",
          "### Kutu düzeyinde recall (her insan kutusu, hedef olsun olmasın)", "",
          "| Özellik | Grup | Kutu | V2 recall | V3 recall |", "|---|---|---|---|---|"]
    for key, groups in v2["kutu_recall_kirilimi"].items():
        for g, x in groups.items():
            y = v3["kutu_recall_kirilimi"][key][g]
            L.append(f"| {key} | {g} | {x['toplam']} | {x['recall']:.3f}{ci(x['recall_ci95'])} | "
                     f"{y['recall']:.3f}{ci(y['recall_ci95'])} |")
    h = r["hava"]
    L += ["", "## 3. Hava kamerası (640x640, 30 m): RGB kazazede modeli (YOLO11n 640)", "",
          f"Test: {h['test_goruntu']} kare, {h['test_kutu']} insan kutusu (Sevde'nin dünyasının sabit 3 kazazedesi "
          f"hariç {h['test_kutu_sabit_kazazedeler_haric']}); görünür alanı <12 px olan {h['yok_sayilan_belirsiz_kutu']}"
          f" kutu değerlendirmede yok sayıldı. Eşik (val'de seçildi): conf {h['conf']}, NMS {h['nms_iou']}.", "",
          "| Küme | Precision | Recall | F1 | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|"]
    for n, key in (("Tümü (sabit 3 kazazede dahil)", "genel_sabit_kazazedeler_dahil"),
                   ("Sabit 3 kazazede hariç", "genel_sabit_kazazedeler_haric")):
        g = h[key]
        L.append(f"| {n} | {g['precision']:.3f}{ci(g['precision_ci95'])} | {g['recall']:.3f}{ci(g['recall_ci95'])} | "
                 f"{g['f1']:.3f} | {f(g['mAP50'])} | {f(g['mAP50_95'])} |")
    for grp in ("dunyaya_gore", "isiga_gore"):
        for n, g in h[grp].items():
            L.append(f"| {grp.split('_')[0]}: {n} (sabit hariç) | {g['precision']:.3f} | "
                     f"{g['recall']:.3f}{ci(g['recall_ci95'])} | {g['f1']:.3f} | {f(g['mAP50'])} | {f(g['mAP50_95'])} |")
    t = h["sure"]
    L += ["", f"Süre: CPU 2 thread medyan {t['cpu2thread_ms_medyan']} ms; Gemstone tahmini ~{t['gemstone_tahmini_ms']:.0f}"
          f" ms ({t['not']}).", "", "### Hava: kutu düzeyinde recall", "", "| Özellik | Grup | Kutu | Recall |",
          "|---|---|---|---|"]
    for key, groups in h["kutu_recall_kirilimi"].items():
        for g, x in groups.items():
            L.append(f"| {key} | {g} | {x['toplam']} | {x['recall']:.3f}{ci(x['recall_ci95'])} |")
    L += ["", "### Hava: insana benzeyen nesneler ve sıcak tuzaklar üzerinde yanlış alarm", "",
          "| Nesne | Sayı | RGB modelinin insan dediği | Oran |", "|---|---|---|---|"]
    for n, x in h["benzer_nesne_ve_tuzak_yanlis_alarm"].items():
        L.append(f"| {n} | {x['toplam']} | {x['tespit_edilen_yanlis_alarm']} | {x['oran']:.3f}{ci(x['oran_ci95'])} |")
    fu = h["termal_rgb_birlestirme"]
    a, b = fu["politika_A_RGBsiz_adayi_ele"], fu["politika_B_eleme_onceliklendir"]
    s = fu["sayilar"]
    L += ["", "## 4. Termal adaylar + RGB doğrulama birleştirmesi", "", f"Adaylar: {fu['aday_kaynagi']}.", "",
          f"Test karelerinde {s['insan_aday']} insan adayı, {s['insan_disi_aday']} insan dışı (sıcak tuzak) adayı.", "",
          "| Politika | Korunan insan adayı | Kaybedilen insan adayı | Kalan insan dışı aday |", "|---|---|---|---|",
          f"| A: RGB tespiti olmayan termal adayı ele | {a['korunan_insan']} ({a['insan_koruma_orani']:.3f}"
          f"{ci(a['insan_koruma_ci95'])}) | {a['kaybedilen_insan']} | {a['kalan_insan_disi_aday']} |",
          f"| B: eleme, önceliklendir (aerial_verify.py) | {b['korunan_insan']} (1.000) | 0 | "
          f"{s['insan_disi_aday']} (öncelik 1: {b['oncelik1_insan_disi']}, öncelik 2: {b['oncelik2_insan_disi']}) |",
          "", f"B'de insan adaylarının {b['oncelik1_termal+RGB_insan']} tanesi öncelik 1 (termal+RGB), "
          f"{b['oncelik2_yalniz_termal_insan']} tanesi öncelik 2 (yalnız termal).", "",
          "| İnsan adayının durumu | RGB doğrulandı / toplam | Oran |", "|---|---|---|"]
    for n, x in fu["insan_adaylarinin_RGB_dogrulama_orani_ortulmeye_gore"].items():
        L.append(f"| {n} | {x['rgb_dogrulandi']}/{x['toplam']} | {x['oran']:.3f}{ci(x['ci95'])} |")
    L += ["", "## 5. Veri seti ve ayrım", "", "```", json.dumps({"kara": ds["kara"]["stats"], "kara_atilan":
          ds["kara"]["dropped"], "v3_egitim": ds["kara"]["v3_egitim"]}, ensure_ascii=False), "```", "",
          "```", json.dumps(au, ensure_ascii=False), "```", ""]
    (ROOT / "reports/KARSILASTIRMA.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
