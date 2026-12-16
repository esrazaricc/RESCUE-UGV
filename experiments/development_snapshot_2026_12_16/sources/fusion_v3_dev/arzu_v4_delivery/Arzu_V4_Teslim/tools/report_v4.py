#!/usr/bin/env python3
"""reports/sonuclar_v4.json + veri özetleri -> reports/RAPOR_V4.md"""
import json

from paths import ROOT

R = json.loads((ROOT / "reports/sonuclar_v4.json").read_text())
VS = json.loads((ROOT / "reports/veri_seti_ozeti_v4.json").read_text())
VD = json.loads((ROOT / "reports/veri_denetimi_v4.json").read_text())
TESTS = {"eski_test": "ESKİ test (V3 teslimindeki, değiştirilmedi)", "yeni_test": "YENİ bağımsız test"}
NEG = [("rulo_hali", "Rulo halı"), ("manken", "Manken"), ("insan_bicimli_enkaz", "İnsan biçimli enkaz"),
       ("sicak_cansiz_nesne", "Sıcak cansız nesne")]


def f(x, n=3):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def pct(x):
    return "-" if x is None else f"%{x * 100:.1f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def negcell(m, k):
    v = m["negatif_fp"].get(k)
    return "-" if not v else f'{v["fp_olan_goruntu"]}/{v["goruntu"]} ({pct(v["fp_goruntu_orani"])})'


def reccell(m, k):
    v = m["odak_recall"].get(k)
    return "-" if not v else f'{v["bulunan"]}/{v["toplam"]} ({f(v["recall"])})'


L = ["# V4 Teslim Raporu — Güvenilir multimodal kazazede algılama",
     "",
     "Bu sürüm V2, V3 ve hava modelinin, veri setlerinin ve raporlarının ÜZERİNE YAZMAZ (ayrı klasör `arzu_v4`; "
     "teslim öncesi SHA-256 karşılaştırması `logs/v3_sha_kontrol.txt`, `logs/v2_sha_kontrol.txt`).",
     "",
     "**Süreler bu PC'nin CPU'sunda (ONNX Runtime, 2 thread) ölçülmüştür. Gemstone kartında ölçüm yapılmamıştır; "
     "bu süreler Gemstone ölçümü değildir.**",
     ""]

# ---------------------------------------------------------------- veri
k = VS["kara"]
L += ["## 1. Veri", "",
      "Eski test seti hiçbir eğitime girmedi ve değiştirilmedi. Yeni eğitim örnekleri ve yeni bağımsız test örnekleri "
      "üretildi. V4 eğitim seti = V3'ün eğitim seti (V2 train/val + V3 train/val) + yeni train/val.", ""]
rows = []
for s, nm in (("yeni_train", "Yeni eğitim (kara)"), ("yeni_val", "Yeni doğrulama (kara)"), ("yeni_test", "Yeni test (kara)")):
    st = k["stats"][s]
    rows.append([nm, st.get("goruntu", 0), st.get("pozitif", 0), st.get("negatif", 0), st.get("kutu", 0)])
L += [table(["Bölüm", "Görüntü", "Kazazedeli", "Kazazedesiz", "Kazazede kutusu"], rows), "",
      f'V4 eğitim seti toplamı: train {k["v4_egitim"]["train"]}, val {k["v4_egitim"]["val"]} görüntü. '
      f'Eski kara testi: {k["eski_test_goruntu"]} görüntü.', ""]
st = k["stats"]["yeni_test"]


def c(key):
    return sum(v for kk, v in st.items() if kk.startswith(key))


L += ["Yeni kara testinin içeriği (istenen başlıklar):", "",
      table(["Başlık", "Sayı"], [
          ["Rulo halıya bakan kazazedesiz görüntü", c("negatif_benzer_nesne_rulo_hali") - st.get("negatif_benzer_nesne_rulo_hali_sicak", 0)],
          ["Mankene bakan kazazedesiz görüntü", c("negatif_benzer_nesne_kukla") - st.get("negatif_benzer_nesne_kukla_ten_sicak", 0)],
          ["İnsan biçimli enkaza bakan kazazedesiz görüntü", c("negatif_benzer_nesne_enkaz_insan") - st.get("negatif_benzer_nesne_enkaz_insan_A_sicak", 0)],
          ["Sıcak cansız nesneye bakan kazazedesiz görüntü", c("negatif_benzer_nesne_sicak_kutu") + c("negatif_benzer_nesne_kukla_ten_sicak") + c("negatif_benzer_nesne_rulo_hali_sicak") + c("negatif_benzer_nesne_enkaz_insan_A_sicak")],
          ["Tozlu kıyafetli kazazede kutusu", st.get("kutu_clothing_toz", 0)],
          ["Yalnız başı görünen", st.get("kutu_visible_region_yalniz_bas", 0)],
          ["Yalnız kolu/yanı görünen", st.get("kutu_visible_region_yalniz_kol_yan", 0)],
          ["Yalnız bacağı görünen", st.get("kutu_visible_region_yalniz_bacak", 0)],
          ["Yalnız üst gövde/başı görünen (oturan)", st.get("kutu_visible_region_yalniz_ust_govde_bas", 0)],
          ["Kısmen örtülü (levha / enkaz kenarı)", st.get("kutu_occlusion_levha", 0) + st.get("kutu_occlusion_enkaz_kenari", 0)],
          ["Yoğun gölgede", st.get("kutu_occlusion_golge", 0)],
          ["Düşük ışıkta çekilmiş görüntü", st.get("isik_karanlik", 0)],
          ["Yeni dünyada (D, Sahra-Esra B2 yıkıntısı) görüntü", st.get("dunya_dunyaD_sahra_esra_B2", 0)],
          ["Birbirine yakın (1.0-1.8 m) birden fazla kazazede kutusu", st.get("kutu_yakin_grup", 0)],
          ["Kazazede bulunmayan görüntü", st.get("negatif", 0)],
      ]), "",
      "Yeni kamera açıları/mesafeleri: yer kamerası 1.5-3 / 3-5 / 5-8 m bantlarında, hedefe göre ±28° sapmayla, "
      "yeni sahnelerde rastgele konumlanır; dünya D'nin hiçbir konumu daha önce kullanılmadı.", ""]
h = VS["hava"]["stats"]
L += [f'Yeni hava seti: val {h.get("val", {}).get("goruntu", 0)} kare (füzyon kontrolü için), yeni test '
      f'{h.get("test_yeni", {}).get("goruntu", 0)} kare. Hava modeli yeniden eğitilmedi.', ""]
L += ["### Ayrım denetimi (görüntü, dünya, sahne düzeyi)", "",
      f'Sonuç: **{VD["sonuc"]}**', ""]
rows = [["kara: " + k_, v["ayni_piksel"], v["neredeyse_ayni"], f(v["en_kucuk_fark"])] for k_, v in VD["kara_goruntu"].items()]
rows += [["hava: " + k_, v["ayni_piksel"], v["neredeyse_ayni"], f(v["en_kucuk_fark"])] for k_, v in VD["hava_goruntu"].items()]
L += [table(["Karşılaştırma", "Aynı piksel", "Neredeyse aynı (fark<=3)", "En küçük fark"], rows), "",
      "Hava satırlarındaki 'neredeyse aynı' sayıları: hava kamerası 30 m'den hep aynı sabit sahneye baktığı için küçük "
      "önizlemede (80x60) kareler yalnız yerleştirilen küçük nesnelerle ayrışır; piksel düzeyinde aynı kare yoktur ve "
      "her kare farklı bir sahnedir (sahne kimlikleri ayrık). Hava modeli V4'te yeniden eğitilmedi.", "",
      f'Dünya/bölüm dağılımı: {VD["dunya_bolum"]}. V3 eğitim dünyaları: {VD["v3_egitim_dunyalari"]}.', "",
      f'Hem eğitim/val hem test görüntüsü olan sahne: {VD["hem_egitim_hem_test_goruntusu_olan_sahne"]}; V3 ile ortak '
      f'sahne kimliği: {VD["v3_ile_ortak_sahne_kimligi"]}; kendi bölüm hücresi dışında insan/nesne: '
      f'{VD["bolum_hucresi_disinda_insan_veya_nesne"]}; eğitim/val sahnesinde test-yalnız tür: '
      f'{VD["egitim_val_sahnesinde_test_yalniz_tur"]} (test-yalnız türler: {", ".join(VD["test_yalniz_turler"])}).', ""]

# ---------------------------------------------------------------- aynı eşik
kk = R["kara_karsilastirma"]
L += ["## 2. V2, V3 ve V4 aynı confidence/NMS eşiklerinde (kara kamerası)", "",
      "Eşleşme IoU >= 0.5. Negatif sütunlar: o nesneye bakan kazazedesiz görüntülerden yanlış pozitif içerenler.", ""]
for tn, tl in TESTS.items():
    L += [f"### {tl} ({kk['test_goruntu'][tn]} görüntü)", ""]
    for pair, ms in kk["ayni_esik"][tn].items():
        name = next(p["ad"] for p in kk["esik_ciftleri"] if f'{p["conf"]:.2f}/{p["nms"]:.2f}' == pair)
        L += [f"**conf/NMS = {pair}** ({name})", ""]
        rows = []
        for m, v in ms.items():
            rows.append([m, f(v["precision"]), f(v["recall"]), f(v["f1"]), v["tp"], v["fp"], v["fn"]]
                        + [negcell(v, k_) for k_, _ in NEG]
                        + [reccell(v, "tozlu_kiyafet"), reccell(v, "yalniz_uzuv_gorunen")])
        L += [table(["Model", "P", "R", "F1", "TP", "FP", "FN"] + [n for _, n in NEG] + ["Tozlu R", "Yalnız uzuv R"], rows), ""]

L += ["## 3. Her modelin doğrulama setinde seçilen eşikleri (ayrı tablo)", "",
      "Eşikler yalnız doğrulama setinde seçildi; test setinde eşik optimizasyonu yapılmadı. mAP50 eşikten bağımsızdır.", ""]
for tn, tl in TESTS.items():
    rows = []
    for m, v in kk["val_optimum"][tn].items():
        rows.append([m, f'{v["conf"]:.2f}/{v["nms"]:.2f}', f(v["precision"]), f(v["recall"]), f(v["f1"]), v["tp"], v["fp"],
                     v["fn"], f(v["mAP50"]), f(v["mAP50_95"])] + [negcell(v, k_) for k_, _ in NEG]
                    + [reccell(v, "tozlu_kiyafet"), reccell(v, "yalniz_uzuv_gorunen"), f(v["cpu_2thread_ms_medyan"], 1)])
    L += [f"### {tl}", "", table(["Model", "conf/NMS", "P", "R", "F1", "TP", "FP", "FN", "mAP50", "mAP50-95"]
                                 + [n for _, n in NEG] + ["Tozlu R", "Yalnız uzuv R", "CPU ms (PC)"], rows), ""]
L += ["Eşik kaynakları: " + "; ".join(f'{m}: {v["esik_kaynagi"]}' for m, v in kk["val_optimum"]["eski_test"].items()), ""]
rows = []
for tn in TESTS:
    for m, v in kk["val_optimum"][tn].items():
        for g in ("yalniz_bas", "yalniz_kol_yan", "yalniz_bacak", "yalniz_ust_govde_bas"):
            if g in v["odak_recall"]:
                rows.append([TESTS[tn].split(" (")[0], m, g, reccell(v, g)])
L += ["Yalnız uzvu görünen kazazedeler, bölgeye göre (val eşikleri):", "",
      table(["Test", "Model", "Görünen bölge", "Bulunan/toplam (R)"], rows), ""]

# ---------------------------------------------------------------- kara füzyon
gf = R["kara_fuzyon"]
L += ["## 4. RGB-termal-derinlik birleşimi", "",
      "### 4.1 Kara kamerası (öncelikli)", "",
      f'Model V4, eşik {gf["conf"]:.2f}/{gf["nms"]:.2f} (val). Test: yeni test (termal ve derinlik yalnız yeni '
      f'toplamada kayıtlı; eski kara testinde termal/derinlik görüntüsü yok). Füzyon parametreleri yeni val '
      f'setinde seçildi: {gf["parametreler_val_secimi"]}.', "", gf["tanim"], ""]
rows = []
for m, v in gf["modlar"].items():
    rows.append([m, f(v["precision"]), f(v["recall"]), f(v["f1"]), v["tp"], v["fp"], v["tn"], v["fn"],
                 pct(v["yanlis_pozitif_azalma_orani"]), v["fuzyon_nedeniyle_kaybedilen_gercek_kazazede"]])
L += [table(["Mod", "P", "R", "F1", "TP", "FP", "TN", "FN", "FP azalma", "Füzyonla kaybedilen gerçek kazazede"], rows), ""]
cats = ["rulo_hali", "manken", "sicak_cansiz_nesne", "insan_bicimli_enkaz", "diger_benzer_nesne", "enkaz_veya_genel",
        "pozitif_goruntu"]
rows = []
for cat in cats:
    r = [cat] + [gf["modlar"][m]["fp_kategori"].get(cat, 0) for m in gf["modlar"]]
    r.append(pct(gf["modlar"]["RGB+Termal+Derinlik"]["kategori_fp_azalma_orani"].get(cat)))
    rows.append(r)
L += ["Yanlış pozitiflerin kaynağa göre dağılımı (FP sayısı):", "",
      table(["Kaynak"] + list(gf["modlar"]) + ["RGB+T+D azalma"], rows), ""]

# ---------------------------------------------------------------- hava füzyon
af = R["hava_fuzyon"]
L += ["### 4.2 Hava kamerası: katı ve yumuşak füzyon", "", f'Model: {af["model"]}, eşik {af["conf"]}/{af["nms"]}.', "",
      af["tanim"], ""]
for tn, tl in TESTS.items():
    t = af["testler"][tn]
    b = t["birebir"]
    rows = []
    for m, v in b.items():
        rows.append([m, f(v["precision"]), f(v["recall"]), f(v["f1"]), v["tp"], v["fp"], v["tn"], v["fn"],
                     pct(v["yanlis_pozitif_azalma_orani_rgbye_gore"]), v["fuzyon_nedeniyle_kaybedilen_gercek_kazazede"],
                     v["rgb_bulmustu_fuzyon_kaybetti"]])
    sk = b["yumusak_onceliklendirme"]["gercek_kazazede_sira_konumu"]
    L += [f"#### {tl} ({t['goruntu']} kare{'' if t['derinlik_var'] else '; derinlik kaydı yok, D satırı yok'})", "",
          table(["Mod (birebir eşleştirme)", "P", "R", "F1", "TP", "FP", "TN", "FN", "FP azalma (RGB'ye göre)",
                 "Füzyonla kaybedilen gerçek kazazede (herhangi bir sensörün bulduğu)", "RGB'nin bulup füzyonun kaybettiği"], rows), "",
          f'Yumuşak füzyonda gerçek kazazedelerin sıralamadaki konumu (kare içi, 1 = en üst): medyan {sk["medyan"]}, '
          f'ortalama {sk["ortalama"]}, P90 {sk["p90"]}; öncelik dağılımı {sk["oncelik_dagilimi"]}; gerçek kazazedenin '
          f'önünde kalan yanlış aday ortalaması {sk["onunde_kalan_yanlis_aday_ortalama"]}; önünde hiç yanlış aday '
          f'olmayan gerçek kazazede oranı {pct(sk["onunde_hic_yanlis_aday_olmayan_orani"])}.', ""]
L += ["### 4.3 Birebir eşleştirme (bir RGB kutusu yalnız bir termal adayı doğrulayabilir)", "",
      "Eski kural (V3, açgözlü): her termal aday, merkezi 15 px içindeki en güvenli RGB kutusuyla doğrulanır; aynı kutu "
      "birden fazla adayı doğrulayabilir. Yeni kural (V4, `aerial_verify.pair_one_to_one`): aynı kapı, Macar algoritmasıyla "
      "birebir eşleştirme. Adaylar yine silinmez (yumuşak önceliklendirme korunur).", ""]
rows = []
for tn, tl in TESTS.items():
    a = af["testler"][tn]["eslestirme_denetimi"]
    rows.append([tl.split(" (")[0], a["acgozlu_birden_fazla_aday_dogrulayan_rgb_kutusu"],
                 a["acgozlu_paylasilan_kutuyla_dogrulanan_insan_olmayan_aday"], a["birebir_birden_fazla_aday_dogrulayan_rgb_kutusu"],
                 f'{a["rgb_dogrulamali_aday"]["acgozlu"]["dogru"]}/{a["rgb_dogrulamali_aday"]["acgozlu"]["yanlis"]}',
                 f'{a["rgb_dogrulamali_aday"]["birebir"]["dogru"]}/{a["rgb_dogrulamali_aday"]["birebir"]["yanlis"]}'])
L += [table(["Test", "Açgözlü: birden fazla aday doğrulayan kutu", "Açgözlü: paylaşılan kutuyla doğrulanan insan olmayan aday",
             "Birebir: birden fazla aday doğrulayan kutu", "Açgözlü RGB-doğrulamalı aday doğru/yanlış",
             "Birebir RGB-doğrulamalı aday doğru/yanlış"], rows), ""]

# ---------------------------------------------------------------- alternatifler
al = R["hava_alternatifler"]
L += ["## 5. Hava modeli: düşük işlem maliyetli alternatifler", "",
      f'Referans: mevcut 640 FP32 modeli (korundu, değiştirilmedi). Tüm alternatifler aynı ağırlıklar, aynı eşikler '
      f'({al["esikler"]["conf"]}/{al["esikler"]["nms"]}); yeniden eğitim yok. INT8 kalibrasyonu yalnız V3 hava EĞİTİM '
      f'görüntüleriyle (128 kare); test verisi kullanılmadı. {al["olcum"]}.', "",
      "Toplam kare maliyeti = ön işleme + (kırpmada termal aday çıkarımı ve kırpma) + tüm çıkarımlar (kırpmada her aday "
      "için ayrı) + son işlem (eşik, NMS, kırpma birleştirme). Dosyadan okuma hariç. RAM = oturum yükleme ve çalıştırma "
      "sırasındaki tepe RSS artışı. Kriterler 640 FP32'ye göre: recall kaybı <= 2 puan, mAP50 kaybı <= 3 puan, ortalama "
      "toplam süre en az %30 az. Kriteri sağlamayanlar da listelenmiştir.", ""]
for tn, tl in TESTS.items():
    t = al["testler"][tn]
    rows = []
    for a_, m in t["alternatifler"].items():
        ok = "EVET" if m["tum_kriterler"] else "HAYIR (" + ", ".join(
            n for n, k_ in (("recall", "kriter_recall"), ("mAP50", "kriter_mAP50"), ("süre", "kriter_sure")) if not m[k_]) + ")"
        rows.append([a_, f(m["precision"]), f(m["recall"]), f(m["f1"]), f(m["mAP50"]), m["model_mb"], m["ram_mb_tepe_artis"],
                     m["cikarim_ms_medyan"], m["cikarim_ms_p95"], m["toplam_kare_ms_medyan"], m["toplam_kare_ms_p95"],
                     m["kare_basina_cikarim_sayisi_ort"], m["recall_kaybi_puan"], m["mAP50_kaybi_puan"],
                     f'%{m["toplam_sure_azalma_yuzde"]}', ok if a_ != "640_fp32" else "referans"])
    L += [f"### {tl} ({t['goruntu']} kare)", "",
          table(["Alternatif", "P", "R", "F1", "mAP50", "Model MB", "RAM MB", "Çıkarım ms medyan", "Çıkarım ms P95",
                 "Toplam kare ms medyan", "Toplam kare ms P95", "Kare başına çıkarım", "Recall kaybı (puan)",
                 "mAP50 kaybı (puan)", "Toplam süre azalma", "Kriterler"], rows), ""]

L += ["## 6. Notlar ve sınırlar", "",
      "- Simülasyonda kazazede etiketleri termal kameranın insan bandından (298.29-312.25 K) üretilir; sıcak cansız "
      "nesneler bandın üstünde (318-326 K) tanımlıdır. Bu nedenle termal doğrulama simülasyonda iyimser sonuç verir; "
      "gerçek termal görüntüde (güneşte ısınmış yüzey, gürültü, yansıma) ayrım bu kadar temiz olmaz.",
      "- Eski kara testinde termal/derinlik, eski hava testinde derinlik kaydı yoktur; ilgili füzyon satırları yalnız "
      "yeni testte verilmiştir.",
      "- Süreler PC CPU ölçümüdür (2 thread); Gemstone kartında ölçüm yapılmamıştır.",
      ""]
(ROOT / "reports/RAPOR_V4.md").write_text("\n".join(L))
print("RAPOR yazildi", len(L))
