# V4 Teslim Raporu — Güvenilir multimodal kazazede algılama

Bu sürüm V2, V3 ve hava modelinin, veri setlerinin ve raporlarının ÜZERİNE YAZMAZ (ayrı klasör `arzu_v4`; teslim öncesi SHA-256 karşılaştırması `logs/v3_sha_kontrol.txt`, `logs/v2_sha_kontrol.txt`).

**Süreler bu PC'nin CPU'sunda (ONNX Runtime, 2 thread) ölçülmüştür. Gemstone kartında ölçüm yapılmamıştır; bu süreler Gemstone ölçümü değildir.**

## 1. Veri

Eski test seti hiçbir eğitime girmedi ve değiştirilmedi. Yeni eğitim örnekleri ve yeni bağımsız test örnekleri üretildi. V4 eğitim seti = V3'ün eğitim seti (V2 train/val + V3 train/val) + yeni train/val.

| Bölüm | Görüntü | Kazazedeli | Kazazedesiz | Kazazede kutusu |
|---|---|---|---|---|
| Yeni eğitim (kara) | 206 | 130 | 76 | 167 |
| Yeni doğrulama (kara) | 44 | 26 | 18 | 37 |
| Yeni test (kara) | 456 | 260 | 196 | 330 |

V4 eğitim seti toplamı: train 1558, val 377 görüntü. Eski kara testi: 1024 görüntü.

Yeni kara testinin içeriği (istenen başlıklar):

| Başlık | Sayı |
|---|---|
| Rulo halıya bakan kazazedesiz görüntü | 20 |
| Mankene bakan kazazedesiz görüntü | 21 |
| İnsan biçimli enkaza bakan kazazedesiz görüntü | 16 |
| Sıcak cansız nesneye bakan kazazedesiz görüntü | 78 |
| Tozlu kıyafetli kazazede kutusu | 114 |
| Yalnız başı görünen | 16 |
| Yalnız kolu/yanı görünen | 21 |
| Yalnız bacağı görünen | 12 |
| Yalnız üst gövde/başı görünen (oturan) | 52 |
| Kısmen örtülü (levha / enkaz kenarı) | 78 |
| Yoğun gölgede | 46 |
| Düşük ışıkta çekilmiş görüntü | 27 |
| Yeni dünyada (D, Sahra-Esra B2 yıkıntısı) görüntü | 330 |
| Birbirine yakın (1.0-1.8 m) birden fazla kazazede kutusu | 119 |
| Kazazede bulunmayan görüntü | 196 |

Yeni kamera açıları/mesafeleri: yer kamerası 1.5-3 / 3-5 / 5-8 m bantlarında, hedefe göre ±28° sapmayla, yeni sahnelerde rastgele konumlanır; dünya D'nin hiçbir konumu daha önce kullanılmadı.

Yeni hava seti: val 20 kare (füzyon kontrolü için), yeni test 133 kare. Hava modeli yeniden eğitilmedi.

### Ayrım denetimi (görüntü, dünya, sahne düzeyi)

Sonuç: **GECTI**

| Karşılaştırma | Aynı piksel | Neredeyse aynı (fark<=3) | En küçük fark |
|---|---|---|---|
| kara: v4_egitim__eski_test | 0 | 0 | 3.006 |
| kara: v4_egitim__yeni_test | 0 | 0 | 3.002 |
| kara: yeni_test__eski_test | 0 | 0 | 3.079 |
| hava: yeni_test__v3_egitim_val | 0 | 44 | 0.028 |
| hava: yeni_test__eski_test | 0 | 44 | 0.014 |
| hava: yeni_val__yeni_test | 0 | 20 | 0.026 |

Hava satırlarındaki 'neredeyse aynı' sayıları: hava kamerası 30 m'den hep aynı sabit sahneye baktığı için küçük önizlemede (80x60) kareler yalnız yerleştirilen küçük nesnelerle ayrışır; piksel düzeyinde aynı kare yoktur ve her kare farklı bir sahnedir (sahne kimlikleri ayrık). Hava modeli V4'te yeniden eğitilmedi.

Dünya/bölüm dağılımı: {'test_yeni|dunyaD_sahra_esra_B2': 419, 'test_yeni|sevde': 170, 'train|sevde': 292, 'val|sevde': 64}. V3 eğitim dünyaları: ['sevde'].

Hem eğitim/val hem test görüntüsü olan sahne: 0; V3 ile ortak sahne kimliği: 0; kendi bölüm hücresi dışında insan/nesne: 0; eğitim/val sahnesinde test-yalnız tür: 0 (test-yalnız türler: carlos, carlos_toz, enkaz_insan_B, kukla_koyu, rulo_hali_mavi).

## 2. V2, V3 ve V4 aynı confidence/NMS eşiklerinde (kara kamerası)

Eşleşme IoU >= 0.5. Negatif sütunlar: o nesneye bakan kazazedesiz görüntülerden yanlış pozitif içerenler.

### ESKİ test (V3 teslimindeki, değiştirilmedi) (1024 görüntü)

**conf/NMS = 0.55/0.30** (V2 eşiği)

| Model | P | R | F1 | TP | FP | FN | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.693 | 0.167 | 0.269 | 124 | 55 | 619 | 2/58 (%3.5) | 1/87 (%1.1) | - | - | 6/217 (0.028) | 23/172 (0.134) |
| V3 | 0.783 | 0.756 | 0.769 | 562 | 156 | 181 | 45/58 (%77.6) | 6/87 (%6.9) | - | - | 109/217 (0.502) | 133/172 (0.773) |
| V4 | 0.934 | 0.822 | 0.875 | 611 | 43 | 132 | 1/58 (%1.7) | 1/87 (%1.1) | - | - | 157/217 (0.724) | 141/172 (0.820) |

**conf/NMS = 0.50/0.45** (V3 eşiği)

| Model | P | R | F1 | TP | FP | FN | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.692 | 0.175 | 0.279 | 130 | 58 | 613 | 3/58 (%5.2) | 2/87 (%2.3) | - | - | 7/217 (0.032) | 23/172 (0.134) |
| V3 | 0.768 | 0.772 | 0.770 | 574 | 173 | 169 | 46/58 (%79.3) | 8/87 (%9.2) | - | - | 115/217 (0.530) | 136/172 (0.791) |
| V4 | 0.925 | 0.830 | 0.875 | 617 | 50 | 126 | 1/58 (%1.7) | 2/87 (%2.3) | - | - | 160/217 (0.737) | 142/172 (0.826) |

**conf/NMS = 0.65/0.45** (füzyon sistemi karşılaştırma ayarı)

| Model | P | R | F1 | TP | FP | FN | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.729 | 0.148 | 0.246 | 110 | 41 | 633 | 2/58 (%3.5) | 1/87 (%1.1) | - | - | 3/217 (0.014) | 19/172 (0.111) |
| V3 | 0.817 | 0.727 | 0.769 | 540 | 121 | 203 | 41/58 (%70.7) | 5/87 (%5.8) | - | - | 102/217 (0.470) | 125/172 (0.727) |
| V4 | 0.957 | 0.783 | 0.862 | 582 | 26 | 161 | 0/58 (%0.0) | 1/87 (%1.1) | - | - | 143/217 (0.659) | 128/172 (0.744) |

### YENİ bağımsız test (456 görüntü)

**conf/NMS = 0.55/0.30** (V2 eşiği)

| Model | P | R | F1 | TP | FP | FN | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.466 | 0.082 | 0.139 | 27 | 31 | 303 | 3/19 (%15.8) | 0/20 (%0.0) | 0/16 (%0.0) | 1/77 (%1.3) | 1/114 (0.009) | 5/101 (0.050) |
| V3 | 0.613 | 0.615 | 0.614 | 203 | 128 | 127 | 8/19 (%42.1) | 3/20 (%15.0) | 0/16 (%0.0) | 15/77 (%19.5) | 33/114 (0.289) | 66/101 (0.653) |
| V4 | 0.757 | 0.624 | 0.684 | 206 | 66 | 124 | 0/19 (%0.0) | 0/20 (%0.0) | 0/16 (%0.0) | 2/77 (%2.6) | 46/114 (0.404) | 59/101 (0.584) |

**conf/NMS = 0.50/0.45** (V3 eşiği)

| Model | P | R | F1 | TP | FP | FN | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.406 | 0.085 | 0.140 | 28 | 41 | 302 | 3/19 (%15.8) | 0/20 (%0.0) | 0/16 (%0.0) | 1/77 (%1.3) | 1/114 (0.009) | 5/101 (0.050) |
| V3 | 0.582 | 0.624 | 0.602 | 206 | 148 | 124 | 8/19 (%42.1) | 3/20 (%15.0) | 2/16 (%12.5) | 18/77 (%23.4) | 34/114 (0.298) | 66/101 (0.653) |
| V4 | 0.728 | 0.664 | 0.694 | 219 | 82 | 111 | 1/19 (%5.3) | 0/20 (%0.0) | 0/16 (%0.0) | 3/77 (%3.9) | 50/114 (0.439) | 60/101 (0.594) |

**conf/NMS = 0.65/0.45** (füzyon sistemi karşılaştırma ayarı)

| Model | P | R | F1 | TP | FP | FN | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.533 | 0.073 | 0.128 | 24 | 21 | 306 | 2/19 (%10.5) | 0/20 (%0.0) | 0/16 (%0.0) | 0/77 (%0.0) | 1/114 (0.009) | 5/101 (0.050) |
| V3 | 0.652 | 0.573 | 0.610 | 189 | 101 | 141 | 8/19 (%42.1) | 3/20 (%15.0) | 0/16 (%0.0) | 14/77 (%18.2) | 27/114 (0.237) | 58/101 (0.574) |
| V4 | 0.811 | 0.585 | 0.680 | 193 | 45 | 137 | 0/19 (%0.0) | 0/20 (%0.0) | 0/16 (%0.0) | 2/77 (%2.6) | 41/114 (0.360) | 56/101 (0.554) |

## 3. Her modelin doğrulama setinde seçilen eşikleri (ayrı tablo)

Eşikler yalnız doğrulama setinde seçildi; test setinde eşik optimizasyonu yapılmadı. mAP50 eşikten bağımsızdır.

### ESKİ test (V3 teslimindeki, değiştirilmedi)

| Model | conf/NMS | P | R | F1 | TP | FP | FN | mAP50 | mAP50-95 | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R | CPU ms (PC) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.55/0.30 | 0.693 | 0.167 | 0.269 | 124 | 55 | 619 | 0.338 | 0.201 | 2/58 (%3.5) | 1/87 (%1.1) | - | - | 6/217 (0.028) | 23/172 (0.134) | 12.1 |
| V3 | 0.50/0.45 | 0.768 | 0.772 | 0.770 | 574 | 173 | 169 | 0.808 | 0.620 | 46/58 (%79.3) | 8/87 (%9.2) | - | - | 115/217 (0.530) | 136/172 (0.791) | 12.0 |
| V4 | 0.50/0.30 | 0.928 | 0.830 | 0.876 | 617 | 48 | 126 | 0.913 | 0.716 | 1/58 (%1.7) | 2/87 (%2.3) | - | - | 160/217 (0.737) | 142/172 (0.826) | 11.7 |

### YENİ bağımsız test

| Model | conf/NMS | P | R | F1 | TP | FP | FN | mAP50 | mAP50-95 | Rulo halı | Manken | İnsan biçimli enkaz | Sıcak cansız nesne | Tozlu R | Yalnız uzuv R | CPU ms (PC) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V2 | 0.55/0.30 | 0.466 | 0.082 | 0.139 | 27 | 31 | 303 | 0.166 | 0.081 | 3/19 (%15.8) | 0/20 (%0.0) | 0/16 (%0.0) | 1/77 (%1.3) | 1/114 (0.009) | 5/101 (0.050) | 12.1 |
| V3 | 0.50/0.45 | 0.582 | 0.624 | 0.602 | 206 | 148 | 124 | 0.559 | 0.394 | 8/19 (%42.1) | 3/20 (%15.0) | 2/16 (%12.5) | 18/77 (%23.4) | 34/114 (0.298) | 66/101 (0.653) | 11.8 |
| V4 | 0.50/0.30 | 0.734 | 0.651 | 0.690 | 215 | 78 | 115 | 0.682 | 0.464 | 1/19 (%5.3) | 0/20 (%0.0) | 0/16 (%0.0) | 3/77 (%3.9) | 49/114 (0.430) | 59/101 (0.584) | 11.7 |

Eşik kaynakları: V2: V2 teslimi: V2 val ızgarası (değiştirilmedi); V3: V3 teslimi: V3 val ızgarası (değiştirilmedi); V4: V4: dataset_v4_egitim/val ızgarası (377 görüntü), en yüksek F1

Yalnız uzvu görünen kazazedeler, bölgeye göre (val eşikleri):

| Test | Model | Görünen bölge | Bulunan/toplam (R) |
|---|---|---|---|
| ESKİ test | V2 | yalniz_bas | 3/23 (0.130) |
| ESKİ test | V2 | yalniz_kol_yan | 10/33 (0.303) |
| ESKİ test | V2 | yalniz_bacak | 7/30 (0.233) |
| ESKİ test | V2 | yalniz_ust_govde_bas | 3/86 (0.035) |
| ESKİ test | V3 | yalniz_bas | 15/23 (0.652) |
| ESKİ test | V3 | yalniz_kol_yan | 21/33 (0.636) |
| ESKİ test | V3 | yalniz_bacak | 24/30 (0.800) |
| ESKİ test | V3 | yalniz_ust_govde_bas | 76/86 (0.884) |
| ESKİ test | V4 | yalniz_bas | 16/23 (0.696) |
| ESKİ test | V4 | yalniz_kol_yan | 23/33 (0.697) |
| ESKİ test | V4 | yalniz_bacak | 24/30 (0.800) |
| ESKİ test | V4 | yalniz_ust_govde_bas | 79/86 (0.919) |
| YENİ bağımsız test | V2 | yalniz_bas | 1/16 (0.062) |
| YENİ bağımsız test | V2 | yalniz_kol_yan | 2/21 (0.095) |
| YENİ bağımsız test | V2 | yalniz_bacak | 2/12 (0.167) |
| YENİ bağımsız test | V2 | yalniz_ust_govde_bas | 0/52 (0.000) |
| YENİ bağımsız test | V3 | yalniz_bas | 7/16 (0.438) |
| YENİ bağımsız test | V3 | yalniz_kol_yan | 10/21 (0.476) |
| YENİ bağımsız test | V3 | yalniz_bacak | 8/12 (0.667) |
| YENİ bağımsız test | V3 | yalniz_ust_govde_bas | 41/52 (0.788) |
| YENİ bağımsız test | V4 | yalniz_bas | 5/16 (0.312) |
| YENİ bağımsız test | V4 | yalniz_kol_yan | 10/21 (0.476) |
| YENİ bağımsız test | V4 | yalniz_bacak | 5/12 (0.417) |
| YENİ bağımsız test | V4 | yalniz_ust_govde_bas | 39/52 (0.750) |

## 4. RGB-termal-derinlik birleşimi

### 4.1 Kara kamerası (öncelikli)

Model V4, eşik 0.50/0.30 (val). Test: yeni test (termal ve derinlik yalnız yeni toplamada kayıtlı; eski kara testinde termal/derinlik görüntüsü yok). Füzyon parametreleri yeni val setinde seçildi: {'termal_insan_bandi_orani_esigi': 0.2, 'derinlik_tutarlilik_esigi_m': 2.0, 'azami_fiziksel_boyut_m': 2.2, 'val_goruntu': 44}.

Aday = V4'ün her RGB tespiti. RGB+T: kutudaki insan bandı (298.29-312.25 K) piksel oranı >= eşik. RGB+T+D: ek olarak insan bandı piksellerinin medyan derinliği kutudaki ön yüzey derinliğiyle (20. yüzdelik) tutarlı ve kutunun fiziksel boyutu <= 2.2 m. TN = füzyonun reddettiği yanlış RGB tespiti; kaybedilen = RGB'nin doğru bulduğu ama füzyonun reddettiği kazazede.

| Mod | P | R | F1 | TP | FP | TN | FN | FP azalma | Füzyonla kaybedilen gerçek kazazede |
|---|---|---|---|---|---|---|---|---|---|
| yalniz_RGB | 0.734 | 0.651 | 0.690 | 215 | 78 | 0 | 115 | %0.0 | 0 |
| RGB+Termal | 0.801 | 0.645 | 0.715 | 213 | 53 | 25 | 117 | %32.0 | 2 |
| RGB+Termal+Derinlik | 0.797 | 0.630 | 0.704 | 208 | 53 | 25 | 122 | %32.0 | 7 |

Yanlış pozitiflerin kaynağa göre dağılımı (FP sayısı):

| Kaynak | yalniz_RGB | RGB+Termal | RGB+Termal+Derinlik | RGB+T+D azalma |
|---|---|---|---|---|
| rulo_hali | 1 | 0 | 0 | %100.0 |
| manken | 0 | 0 | 0 | - |
| sicak_cansiz_nesne | 3 | 0 | 0 | %100.0 |
| insan_bicimli_enkaz | 0 | 0 | 0 | - |
| diger_benzer_nesne | 0 | 0 | 0 | - |
| enkaz_veya_genel | 2 | 0 | 0 | %100.0 |
| pozitif_goruntu | 71 | 53 | 53 | %25.4 |

### 4.2 Hava kamerası: katı ve yumuşak füzyon

Model: mevcut hava_yolo11n_640 FP32 (V3, değiştirilmedi), eşik 0.1/0.3.

Birim = termal aday (>300 K, 9 px gruplama, >= 6 px) ile birebir eşleşen RGB tespiti çifti, eşleşmeyen termal aday veya eşleşmeyen RGB tespiti. Doğru = birim merkezi bir kazazede kutusunda (kazazede başına tek birim). T desteği: adayın insan bandı oranı >= 0.5. D desteği: derinlikten fiziksel alan 0.03-1.5 m² ve çevreye göre yükseklik -0.2..1.3 m. Katı: yalnız destekli birimler çıktı. Yumuşak: tüm birimler çıktı, öncelik 1 = RGB+T(+D) destekli, 2 = RGB desteksiz termal aday (SİLİNMEZ), 3 = yalnız RGB. Belirsiz (<12 px) ve sabit dünya kazazedeleri yok sayılır.

#### ESKİ test (V3 teslimindeki, değiştirilmedi) (289 kare; derinlik kaydı yok, D satırı yok)

| Mod (birebir eşleştirme) | P | R | F1 | TP | FP | TN | FN | FP azalma (RGB'ye göre) | Füzyonla kaybedilen gerçek kazazede (herhangi bir sensörün bulduğu) | RGB'nin bulup füzyonun kaybettiği |
|---|---|---|---|---|---|---|---|---|---|---|
| yalniz_RGB | 0.618 | 0.930 | 0.742 | 649 | 402 | 246 | 49 | %0.0 | 49 | 0 |
| RGB+Termal_kati | 1.000 | 0.927 | 0.962 | 647 | 0 | 648 | 51 | %100.0 | 51 | 2 |
| yumusak_onceliklendirme | 0.519 | 1.000 | 0.683 | 698 | 648 | 0 | 0 | %-61.2 | 0 | 0 |

Yumuşak füzyonda gerçek kazazedelerin sıralamadaki konumu (kare içi, 1 = en üst): medyan 2.0, ortalama 1.91, P90 3.0; öncelik dağılımı {'oncelik_1': 647, 'oncelik_2': 49, 'oncelik_3': 2}; gerçek kazazedenin önünde kalan yanlış aday ortalaması 0.007; önünde hiç yanlış aday olmayan gerçek kazazede oranı %99.7.

#### YENİ bağımsız test (133 kare)

| Mod (birebir eşleştirme) | P | R | F1 | TP | FP | TN | FN | FP azalma (RGB'ye göre) | Füzyonla kaybedilen gerçek kazazede (herhangi bir sensörün bulduğu) | RGB'nin bulup füzyonun kaybettiği |
|---|---|---|---|---|---|---|---|---|---|---|
| yalniz_RGB | 0.202 | 0.817 | 0.324 | 196 | 773 | 130 | 44 | %0.0 | 44 | 0 |
| RGB+Termal_kati | 0.946 | 0.804 | 0.869 | 193 | 11 | 892 | 47 | %98.6 | 47 | 3 |
| RGB+Termal+Derinlik_kati | 0.946 | 0.800 | 0.867 | 192 | 11 | 892 | 48 | %98.6 | 48 | 4 |
| yumusak_onceliklendirme | 0.210 | 1.000 | 0.347 | 240 | 903 | 0 | 0 | %-16.8 | 0 | 0 |

Yumuşak füzyonda gerçek kazazedelerin sıralamadaki konumu (kare içi, 1 = en üst): medyan 2.0, ortalama 1.84, P90 3.0; öncelik dağılımı {'oncelik_1': 192, 'oncelik_2': 45, 'oncelik_3': 3}; gerçek kazazedenin önünde kalan yanlış aday ortalaması 0.067; önünde hiç yanlış aday olmayan gerçek kazazede oranı %95.0.

### 4.3 Birebir eşleştirme (bir RGB kutusu yalnız bir termal adayı doğrulayabilir)

Eski kural (V3, açgözlü): her termal aday, merkezi 15 px içindeki en güvenli RGB kutusuyla doğrulanır; aynı kutu birden fazla adayı doğrulayabilir. Yeni kural (V4, `aerial_verify.pair_one_to_one`): aynı kapı, Macar algoritmasıyla birebir eşleştirme. Adaylar yine silinmez (yumuşak önceliklendirme korunur).

| Test | Açgözlü: birden fazla aday doğrulayan kutu | Açgözlü: paylaşılan kutuyla doğrulanan insan olmayan aday | Birebir: birden fazla aday doğrulayan kutu | Açgözlü RGB-doğrulamalı aday doğru/yanlış | Birebir RGB-doğrulamalı aday doğru/yanlış |
|---|---|---|---|---|---|
| ESKİ test | 1 | 0 | 0 | 648/3 | 647/3 |
| YENİ bağımsız test | 2 | 0 | 0 | 206/24 | 204/24 |

## 5. Hava modeli: düşük işlem maliyetli alternatifler

Referans: mevcut 640 FP32 modeli (korundu, değiştirilmedi). Tüm alternatifler aynı ağırlıklar, aynı eşikler (0.1/0.3); yeniden eğitim yok. INT8 kalibrasyonu yalnız V3 hava EĞİTİM görüntüleriyle (128 kare); test verisi kullanılmadı. PC CPU, ONNX Runtime 2 thread; Gemstone ölçümü değil.

Toplam kare maliyeti = ön işleme + (kırpmada termal aday çıkarımı ve kırpma) + tüm çıkarımlar (kırpmada her aday için ayrı) + son işlem (eşik, NMS, kırpma birleştirme). Dosyadan okuma hariç. RAM = oturum yükleme ve çalıştırma sırasındaki tepe RSS artışı. Kriterler 640 FP32'ye göre: recall kaybı <= 2 puan, mAP50 kaybı <= 3 puan, ortalama toplam süre en az %30 az. Kriteri sağlamayanlar da listelenmiştir.

### ESKİ test (V3 teslimindeki, değiştirilmedi) (289 kare)

| Alternatif | P | R | F1 | mAP50 | Model MB | RAM MB | Çıkarım ms medyan | Çıkarım ms P95 | Toplam kare ms medyan | Toplam kare ms P95 | Kare başına çıkarım | Recall kaybı (puan) | mAP50 kaybı (puan) | Toplam süre azalma | Kriterler |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 640_fp32 | 0.543 | 0.818 | 0.653 | 0.698 | 10.17 | 139.6 | 44.02 | 45.8 | 47.21 | 49.27 | 1.0 | 0.0 | 0.0 | %0.0 | referans |
| 480_fp32 | 0.649 | 0.742 | 0.693 | 0.679 | 10.1 | 101.7 | 24.41 | 25.89 | 28.73 | 30.51 | 1.0 | 7.6 | 1.93 | %39.0 | HAYIR (recall) |
| 416_fp32 | 0.635 | 0.682 | 0.657 | 0.608 | 10.08 | 80.7 | 18.41 | 19.82 | 21.62 | 23.2 | 1.0 | 13.62 | 9.02 | %54.2 | HAYIR (recall, mAP50) |
| 320_fp32 | 0.617 | 0.533 | 0.572 | 0.462 | 10.05 | 72.8 | 10.86 | 12.1 | 13.25 | 14.65 | 1.0 | 28.51 | 23.6 | %71.9 | HAYIR (recall, mAP50) |
| 640_int8 | 0.496 | 0.805 | 0.614 | 0.636 | 3.09 | 85.5 | 21.9 | 23.43 | 24.9 | 26.97 | 1.0 | 1.29 | 6.23 | %47.1 | HAYIR (mAP50) |
| kirpma_160 | 0.730 | 0.809 | 0.768 | 0.799 | 10.02 | 67.6 | 16.56 | 27.56 | 23.31 | 38.49 | 4.82 | 0.86 | -10.05 | %51.6 | EVET |
| kirpma_160+tam_kare_her_5 | 0.670 | 0.814 | 0.735 | 0.775 | 20.19 | 158.9 | 19.72 | 67.45 | 28.36 | 79.62 | 5.02 | 0.43 | -7.65 | %28.7 | HAYIR (süre) |
| kirpma_160+tam_kare_her_10 | 0.701 | 0.811 | 0.752 | 0.787 | 20.19 | 158.7 | 17.78 | 62.15 | 25.0 | 72.48 | 4.92 | 0.72 | -8.85 | %39.7 | EVET |

### YENİ bağımsız test (133 kare)

| Alternatif | P | R | F1 | mAP50 | Model MB | RAM MB | Çıkarım ms medyan | Çıkarım ms P95 | Toplam kare ms medyan | Toplam kare ms P95 | Kare başına çıkarım | Recall kaybı (puan) | mAP50 kaybı (puan) | Toplam süre azalma | Kriterler |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 640_fp32 | 0.163 | 0.658 | 0.261 | 0.354 | 10.17 | 138.3 | 45.82 | 47.98 | 49.11 | 51.38 | 1.0 | 0.0 | 0.0 | %0.0 | referans |
| 480_fp32 | 0.208 | 0.562 | 0.304 | 0.352 | 10.1 | 99.1 | 25.24 | 26.59 | 29.04 | 30.82 | 1.0 | 9.58 | 0.15 | %40.6 | HAYIR (recall) |
| 416_fp32 | 0.273 | 0.529 | 0.360 | 0.354 | 10.08 | 75.4 | 18.76 | 19.81 | 21.87 | 23.01 | 1.0 | 12.91 | 0.03 | %55.4 | HAYIR (recall) |
| 320_fp32 | 0.197 | 0.367 | 0.257 | 0.241 | 10.05 | 71.0 | 11.27 | 12.0 | 13.75 | 14.56 | 1.0 | 29.16 | 11.33 | %72.0 | HAYIR (recall, mAP50) |
| 640_int8 | 0.145 | 0.658 | 0.237 | 0.324 | 3.09 | 86.9 | 22.12 | 23.23 | 25.32 | 26.99 | 1.0 | 0.0 | 3.03 | %48.5 | HAYIR (mAP50) |
| kirpma_160 | 0.353 | 0.637 | 0.455 | 0.453 | 10.02 | 64.8 | 13.63 | 23.74 | 19.39 | 33.29 | 4.02 | 2.08 | -9.93 | %60.2 | HAYIR (recall) |
| kirpma_160+tam_kare_her_5 | 0.267 | 0.629 | 0.375 | 0.405 | 20.19 | 160.8 | 15.12 | 66.27 | 21.99 | 77.28 | 4.22 | 2.91 | -5.14 | %39.0 | HAYIR (recall) |
| kirpma_160+tam_kare_her_10 | 0.306 | 0.633 | 0.412 | 0.430 | 20.19 | 155.9 | 14.08 | 61.03 | 20.8 | 72.29 | 4.12 | 2.5 | -7.59 | %48.4 | HAYIR (recall) |

## 6. Notlar ve sınırlar

- Simülasyonda kazazede etiketleri termal kameranın insan bandından (298.29-312.25 K) üretilir; sıcak cansız nesneler bandın üstünde (318-326 K) tanımlıdır. Bu nedenle termal doğrulama simülasyonda iyimser sonuç verir; gerçek termal görüntüde (güneşte ısınmış yüzey, gürültü, yansıma) ayrım bu kadar temiz olmaz.
- Eski kara testinde termal/derinlik, eski hava testinde derinlik kaydı yoktur; ilgili füzyon satırları yalnız yeni testte verilmiştir.
- Süreler PC CPU ölçümüdür (2 thread); Gemstone kartında ölçüm yapılmamıştır.
