# V2 / V3 ve hava modeli karşılaştırması

Yöntem: kart hattı (ONNX Runtime CPU 2 thread, letterbox 114, ham [1,5,N], açgözlü NMS), IoU>=0.5; mAP 101 noktalı enterpolasyon (conf>=0.001 tespitleri). Köşeli parantez: %95 Wilson güven aralığı.

## 1. Kara (yer kamerası 320x240): V2 ve V3 aynı bağımsız test setinde

Test: 1024 görüntü (641 insanlı, 383 insansız), 743 insan kutusu. Ayrım denetimi: GEÇTİ (reports/ayrim_denetimi.json).

| Model | Eşik (conf/NMS) | Precision | Recall | F1 | mAP50 | mAP50-95 | CPU 2 thread ms (medyan) | Gemstone tahmini ms |
|---|---|---|---|---|---|---|---|---|
| V2 | 0.55/0.3 | 0.693 [0.62-0.76] | 0.167 [0.14-0.20] | 0.269 | 0.338 | 0.201 | 14.04 | ~306 |
| V3 | 0.5/0.45 | 0.768 [0.74-0.80] | 0.772 [0.74-0.80] | 0.770 | 0.808 | 0.620 | 12.88 | ~281 |

V2 eşikleri: V2 teslimindeki eşikler (değiştirilmedi). V3 eşikleri: V3 val ızgarası (conf 0.10-0.95, NMS 0.3/0.45/0.6/0.7), en yüksek F1.
Gemstone süresi: Gemstone tahmini = bu PC süresi x (364.4/16.7); kartta ölçülmedi.

## 2. Kara: senaryo alt kümeleri (görüntü düzeyi; hedef kişi o özelliği taşıyan görüntüler)

### 1) Kısmi görünürlük (hedef kişinin görünen bölgesi)

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kismi_degil | 481 | 532 | 0.709 | 0.179 [0.15-0.21] | 0.285 | 0.374 | 0.232 | 0.834 | 0.774 [0.74-0.81] | 0.803 | 0.857 | 0.677 |
| yalniz_bacak | 35 | 39 | 0.692 | 0.231 [0.13-0.38] | 0.346 | 0.479 | 0.311 | 0.658 | 0.692 [0.54-0.81] | 0.675 | 0.691 | 0.514 |
| yalniz_bas | 25 | 26 | 0.375 | 0.115 [0.04-0.29] | 0.176 | 0.203 | 0.102 | 0.809 | 0.654 [0.46-0.81] | 0.723 | 0.679 | 0.539 |
| yalniz_kol_yan | 33 | 35 | 0.900 | 0.257 [0.14-0.42] | 0.400 | 0.458 | 0.208 | 0.815 | 0.629 [0.46-0.77] | 0.710 | 0.688 | 0.407 |
| yalniz_ust_govde_bas | 80 | 87 | 0.800 | 0.046 [0.02-0.11] | 0.087 | 0.339 | 0.140 | 0.915 | 0.862 [0.77-0.92] | 0.888 | 0.925 | 0.612 |

### 1) Örtülme türü

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| acik | 191 | 205 | 0.677 | 0.205 [0.16-0.27] | 0.315 | 0.397 | 0.250 | 0.841 | 0.800 [0.74-0.85] | 0.820 | 0.881 | 0.731 |
| enkaz_kenari | 93 | 101 | 0.650 | 0.129 [0.08-0.21] | 0.215 | 0.326 | 0.183 | 0.833 | 0.693 [0.60-0.77] | 0.757 | 0.824 | 0.602 |
| golge | 78 | 90 | 0.889 | 0.178 [0.11-0.27] | 0.296 | 0.401 | 0.272 | 0.828 | 0.800 [0.71-0.87] | 0.814 | 0.885 | 0.719 |
| kismi | 173 | 187 | 0.694 | 0.134 [0.09-0.19] | 0.224 | 0.365 | 0.181 | 0.825 | 0.754 [0.69-0.81] | 0.788 | 0.783 | 0.533 |
| levha | 119 | 136 | 0.706 | 0.176 [0.12-0.25] | 0.282 | 0.362 | 0.219 | 0.828 | 0.779 [0.70-0.84] | 0.803 | 0.828 | 0.627 |

### 2) İnsan modeli (carlos yalnız testte)

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carlos | 91 | 97 | 0.627 | 0.330 [0.24-0.43] | 0.432 | 0.461 | 0.251 | 0.903 | 0.866 [0.78-0.92] | 0.884 | 0.931 | 0.710 |
| marcus | 279 | 319 | 0.726 | 0.216 [0.17-0.26] | 0.333 | 0.437 | 0.300 | 0.732 | 0.643 [0.59-0.69] | 0.684 | 0.715 | 0.530 |
| sitting | 284 | 303 | 0.792 | 0.063 [0.04-0.10] | 0.116 | 0.270 | 0.120 | 0.904 | 0.871 [0.83-0.90] | 0.887 | 0.930 | 0.734 |

### 2) Kıyafet (toz yalnız testte)

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kirmizi | 181 | 199 | 0.762 | 0.080 [0.05-0.13] | 0.145 | 0.375 | 0.183 | 0.935 | 0.864 [0.81-0.91] | 0.898 | 0.932 | 0.754 |
| orijinal | 267 | 293 | 0.805 | 0.324 [0.27-0.38] | 0.462 | 0.534 | 0.350 | 0.935 | 0.880 [0.84-0.91] | 0.907 | 0.937 | 0.738 |
| toz | 206 | 227 | 0.290 | 0.040 [0.02-0.07] | 0.070 | 0.138 | 0.066 | 0.600 | 0.542 [0.48-0.61] | 0.569 | 0.584 | 0.401 |

### 2) Yatış pozisyonu

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oturan | 284 | 303 | 0.792 | 0.063 [0.04-0.10] | 0.116 | 0.270 | 0.120 | 0.904 | 0.871 [0.83-0.90] | 0.887 | 0.930 | 0.734 |
| sirtustu | 157 | 183 | 0.766 | 0.322 [0.26-0.39] | 0.454 | 0.547 | 0.380 | 0.800 | 0.700 [0.63-0.76] | 0.746 | 0.774 | 0.575 |
| yan_sag | 46 | 51 | 0.375 | 0.118 [0.06-0.23] | 0.179 | 0.197 | 0.093 | 0.804 | 0.726 [0.59-0.83] | 0.763 | 0.814 | 0.621 |
| yan_sol | 51 | 56 | 0.583 | 0.125 [0.06-0.24] | 0.206 | 0.347 | 0.225 | 0.864 | 0.679 [0.55-0.79] | 0.760 | 0.793 | 0.583 |
| yuzustu | 116 | 126 | 0.707 | 0.230 [0.17-0.31] | 0.347 | 0.413 | 0.246 | 0.699 | 0.682 [0.60-0.76] | 0.691 | 0.737 | 0.543 |

### 3) Mesafe

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| orta_3-5m | 210 | 224 | 0.788 | 0.183 [0.14-0.24] | 0.297 | 0.444 | 0.255 | 0.832 | 0.772 [0.71-0.82] | 0.801 | 0.852 | 0.649 |
| uzak_5-8m | 213 | 245 | 0.944 | 0.139 [0.10-0.19] | 0.242 | 0.398 | 0.211 | 0.855 | 0.743 [0.68-0.79] | 0.795 | 0.850 | 0.604 |
| yakin_1.5-3m | 231 | 250 | 0.549 | 0.180 [0.14-0.23] | 0.271 | 0.322 | 0.216 | 0.811 | 0.792 [0.74-0.84] | 0.802 | 0.836 | 0.686 |

### 3) Bakış açısı (gövde eksenine göre)

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-30 (bas/ayak yonu) | 220 | 239 | 0.702 | 0.167 [0.13-0.22] | 0.270 | 0.446 | 0.265 | 0.809 | 0.778 [0.72-0.83] | 0.793 | 0.837 | 0.614 |
| 30-60 | 239 | 258 | 0.682 | 0.174 [0.13-0.23] | 0.278 | 0.348 | 0.214 | 0.854 | 0.771 [0.72-0.82] | 0.811 | 0.838 | 0.665 |
| 60-90 (yandan) | 195 | 222 | 0.745 | 0.158 [0.12-0.21] | 0.260 | 0.320 | 0.179 | 0.832 | 0.757 [0.70-0.81] | 0.792 | 0.847 | 0.651 |

### 4) Işık

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| karanlik | 125 | 81 | 0.556 | 0.062 [0.03-0.14] | 0.111 | 0.132 | 0.064 | 0.733 | 0.778 [0.68-0.85] | 0.754 | 0.814 | 0.597 |
| los | 92 | 61 | 0.565 | 0.213 [0.13-0.33] | 0.309 | 0.327 | 0.205 | 0.782 | 0.705 [0.58-0.80] | 0.741 | 0.805 | 0.622 |
| normal | 807 | 601 | 0.721 | 0.176 [0.15-0.21] | 0.283 | 0.375 | 0.226 | 0.772 | 0.779 [0.74-0.81] | 0.775 | 0.809 | 0.625 |

### 4) Hedef kutunun kontrastı (insan pikselleri / çevre parlaklık farkı)

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dusuk_<0.10 | 78 | 88 | 0.500 | 0.068 [0.03-0.14] | 0.120 | 0.178 | 0.107 | 0.824 | 0.693 [0.59-0.78] | 0.753 | 0.783 | 0.600 |
| hedef_etiketsiz | 84 | 55 | 0.789 | 0.273 [0.17-0.40] | 0.405 | 0.434 | 0.266 | 0.765 | 0.709 [0.58-0.81] | 0.736 | 0.772 | 0.584 |
| orta_0.10-0.25 | 137 | 155 | 0.650 | 0.168 [0.12-0.23] | 0.267 | 0.349 | 0.180 | 0.767 | 0.742 [0.67-0.80] | 0.754 | 0.790 | 0.593 |
| yuksek_>=0.25 | 355 | 421 | 0.737 | 0.173 [0.14-0.21] | 0.281 | 0.412 | 0.254 | 0.867 | 0.803 [0.76-0.84] | 0.834 | 0.878 | 0.679 |

### 6) Dünya (dunyaB/dunyaC eğitimde kullanılmadı)

| Grup | Görüntü | Kutu | V2 P | V2 R | V2 F1 | V2 mAP50 | V2 mAP50-95 | V3 P | V3 R | V3 F1 | V3 mAP50 | V3 mAP50-95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dunyaB_esra_v6 | 254 | 180 | 0.782 | 0.239 [0.18-0.31] | 0.366 | 0.417 | 0.272 | 0.744 | 0.789 [0.72-0.84] | 0.765 | 0.809 | 0.635 |
| dunyaC_senaryoA | 238 | 187 | 0.774 | 0.128 [0.09-0.18] | 0.220 | 0.429 | 0.233 | 0.778 | 0.770 [0.70-0.82] | 0.774 | 0.831 | 0.613 |
| sevde | 532 | 376 | 0.613 | 0.152 [0.12-0.19] | 0.243 | 0.276 | 0.163 | 0.776 | 0.766 [0.72-0.81] | 0.771 | 0.798 | 0.622 |

### 5) İnsana benzeyen nesneler ve diğer insansız görüntüler (yanlış alarm)

| Negatif türü | Görüntü | V2 FP'li görüntü oranı | V2 FP kutu | V3 FP'li görüntü oranı | V3 FP kutu |
|---|---|---|---|---|---|
| dunya_dunyaB_esra_v6 | 100 | 0.010 [0.00-0.05] | 1 | 0.220 [0.15-0.31] | 22 |
| dunya_dunyaC_senaryoA | 85 | 0.000 [0.00-0.04] | 0 | 0.165 [0.10-0.26] | 14 |
| dunya_sevde | 198 | 0.015 [0.01-0.04] | 3 | 0.121 [0.08-0.17] | 24 |
| isik_karanlik | 52 | 0.019 [0.00-0.10] | 1 | 0.231 [0.14-0.36] | 12 |
| isik_los | 37 | 0.027 [0.00-0.14] | 1 | 0.108 [0.04-0.25] | 4 |
| isik_normal | 294 | 0.007 [0.00-0.02] | 2 | 0.150 [0.11-0.19] | 44 |
| tum_negatifler | 383 | 0.010 [0.00-0.03] | 4 | 0.157 [0.12-0.20] | 60 |
| turu_benzer_nesne_cuval | 44 | 0.023 [0.00-0.12] | 1 | 0.023 [0.00-0.12] | 1 |
| turu_benzer_nesne_kukla_gri | 41 | 0.000 [0.00-0.09] | 0 | 0.024 [0.00-0.13] | 1 |
| turu_benzer_nesne_kukla_ten | 46 | 0.022 [0.00-0.11] | 1 | 0.152 [0.08-0.28] | 7 |
| turu_benzer_nesne_kutuk | 53 | 0.000 [-0.00-0.07] | 0 | 0.019 [0.00-0.10] | 1 |
| turu_benzer_nesne_rulo_hali | 58 | 0.035 [0.01-0.12] | 2 | 0.793 [0.67-0.88] | 46 |
| turu_enkaz_2-6m | 101 | 0.000 [-0.00-0.04] | 0 | 0.040 [0.02-0.10] | 4 |
| turu_genel | 40 | 0.000 [-0.00-0.09] | 0 | 0.000 [-0.00-0.09] | 0 |

kukla_ten ve rulo_hali eğitimde hiç kullanılmadı (yalnız test).

### Kutu düzeyinde recall (her insan kutusu, hedef olsun olmasın)

| Özellik | Grup | Kutu | V2 recall | V3 recall |
|---|---|---|---|---|
| bakis_acisi | 0-30 (bas/ayak yonu) | 225 | 0.164 [0.12-0.22] | 0.809 [0.75-0.85] |
| bakis_acisi | 30-60 | 242 | 0.165 [0.12-0.22] | 0.777 [0.72-0.82] |
| bakis_acisi | 60-90 (yandan) | 209 | 0.134 [0.09-0.19] | 0.737 [0.67-0.79] |
| dunya | dunyaB_esra_v6 | 180 | 0.239 [0.18-0.31] | 0.789 [0.72-0.84] |
| dunya | dunyaC_senaryoA | 187 | 0.128 [0.09-0.18] | 0.770 [0.70-0.82] |
| dunya | sevde | 376 | 0.152 [0.12-0.19] | 0.766 [0.72-0.81] |
| gorunur_bolge | kismi_degil | 504 | 0.163 [0.13-0.20] | 0.770 [0.73-0.80] |
| gorunur_bolge | yalniz_bacak | 30 | 0.233 [0.12-0.41] | 0.800 [0.63-0.91] |
| gorunur_bolge | yalniz_bas | 23 | 0.130 [0.05-0.32] | 0.652 [0.45-0.81] |
| gorunur_bolge | yalniz_kol_yan | 33 | 0.303 [0.17-0.47] | 0.636 [0.47-0.78] |
| gorunur_bolge | yalniz_ust_govde_bas | 86 | 0.035 [0.01-0.10] | 0.884 [0.80-0.94] |
| insan_modeli | bilinmiyor | 47 | 0.255 [0.15-0.40] | 0.766 [0.63-0.86] |
| insan_modeli | carlos | 84 | 0.333 [0.24-0.44] | 0.893 [0.81-0.94] |
| insan_modeli | dunya_kazazedesi_marcus | 20 | 0.350 [0.18-0.57] | 0.700 [0.48-0.85] |
| insan_modeli | marcus | 291 | 0.234 [0.19-0.29] | 0.649 [0.59-0.70] |
| insan_modeli | sitting | 301 | 0.030 [0.02-0.06] | 0.864 [0.82-0.90] |
| isik | karanlik | 81 | 0.062 [0.03-0.14] | 0.778 [0.68-0.85] |
| isik | los | 61 | 0.213 [0.13-0.33] | 0.705 [0.58-0.80] |
| isik | normal | 601 | 0.176 [0.15-0.21] | 0.779 [0.74-0.81] |
| kiyafet | kirmizi | 183 | 0.060 [0.03-0.10] | 0.896 [0.84-0.93] |
| kiyafet | orijinal | 276 | 0.319 [0.27-0.38] | 0.888 [0.84-0.92] |
| kiyafet | toz | 217 | 0.028 [0.01-0.06] | 0.530 [0.46-0.60] |
| kontrast | dusuk_<0.10 | 107 | 0.065 [0.03-0.13] | 0.635 [0.54-0.72] |
| kontrast | orta_0.10-0.25 | 189 | 0.201 [0.15-0.26] | 0.751 [0.69-0.81] |
| kontrast | yuksek_>=0.25 | 447 | 0.177 [0.14-0.21] | 0.814 [0.78-0.85] |
| mesafe | 8m+ | 68 | 0.073 [0.03-0.16] | 0.441 [0.33-0.56] |
| mesafe | orta_3-5m | 193 | 0.192 [0.14-0.25] | 0.834 [0.78-0.88] |
| mesafe | uzak_5-8m | 207 | 0.126 [0.09-0.18] | 0.773 [0.71-0.82] |
| mesafe | yakin_1.5-3m | 208 | 0.178 [0.13-0.24] | 0.832 [0.78-0.88] |
| ortulme | acik | 196 | 0.199 [0.15-0.26] | 0.781 [0.72-0.83] |
| ortulme | enkaz_kenari | 94 | 0.074 [0.04-0.15] | 0.713 [0.61-0.79] |
| ortulme | golge | 85 | 0.188 [0.12-0.28] | 0.788 [0.69-0.86] |
| ortulme | kismi | 172 | 0.134 [0.09-0.19] | 0.791 [0.72-0.84] |
| ortulme | levha | 129 | 0.155 [0.10-0.23] | 0.783 [0.70-0.85] |
| poz | oturan | 301 | 0.030 [0.02-0.06] | 0.864 [0.82-0.90] |
| poz | sirtustu | 158 | 0.348 [0.28-0.43] | 0.747 [0.67-0.81] |
| poz | yan_sag | 53 | 0.132 [0.07-0.25] | 0.604 [0.47-0.72] |
| poz | yan_sol | 51 | 0.157 [0.08-0.28] | 0.745 [0.61-0.84] |
| poz | yuzustu | 113 | 0.230 [0.16-0.32] | 0.673 [0.58-0.75] |

## 3. Hava kamerası (640x640, 30 m): RGB kazazede modeli (YOLO11n 640)

Test: 289 kare, 1145 insan kutusu (Sevde'nin dünyasının sabit 3 kazazedesi hariç 698); görünür alanı <12 px olan 1 kutu değerlendirmede yok sayıldı. Eşik (val'de seçildi): conf 0.1, NMS 0.3.

| Küme | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Tümü (sabit 3 kazazede dahil) | 0.680 [0.66-0.70] | 0.889 [0.87-0.91] | 0.770 | 0.876 | 0.756 |
| Sabit 3 kazazede hariç | 0.543 [0.51-0.57] | 0.818 [0.79-0.84] | 0.653 | 0.698 | 0.490 |
| dunyaya: dunyaB_esra_v6 (sabit hariç) | 0.401 | 0.881 [0.82-0.92] | 0.551 | 0.697 | 0.519 |
| dunyaya: dunyaC_senaryoA (sabit hariç) | 0.481 | 0.863 [0.80-0.91] | 0.618 | 0.699 | 0.465 |
| dunyaya: sevde (sabit hariç) | 0.710 | 0.772 [0.73-0.81] | 0.740 | 0.738 | 0.512 |
| isiga: karanlik (sabit hariç) | 0.700 | 0.759 [0.66-0.84] | 0.728 | 0.730 | 0.494 |
| isiga: los (sabit hariç) | 0.727 | 0.787 [0.67-0.87] | 0.756 | 0.765 | 0.548 |
| isiga: normal (sabit hariç) | 0.514 | 0.830 [0.80-0.86] | 0.635 | 0.696 | 0.490 |

Süre: CPU 2 thread medyan 49.6 ms; Gemstone tahmini ~1082 ms (Gemstone tahmini = bu PC süresi x (364.4/16.7); kartta ölçülmedi).

### Hava: kutu düzeyinde recall

| Özellik | Grup | Kutu | Recall |
|---|---|---|---|
| dunya | dunyaB_esra_v6 | 160 | 0.881 [0.82-0.92] |
| dunya | dunyaC_senaryoA | 161 | 0.863 [0.80-0.91] |
| dunya | sevde | 824 | 0.896 [0.87-0.91] |
| gorunur_bolge | kismi_degil | 511 | 0.879 [0.85-0.90] |
| gorunur_bolge | yalniz_bacak | 38 | 0.658 [0.50-0.79] |
| gorunur_bolge | yalniz_bas | 29 | 0.690 [0.51-0.83] |
| gorunur_bolge | yalniz_kol_yan | 39 | 0.564 [0.41-0.71] |
| gorunur_bolge | yalniz_ust_govde_bas | 81 | 0.679 [0.57-0.77] |
| insan_modeli | carlos | 97 | 0.938 [0.87-0.97] |
| insan_modeli | dunya_kazazedesi_marcus | 447 | 1.000 [0.99-1.00] |
| insan_modeli | marcus | 299 | 0.752 [0.70-0.80] |
| insan_modeli | sitting | 302 | 0.844 [0.80-0.88] |
| isik | karanlik | 185 | 0.892 [0.84-0.93] |
| isik | los | 139 | 0.906 [0.85-0.94] |
| isik | normal | 821 | 0.885 [0.86-0.91] |
| kiyafet | kirmizi | 193 | 0.969 [0.93-0.99] |
| kiyafet | orijinal | 286 | 0.902 [0.86-0.93] |
| kiyafet | toz | 219 | 0.575 [0.51-0.64] |
| kontrast | dusuk_<0.10 | 68 | 0.632 [0.51-0.74] |
| kontrast | orta_0.10-0.25 | 226 | 0.721 [0.66-0.78] |
| kontrast | yuksek_>=0.25 | 404 | 0.903 [0.87-0.93] |
| ortulme | acik | 201 | 0.915 [0.87-0.95] |
| ortulme | enkaz_kenari | 104 | 0.798 [0.71-0.86] |
| ortulme | golge | 80 | 0.975 [0.91-0.99] |
| ortulme | kismi | 187 | 0.652 [0.58-0.72] |
| ortulme | levha | 126 | 0.825 [0.75-0.88] |
| poz | oturan | 302 | 0.844 [0.80-0.88] |
| poz | sirtustu | 170 | 0.835 [0.77-0.88] |
| poz | yan_sag | 50 | 0.800 [0.67-0.89] |
| poz | yan_sol | 52 | 0.885 [0.77-0.95] |
| poz | yuzustu | 124 | 0.710 [0.62-0.78] |

### Hava: insana benzeyen nesneler ve sıcak tuzaklar üzerinde yanlış alarm

| Nesne | Sayı | RGB modelinin insan dediği | Oran |
|---|---|---|---|
| benzer_cuval | 70 | 3 | 0.043 [0.01-0.12] |
| benzer_kukla_gri | 58 | 1 | 0.017 [0.00-0.09] |
| benzer_kukla_ten | 64 | 50 | 0.781 [0.67-0.86] |
| benzer_kutuk | 78 | 5 | 0.064 [0.03-0.14] |
| benzer_nesne_toplam | 346 | 127 | 0.367 [0.32-0.42] |
| benzer_rulo_hali | 76 | 68 | 0.895 [0.81-0.95] |
| sicak_tuzak_318K | 178 | 3 | 0.017 [0.01-0.05] |
| sicak_tuzak_322K | 61 | 0 | 0.000 [0.00-0.06] |
| sicak_tuzak_toplam | 239 | 3 | 0.013 [0.00-0.04] |

## 4. Termal adaylar + RGB doğrulama birleştirmesi

Adaylar: hava termal >300 K, >=6 px bağlı bileşen; insan adayı = çoğu insan bandında (298.29-312.25 K) ve bir insan kutusunun içinde; diğerleri insan dışı (sıcak tuzak).

Test karelerinde 1149 insan adayı, 244 insan dışı (sıcak tuzak) adayı.

| Politika | Korunan insan adayı | Kaybedilen insan adayı | Kalan insan dışı aday |
|---|---|---|---|
| A: RGB tespiti olmayan termal adayı ele | 1095 (0.953 [0.94-0.96]) | 54 | 3 |
| B: eleme, önceliklendir (aerial_verify.py) | 1149 (1.000) | 0 | 244 (öncelik 1: 3, öncelik 2: 241) |

B'de insan adaylarının 1095 tanesi öncelik 1 (termal+RGB), 54 tanesi öncelik 2 (yalnız termal).

| İnsan adayının durumu | RGB doğrulandı / toplam | Oran |
|---|---|---|
| acik | 187/201 | 0.930 [0.89-0.96] |
| dunya_kazazedesi | 447/447 | 1.000 [0.99-1.00] |
| enkaz_kenari | 88/105 | 0.838 [0.76-0.90] |
| golge | 80/80 | 1.000 [0.95-1.00] |
| golge_(gorunur<12px) | 0/1 | 0.000 [0.00-0.79] |
| levha | 121/127 | 0.953 [0.90-0.98] |
| yalniz_bacak | 33/38 | 0.868 [0.73-0.94] |
| yalniz_bas | 25/30 | 0.833 [0.66-0.93] |
| yalniz_kol_yan | 35/39 | 0.897 [0.76-0.96] |
| yalniz_ust_govde_bas | 79/81 | 0.975 [0.91-0.99] |

## 5. Veri seti ve ayrım

```
{"kara": {"train": {"dunya_sevde": 734, "goruntu": 734, "isik_karanlik": 127, "isik_los": 157, "isik_normal": 450, "kutu": 588, "kutu_bilinmiyor": 55, "kutu_clothing_kirmizi": 162, "kutu_clothing_orijinal": 152, "kutu_clothing_yesil": 147, "kutu_dunya_kazazedesi_marcus": 72, "kutu_marcus": 67, "kutu_marcus_kirmizi": 83, "kutu_marcus_yesil": 64, "kutu_occlusion_acik": 132, "kutu_occlusion_enkaz_kenari": 81, "kutu_occlusion_golge": 55, "kutu_occlusion_kismi": 118, "kutu_occlusion_levha": 75, "kutu_pose_oturan": 247, "kutu_pose_sirtustu": 95, "kutu_pose_yan_sag": 22, "kutu_pose_yan_sol": 33, "kutu_pose_yuzustu": 64, "kutu_sitting": 85, "kutu_sitting_kirmizi": 79, "kutu_sitting_yesil": 83, "kutu_visible_region_yalniz_bacak": 16, "kutu_visible_region_yalniz_bas": 22, "kutu_visible_region_yalniz_kol_yan": 15, "kutu_visible_region_yalniz_ust_govde_bas": 65, "negatif": 237, "negatif_benzer_nesne_cuval": 42, "negatif_benzer_nesne_kukla_gri": 37, "negatif_benzer_nesne_kutuk": 58, "negatif_enkaz_2-6m": 103, "negatif_genel": 2, "pozitif": 497}, "val": {"dunya_sevde": 167, "goruntu": 167, "isik_karanlik": 32, "isik_los": 27, "isik_normal": 108, "kutu": 122, "kutu_bilinmiyor": 7, "kutu_clothing_kirmizi": 45, "kutu_clothing_orijinal": 28, "kutu_clothing_yesil": 33, "kutu_dunya_kazazedesi_marcus": 9, "kutu_marcus": 16, "kutu_marcus_kirmizi": 17, "kutu_marcus_yesil": 11, "kutu_occlusion_acik": 33, "kutu_occlusion_enkaz_kenari": 22, "kutu_occlusion_golge": 4, "kutu_occlusion_kismi": 31, "kutu_occlusion_levha": 16, "kutu_pose_oturan": 62, "kutu_pose_sirtustu": 15, "kutu_pose_yan_sag": 10, "kutu_pose_yan_sol": 3, "kutu_pose_yuzustu": 16, "kutu_sitting": 12, "kutu_sitting_kirmizi": 28, "kutu_sitting_yesil": 22, "kutu_visible_region_yalniz_bacak": 4, "kutu_visible_region_yalniz_bas": 2, "kutu_visible_region_yalniz_kol_yan": 6, "kutu_visible_region_yalniz_ust_govde_bas": 19, "negatif": 54, "negatif_benzer_nesne_cuval": 15, "negatif_benzer_nesne_kukla_gri": 10, "negatif_benzer_nesne_kutuk": 11, "negatif_enkaz_2-6m": 16, "pozitif": 113}, "test": {"dunya_dunyaB_esra_v6": 254, "dunya_dunyaC_senaryoA": 238, "dunya_sevde": 532, "goruntu": 1024, "isik_karanlik": 125, "isik_los": 92, "isik_normal": 807, "kutu": 743, "kutu_bilinmiyor": 47, "kutu_carlos": 84, "kutu_clothing_kirmizi": 183, "kutu_clothing_orijinal": 276, "kutu_clothing_toz": 217, "kutu_dunya_kazazedesi_marcus": 20, "kutu_marcus": 89, "kutu_marcus_kirmizi": 99, "kutu_marcus_toz": 103, "kutu_occlusion_acik": 196, "kutu_occlusion_enkaz_kenari": 94, "kutu_occlusion_golge": 85, "kutu_occlusion_kismi": 172, "kutu_occlusion_levha": 129, "kutu_pose_oturan": 301, "kutu_pose_sirtustu": 158, "kutu_pose_yan_sag": 53, "kutu_pose_yan_sol": 51, "kutu_pose_yuzustu": 113, "kutu_sitting": 103, "kutu_sitting_kirmizi": 84, "kutu_sitting_toz": 114, "kutu_visible_region_yalniz_bacak": 30, "kutu_visible_region_yalniz_bas": 23, "kutu_visible_region_yalniz_kol_yan": 33, "kutu_visible_region_yalniz_ust_govde_bas": 86, "negatif": 383, "negatif_benzer_nesne_cuval": 45, "negatif_benzer_nesne_kukla_gri": 43, "negatif_benzer_nesne_kukla_ten": 49, "negatif_benzer_nesne_kutuk": 60, "negatif_benzer_nesne_rulo_hali": 62, "negatif_enkaz_2-6m": 104, "negatif_genel": 7, "pozitif": 641}}, "kara_atilan": {"belirsiz_etiket_test": 27, "belirsiz_etiket_val": 9, "belirsiz_etiket_train": 33, "teste_yakin_kamera_train": 191, "teste_yakin_kamera_val": 90, "test_V2_egitimine_benzer": 13, "teste_benzer_train": 64, "teste_benzer_val": 10, "val_traine_benzer": 2}, "v3_egitim": {"train": 1352, "val": 333}}
```

```
{"kara": {"test_goruntu": 1024, "test_ile_egitim_veya_V2_piksel_ayni": 0, "test_kendi_icinde_ayni": 0, "test_ile_V3_egitim_val_MAD_le_3": 0, "test_ile_V3_egitim_val_en_kucuk_MAD": 3.006, "yalniz_test_turu_egitim_val_kutu": 0, "yalniz_test_nesnesi_egitim_val_bakis": 0, "gorulmemis_dunya_egitim_val": 0, "teste_yakin_egitim_kamerasi": 0, "gecti": true}, "hava": {"bolumler_arasi_piksel_ayni": 0, "bolum_disi_hucrede_nesne": 0, "yalniz_test_ogesi_test_disinda": 0, "gorulmemis_dunya_test_disinda": 0, "gecti": true}, "gecti": true}
```
