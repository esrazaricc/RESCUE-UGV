# Perception Runtime V1: karşılaştırmalı performans raporu

Ölçüm tarihi 11.12.2026. Ham sayılar `REGRESSION.json` ve `BENCHMARK.json` dosyalarındadır.
**Tüm süreler yerel PC CPU'sunda (WSL2) ölçülmüştür. Gemstone O1 kartında test yapılmadı; bu değerler kart performansı değildir.**

## 1. Model sabitleme
| Model | SHA-256 | Durum |
|---|---|---|
| V4 kara `v4_kara_320.onnx` | `97d2df64…83f5` | Teslim kopyasıyla aynı; ağırlık değişikliği yok |
| Hava `hava_yolo11n_640.onnx` | `2a875a1c…ce70` | Teslim kopyasıyla aynı; ağırlık değişikliği yok |

Eski testler ve veri setleri değiştirilmedi, yalnızca okundu. Test seti eşik seçiminde kullanılmadı.

## 2. Mevcut sonuçlarla tutarlılık
Kullanılan veri: kara `dataset_kara_v4/test_yeni` (456 görüntü, 330 kutu); hava `dataset_hava_v4/test_yeni` (133 görüntü).

| Kontrol | Mevcut sonuç (kaynak) | Runtime | Uyum |
|---|---|---|---|
| Kara RGB, 0,50/0,45 | 219 / 82 / 111, F1 %69,41 (Esra karşılaştırması, `sonuclar_v4.json`) | 219 / 82 / 111, F1 %69,41 | ✅ |
| Kara RGB + Esra termal kuralı, 0,50/0,45 | 219 / 59 / 111, F1 %72,04 (Esra ablasyonu) | 219 / 59 / 111, F1 %72,04 | ✅ |
| Kara RGB, val eşiği 0,50/0,30 | 215 / 78 / 115, F1 %69,02 (`sonuclar_v4.json` kara_fuzyon) | 215 / 78 / 115 | ✅ |
| Kara RGB+termal (bant oranı ≥0,20, val) | 213 / 53 / 117, F1 %71,48 | 213 / 53 / 117 | ✅ |
| Kara RGB+termal+derinlik görünümü | 208 / 53 / 122, F1 %70,39 | 208 / 53 / 122 | ✅ |
| Kara kutuları, `edge_pipeline` ile kare bazında | – | 456/456 karede aynı (her iki eşik çiftinde) | ✅ |
| Hava adayları, mevcut kodla kare bazında (durum, RGB güveni, termal oran, derinlik denetimi) | `edge_pipeline` + `thermal_candidates_from` + `pair_one_to_one` + `aerial_depth_ok` | 133/133 karede aynı; 1275 aday (360 eşleşmiş, 174 yalnız termal, 741 yalnız RGB) | ✅ |
| Hava füzyon metrikleri, birebir eşleştirme | RGB 196/773/44; RGB+T katı 193/11/47; RGB+T+D katı 192/11/48; yumuşak 240/903/0 | Mevcut kodla yeniden üretildi, sayılar aynı | ✅ |

Tablodaki sayılar TP / FP / FN sırasındadır.

Notlar:
- **Varsayılan eşikler:** Runtime varsayılanı yalnızca doğrulama verisinden seçilmiş eşikleri kullanır: kara 0,50/0,30 ve termal bant oranı ≥0,20; hava 0,10/0,30. Esra'nın 12 piksel / %3 kuralı val'de seçilmediği için varsayılan değildir; yalnızca karşılaştırma amacıyla uygulanmıştır.
- **Filtreli görünüm:** Runtime aday silmez. "RGB+termal" satırları, `thermal_support` ve `localization_ready` alanlarına göre filtrelenmiş görünümlerdir; aday havuzu RGB satırıdır.
- **Hava termal parametreleri:** 300 K, 9 px, ≥6 px, bant oranı ≥0,5 ve 15 px kapı, mevcut V3/V4 tanımlarıdır. Bunların val'de seçildiğine dair bir kayıt bulamadım. Test üzerinde ayarlanmadılar.

## 3. CPU gecikmesi ve RAM
Platform: Intel i7-12700H, WSL2, ONNX Runtime 1.32.0, `CPUExecutionProvider`, intra-op 2 thread. NPU kullanılmadı.
Her kaynak için 100 kare ölçüldü; ilk 5 warm-up karesi ölçüme dahil edilmedi.

| ms, P50 / P95 | pre | infer | NMS | füzyon | toplam |
|---|---|---|---|---|---|
| Kara V4 (320) | 0,67 / 1,07 | 15,92 / 20,12 | 0,22 / 0,43 | 0,28 / 0,70 | **17,62 / 21,53** |
| Hava 640 | 5,97 / 8,60 | 61,58 / 76,21 | 0,46 / 0,83 | 27,87 / 33,88 | **99,07 / 115,12** |

Ek bilgiler:
- **İlk yükleme:** Kara modeli 62,7 ms yükleme ve 68,9 ms warm-up (3 çalıştırma). Hava modeli 55,9 ms yükleme ve 311,6 ms warm-up. Runtime'ın toplam başlatma süresi 581 ms.
- **Toplam süre:** Girdi doğrulamayı da içeren tek `infer()` çağrısının süresidir. Kara ve hava süreleri ayrı işlemlerdir; toplanarak uçtan uca FPS ilan edilemez.
- **RAM (tüm Python süreci):** Başlangıçta 74,3 MB, iki model yüklendikten sonra 235,7 MB. Çıkarım sırasındaki en yüksek RSS 668,2 MB'tır; bunun 417,5 MB'ı ölçüm için belleğe önceden okunan test kareleridir. Kareler hariç tutulduğunda tepe değer yaklaşık 250,7 MB'tır.

**Önceki ölçümlerle karşılaştırma (aynı koşullar değil):**
- Arzu V4 raporunda hava 640 FP32 modeli için PC CPU'sunda 49,11 ms ölçülmüştür. Runtime'da yalnızca model çalıştırma (infer) P50 değeri 61,58 ms'dir.
- Gemstone kartında, Esra'nın ölçümüyle V3 kara modeli 230,04 ms ve hava 640 modeli 834,60 ms sürmüştür. Bu değerler farklı donanım ve thread ayarında alınmıştır; runtime sayılarıyla doğrudan karşılaştırılamaz.
- Runtime Gemstone'da çalıştırılmadı.

## 4. Otomatik testler
`python -m pytest -q tests`: **31/31 geçti** (temiz klasörde, yalnızca `requirements.txt` ile kurulan yeni ortamda). Kapsanan durumlar:
- **Eksik sensör:** Kara ve hava için RGB, termal ve derinlik ayrı ayrı eksik bırakıldı.
- **Geçersiz derinlik:** Tamamen NaN, 0, negatif ve Inf değerler; ayrıca kısmen geçersiz derinlik. Adayların silinmediği doğrulandı.
- **Eşleşmeyen adaylar:** Yalnız termal ve yalnız RGB adaylar. Ayrıca bir RGB kutusunun iki termal adayı doğrulayamadığı test edildi.
- **Zaman damgası uyumsuzluğu:** Termal, derinlik ve RGB için ayrı ayrı; eksik stamp durumu da dahil.
- **Girdi hataları:** Yanlış dtype, şekil ve birim (Kelvin, mm); geçersiz kaynak veya stamp; model hash uyuşmazlığı; JSON'da NaN yasağı. Elips çekirdeğinin cv2 ile eşdeğerliği de test edildi.

## 5. Çalıştırılamayanlar ve sınırlar
- **Hava canlı replay:** Mevcut 5 karelik hava replay'i çalıştırılamadı. `AERIAL_CANDIDATES_V1.json` ve `frame_*.npz` kayıtları bu bilgisayarda ve GitHub deposunda yok. Bu nedenle "3 birebir eşleşme ve 1 yalnız-RGB aday" sonucu runtime ile doğrulanmadı.
- **Gemstone:** Kartta ölçüm ve fiziksel sensör testi yapılmadı.
- **Termal etiket yanlılığı:** Simülasyon etiketleri termal banttan türetilir, bu da termal füzyon lehine yanlılık oluşturabilir. Gerçek dünya doğruluğu gösterilmedi.
- **Kayıt doğrulaması:** Aynı boyut ve zaman damgası geometrik kayıt kanıtı değildir; `registration_validated` = false.
- **Kara için yalnız termal aday yok:** Kara tarafında RGB yoksa aday üretilmez. Mevcut kara hattında yalnız-termal aday üreticisi bulunmuyor.
