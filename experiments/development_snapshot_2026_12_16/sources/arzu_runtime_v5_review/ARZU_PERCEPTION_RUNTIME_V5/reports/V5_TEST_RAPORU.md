# V5 algılama: test raporu

- Tüm sonuçlar simülasyon ve PC (i7-12700H, WSL2) ölçümüdür; Gemstone ölçümü değildir.
- Gerçek konum (Gazebo) yalnızca değerlendirmede kullanıldı.
- Eşikler fiziksel ve sensör ön bilgisinden seçildi. Sonuç görüldükten sonra değiştirilen her ayar raporda ayrıca belirtildi (§1, §4, §5); deneme sonuçları `reports/trial_*` altında.

## 0. Test kümeleri
| Küme | İçerik | Durum |
|---|---|---|
| **S71 (yeni sahne)** | Sahra'nın V71 ortak dünyası (`rescue_thermal_world_optimized_v1.sdf`). 3 sıcak nesne kaydı: kazazedeli, kazazedesiz, düşük ışık. 8 insan sıcaklığında nesne, yan yana çift (1,2 m), örtülü kazazede, dünyadaki `victim_01`. Ayrıca 2 yaklaşma kaydı (P: `victim_03`'e baş tarafından; Q: oturan ve yandan yatan) ve episode_069 tekrarı (E). | V5 için yeni kaydedildi |
| W1, W2 sıcak nesne | 6 kayıt: kazazedeli, kazazedesiz, düşük ışık | V4 kayıtları |
| D2 (Sevde `dunya2_v5`) | 3 kayıt | V4 kayıtları |
| V3 dünyaları | 12 kayıt: 2 dünya × 3 başlangıç × kazazedeli/kazazedesiz | V3 kayıtları |
| Yaklaşma | W1, W2, D2 P rotaları (18 duruş) + S71 P ve Q (9 duruş) | |
| İHA | `dataset_hava_v4` test bölümü, 133 kare (12'si kazazedesiz). Sevde dünyası normal ve karanlık, ayrıca eğitimde kullanılmamış `dunyaD_sahra_esra_B2`. | |

- V4 sonuçları aynı kayıtlarla V4 kodundan alındı. S71 için V4 kodu yeni kayıtlarda ayrıca çalıştırıldı (`V4_BASELINE_*`).
- Karşılaştırma dosyası: `reports/V5_VS_V4_SIM.json`.
- Map konumu ölçümleri SLAM benzeri TF ile yapıldı (§3).

## 1. Sıcak nesne yanlış pozitifleri
**V5 kuralı:**
- Hedef en az 3 kez tam görünür (kenarda ve örtülü değil) olduysa ve hiçbir gözlemde sıcak bölgenin metrik boyutu 1,0 m'ye ulaşmadıysa `TOO_SMALL_FOR_HUMAN` sayılır ve doğrulanmaz.
- Hiç tam görünmeyen hedefin boyutu bilinmez; kural doğrulamayı engellemez.
- Kuralın ilk hali en az bir tam görünümde boyut şartı arıyordu. D2'de örtülü gerçek kazazedelerin hiçbiri doğrulanmadı (0/8), bu yüzden kural bu biçime getirildi. 1,0 m eşiği değiştirilmedi.

**Doğrulanmış yanlış pozitif hedefler (V4 → V5)**

| Kaynak | W1 + W2 (6) | D2 (3) | **S71 yeni sahne (3)** |
|---|---|---|---|
| Köpek | 5 → **0** | 3 → 3 | 3 → **0** |
| Sıcak su kabı | 6 → 3 | 0 → 0 | 0 → 0 |
| Radyatör | 0 → 0 | 2 → **0** | 0 → 0 |
| Manken (308 K, insan boyu) | 3 → 3 | 2 → 2 | 1 → 1 |
| **Toplam doğrulanmış YP** | **14 → 6** | **7 → 5** | **4 → 1** |
| Toplam YP hedef (doğrulanmamış dahil) | 46 → 40 | 26 → 23 | 29 → 26 |

**Gerçek kazazedeler**

| Küme | Kaçırılan (YN) | Doğrulanan kazazede |
|---|---|---|
| W1 + W2 | 2 → 2 (`W1H_pair_a`) | 12/12 → 11/12 (bir kayıtta `W2H_pair_a`) |
| D2 | 0 → 0 | 8/8 → 8/8 |
| V3 dünyaları | 0 → 0 | 11/12 → 10/12 |
| S71 | 2 → 2 (`S71H_pair_b`) | 6/8 → 6/8 (örtülü `S71H_occ` ikisinde de doğrulanmıyor) |

V3 dünyalarında `W1A_v1` ve `W2A_far` artık doğrulanmıyor; `W1B_far` artık doğrulanıyor.

**Kalan sorunlar:**
- **Manken:** İnsan boyunda ve sıcaklığında; RGB, termal ve boyutla ayrılamıyor. Bu simülasyonda ayırt edici bir işaret yok.
- **D2 köpeği:** Çoğunlukla kenarda veya örtülü göründüğü için boyutu ölçülemiyor; kural devreye girmiyor.
- **Su kabı (W1/W2, 3 hedef):** 3 tam görünüme ulaşmadan doğrulanıyor.

Tanı dosyası `reports/V5_SIZE_DIAG.json`. Tam görünümdeki en büyük boyutlar:
- köpek 0,88 m, radyatör 0,90 m, su kabı 0,34 m;
- manken 1,20 m, W1 kazazedesi 1,79 m.

## 2. episode_069 görüntü kenarı tespiti
Kayıt: Sahra `SAHRA_VLA_EXPERT_DATASET_V8_11`, `episode_reports/episode_069`. Sevde WSL'de kaydedildi; dünya `rescue_disaster_30x30_v4` run_09.

**Logdan görülen:**
- Robot yerinde dönüyordu: yaw 0'dan −85°'ye.
- t = 11,9 s ve 12,0 s'de YOLO (conf 0,50 / 0,59) sol kenarda kutu verdi: x 6,6–34,9, y 119–125.
- Kutu 4–6 px yüksekliğinde, derinliği 9,6–9,8 m.
- Termal yüzey adayı 5,1 s'den beri görülüyordu (x 222–239) ve dönüşle sola kaydı.
- Derinlik kalitesi yetersizdi; map konumu yoktu. Görev `CANDIDATE_DURING_MOTION` ile durdu.
- V4'ün 2 px'lik kenar payı bu kutuyu kenar olarak işaretlemiyordu.

**Simülasyonda yeniden oynatma** (`S71_E_victims`, `reports/V5_EPISODE069_S71.json`):
- Ham kareler veri setinde yok. Bu yüzden aynı hareket Sahra'nın V71 dünyasında tekrarlandı: robot doğma noktasında (−12,77, −1,19), dünya yaw'ı 90°, yerinde 85° dönüş, 10 Hz kayıt.

| | episode_069 | S71 tekrarı |
|---|---|---|
| Başlangıç termal şeridi | x 222–239, y 120–124 | x 222–238, y 120–123 |
| Dönüşte | Sola kayıyor | Sola kayıyor |
| YOLO kutusu (sol kenar) | x 6,6–34,9, y 119–125, conf 0,50 / 0,59 | x 12,9–33,6, y 119–125, conf 0,58 |
| Derinlik | 9,6–9,8 m | Kameraya 12,0 m (derinlik ≈ 9,8 m) |

- **Kutunun dünyadaki yeri:** (−8,54, 10,34). Bu, dünyadaki **`victim_03` kazazedesinin** merkezine (−8,57, 10,68) 0,35 m uzaklıkta. Gerçek görünürlük denetimi de `victim_03`'ü 12,2 m'de, uzak ve kısmen örtülü olarak 44 karede görünür buldu.
- **Sonuç:** Bu dünyada kenardaki kutu yanlış pozitif değil. 12 m'de baş tarafından görülen, bu yüzden 3–6 px yüksekliğinde kalan gerçek bir kazazede; dönüş sırasında görüntüden çıkıyor.
- **Asıl sorun:** Tek bir uzak, kenarda ve ince görünümle görev durduruldu; konum kalitesi de yetersizdi.
- **Uyarı:** Sevde'nin dünyası `sahra_vla_batch ... run_09` varyantı; kazazedelerin aynı yerde olduğu kesin değil. Şerit, kutu ve derinliğin bu kadar örtüşmesi aynı kazazedeye işaret ediyor.

**V4 ve V5 tekrarda:**
- İkisi de bu kazazedeyi tek hedef (T0001) olarak takip ediyor: önce yalnız termal, sonra RGB + termal.
- İkisi de **doğrulanmış yapmıyor**. Görüntüden çıkınca `LOST_TEMPORARY` oluyor, ID korunuyor.
- Konum odom ve map'te belirsizliğiyle veriliyor.

**V5 değişikliği:**
- `edge_guard_px` = 16 px (görüntü genişliğinin %5'i). Kenarda **ilk kez** görülen gözlem yeni hedef açmıyor (`edge_truncated_no_new_target`); var olan hedef kenarda da güncelleniyor.
- Testler: `test_episode_069_edge_strip_creates_no_target_v5` (sentetik, aynı geometri) ve V4 karşılaştırması.

## 3. Map koordinatı, kalibrasyon durumu, belirsizlik
### Kara
- `TrackedGroundRuntime.add_transform(stamp, "map", "rescue_ugv/odom", xyz, quat)`: map → odom (SLAM) TF'i sensör zaman damgasında enterpole edilir (aralık en çok 1 s, uç dışında en çok 0,5 s).
- `position_map_m` alanı dolu. Kovaryans: odom kovaryansı + TF konum σ 0,05 m + TF yaw σ 1°.
- Hedef başına `calibration` bloğu:
  - kamera iç ve dış parametreleri,
  - odom ve map TF'inin sensör zamanındaki sorgu sonucu,
  - `map_available`,
  - `registration_validated=false`.
- Kamera parametreleri Esra'nın repodaki `fusion_v3_dev/LIVE_TF_PREFLIGHT.json` ölçümüyle aynı: fx = fy = 190,68, cx = 159,5, cy = 119,5; map ← optik çevirme 0,36 / 0 / 0,12 m.
- **Ölçüm yöntemi (SLAM benzeri TF, `RESCUE_MAP_TF=slam_sim`):** map → odom düzeltmesi saniyede bir gerçek pozdan hesaplanıyor, 0,05 m ve 1° gürültüyle; slam_toolbox gibi her karede son düzeltme yayınlanıyor. **Gerçek SLAM değildir**; zaman eşlemeli TF yolunu ve kayma düzeltmesini ölçer.

| Kayıtlar | Map yatay hata medyanı | p90 | Hatanın bildirilen %95 yarıçapında kalma oranı |
|---|---|---|---|
| V3 dünyaları (6 kazazedeli kayıt) | 0,32–0,50 m | 0,51–0,88 m | %100 |
| W1 H | 0,35 m | 1,07 m | %94–95 |
| W2 H | 0,54–0,56 m | 5,1–5,2 m | %58–60 |
| D2 H | 0,60–0,65 m | 7,2 m | %61–63 |
| S71 H (yeni) | 0,63 m | 8,7 m | %66 |
| Karşılaştırma: sabit TF, SLAM düzeltmesi yok (W2 H / D2 H) | 1,18 / 1,19 m | 5,3 / 7,4 m | %26 / %57 |

- SLAM düzeltmesi medyan hatayı yaklaşık yarıya indiriyor.
- Uzun rotalardaki p90 kuyruğu odometriden gelmiyor. Kaynağı, yakın çift ve örtülü kazazedede yanlış kazazedeyle eşleşen hedef gözlemleri; bu hata belirsizlik yarıçapına girmiyor.

### İHA
- `aerial_cascade.AerialLocalizer` konumu şu girdilerden hesaplar:
  - termal maske merkezi,
  - medyan derinlik; derinlik yoksa zemin düzlemi,
  - kamera iç parametreleri,
  - sensör zamanındaki map → `aerial_recon/sensor_link/aerial_rgb_optical` TF'i (enterpolasyonlu).
- Çerçeve adı ve statik TF değeri (0,0,30; q = 0,7071, −0,7071, 0, 0) Esra'nın `fusion_v3_dev/AERIAL_PREFLIGHT_V2.json` ölçümüyle aynı.
- Kovaryans bileşenleri: piksel, derinlik, TF konum ve tutum (1°), gövde merkezi modeli (0,45 m).

| İHA test seti (190 doğru aday) | Değer |
|---|---|
| Gerçek gövde merkezine yatay hata | medyan 0,23 m, p90 0,58 m, en çok 1,90 m |
| Bildirilen %95 yarıçapı (medyan) | 1,79 m |
| Hatanın %95 yarıçapı içinde kalma oranı | %98,9 |

Belirsizlik temkinli (geniş): 30 m irtifada 1°'lik tutum σ'sı ağırlıkta. Gerçek İHA tutum kovaryansı ile güncellenmeli.

## 4. Birbirine yakın kazazedeler
- **Termal bölgeye göre ayırma:** Tek bir RGB kutusunun içinde birden fazla termal bölge varsa ve 3B merkezleri 0,8 m'den uzaksa her bölge ayrı RGB + termal gözlem olur. Merkezleri 0,8 m içindeki bölgeler aynı kazazede sayılır.
- **Belirsiz eşleştirme:** İki hedefin arasına düşen birleşik gözlem hiçbir hedefi güncellemez (`ambiguous_between_close_targets`).

| ID değişimi (kazazede başına kare kare) | V4 | V5 |
|---|---|---|
| W2 yakın çift `pair_a` (normal / düşük ışık) | 26 / 10 | **2 / 6** |
| W2 örtülü kazazede | 12 / 9 | 8 / 7 |
| W1 + W2 toplam | 68 | **37** |
| D2 toplam | 34 | 30 |
| S71 toplam (yeni) | 18 | 20 |
| V3 dünyaları toplam | 0 | 2 (`W1C_v1`) |

**Tek termal bölge içinde 3B ayırma denemesi** (uç uca veya üst üste görünen çift için): kodda var, ama **varsayılanda kapalı** (`split_3d_enabled=false`). Denemeler:

| 3B ayırma ayarı | W1 `pair_a` | W1+W2 ID değişimi | W1+W2 doğrulanmış YP |
|---|---|---|---|
| 0,15 m ızgara | bulundu | 148 | 13 |
| 0,3 m ızgara | bulundu | 79 | 12 |
| 0,3 m + parça ≥ 0,5 m | kaçırıldı | 80 | 10 |
| **Kapalı (varsayılan)** | kaçırıldı | **37** | **6** |

- 3B ayırma çifti ayırabiliyor ama tek nesneleri parçalıyor; ID değişimi ve yanlış pozitif artıyor. Ayrıntı: `reports/trial_*`.
- Ayrıca W1/W2 kazazedeli ve kazazedesiz kayıtlarda ayırma tamamen kapalıyken ID değişimi 24, yalnızca termal bölge ayırmayla 18 (`trial_ablation_*`).
- **Kalan:** W1 `pair_a` (yan yana paralel, robot kendi eksenine bakarken üst üste görünüyor) ve S71 `pair_b` ayrı hedef olmuyor.

## 5. 1,8–2 m yaklaşma: sapma ve belirsizlik kalibrasyonu
**Kalibrasyon:** W1_P, W2_P ve D2_P duruşları (18).
- Sapma: **+0,180 m** (merkez mesafesi fazla tahmin ediliyor); medyandan çıkarılıyor.
- σ_a = 0,112 m.
- V4'teki 0,25 m'lik merkez modeli tabanı yerine bu değer kullanılıyor.
- Ayrıntı `reports/V5_APPROACH_CALIBRATION.json`. İlk V5 kalibrasyonu yalnızca 6 duruşla yapılmıştı (0,196 / 0,088).

**Yeni sahnede doğrulama (S71, 9 duruş, kalibrasyonda kullanılmadı):**
- **Oturan ve yandan yaklaşılan kazazedede iyi çalışıyor.** Düzeltme sonrası hata −0,16 ile +0,09 m arasında.
- **Baş tarafından (boylamasına) yaklaşmada merkez kısa tahmin ediliyor:** düzeltmeden önce 0,29–0,53 m, sonra 0,47–0,71 m. Görünen yüzey gövdenin yakın ucu; merkez yaklaşık 0,9 m daha uzakta.
- Kalibre σ bu durumu kapsamadı (0/3).
- Bu yüzden S71 sonucu görüldükten sonra bir **görünmeyen gövde uzunluğu terimi** eklendi:
  - σ_view = max(0, L − görünen boyut medyanı) / (2√3),
  - L = 1,8 m (`human_geom.json` yatan gövde boyu 1,79 m).

| Ölçüm | V4 | V5 |
|---|---|---|
| W1/W2/D2, 18 duruş: mutlak hata | medyan 0,20 m, en çok 0,31 m | medyan 0,081 m, en çok 0,23 m (kalibrasyon kümesi) |
| S71, 9 duruş: mutlak hata | medyan 0,232 m, en çok 0,48 m | medyan 0,126 m, en çok 0,71 m (boylamasına yaklaşma) |
| Toplam 27 duruş: mutlak hata | — | medyan 0,086 m, en çok 0,71 m |
| "Medyan bantta" iddiası (18 / 9 / 27 duruş) | DP 0, YP 4 / DP 0, YP 3 | **27 duruşta DP 7, YP 0**, YN 2, DN 18 |
| %95 aralığın gerçeği kapsaması (27 duruş) | — | **26 / 27** |
| ARRIVAL_VERIFIED | hiç | hiç |
| Hareket sırasında varış iddiası | 0 | 0 |

- σ_view terimi S71 sonucuna bakılarak eklendi; bu yüzden 26/27 kapsamanın S71 kısmı bağımsız doğrulama sayılmaz.
- Boylamasına yaklaşmada aralık doğru ama geniş (≈ ±0,65 m); bu durumda bant iddiası çıkmıyor.
- **ARRIVAL_VERIFIED hâlâ oluşmuyor.** Simülasyonda dururken kareler bit bit aynı geliyor; V3'ün tekrar kare kuralı 12 karelik pencereyi doldurmuyor. Bu kural Esra'nın V5 maddelerinde yok, değiştirilmedi.

## 6. İHA: 320 hızlı tarama + 640 ikinci doğrulama
`aerial_cascade.py`, `aerial_cascade_config.json`. İki model aynı ağırlıkları kullanıyor; eşikler `config.json` hava ayarlarıyla aynı.

**Akış:**
1. 320 model her karede çalışır.
2. 640 modeli yalnızca 320 taramasında insan bandında ve derinlik denetimini geçen bir termal aday varsa çalışır (`supported_thermal`).
3. Adaylar `VERIFIED_640`, `WEAKENED_640`, `REJECTED_640`, `NEW_FROM_640` veya `SCAN_320_ONLY` olarak etiketlenir.

| İHA test seti (133 kare) | Duyarlılık | Kesinlik | YP (12 boş karede) | Ortalama süre (PC) |
|---|---|---|---|---|
| Yalnız 640 | 0,871 | 0,967 | 0 | 80 ms |
| Yalnız 320 | 0,715 | 0,982 | 0 | 40 ms |
| **320 tarama + 640 doğrulama** | **0,871** | **0,967** | 0 | 113 ms (kazazedeli karede) |

- 640'ın çalıştığı kare oranı: kazazedeli karelerde %90, **boş karelerde %0**. Boş karede yalnızca 320 çalışıyor.
- Süreler PC'de ve paralel yük altında ölçüldü; yalnızca göreli karşılaştırma içindir.
- Dünyaya göre yalnız 320 → kademe duyarlılığı:
  - `dunyaD`: 0,53 → 0,80,
  - Sevde dünyası: 0,87 → 0,93,
  - karanlık: 0,875 → 0,9375.
- Diğer tetikleme kuralları `reports/V5_AERIAL_CASCADE.json` → `by_policy` içinde.

## 7. Birim testleri
- `test_perception.py`: **44 geçti, 2 atlandı.** Ortamlar: py3.12, ayrıca py3.10 + ORT 1.20.1 (numpy 1.26 ve 2.2).
- Atlananlar, V4'teki gibi ortam değişkeni ve `data/` isteyen V3 aynılık ve observer testleri.
- V5 testleri şunları kapsıyor:
  - episode_069 kenar şeridi,
  - sıcak nesne boyut kuralı ve örtülü hedef,
  - yakın çift ayırma, belirsiz eşleştirme ve 3B ayırma (açık ve kapalı),
  - zaman eşlemeli map TF'i,
  - yaklaşma kalibrasyonu,
  - İHA map izdüşümü.

## 8. Açık konular
- **Manken:** Bu simülasyonda RGB, termal ve boyutla ayırt edilemiyor.
- **Boyutu ölçülemeyen sıcak nesne:** Kenarda veya örtülü görünen nesne (D2 köpeği) doğrulanabiliyor.
- **Paralel yatan yakın çift:** Robot eksenine bakarken üst üste görünen çift (W1 `pair_a`, S71 `pair_b`) ayrılamıyor; 3B ayırma bu kayıtlarda zarar verdiği için kapalı.
- **ARRIVAL_VERIFIED:** Tekrar kare kuralı nedeniyle simülasyonda hiç oluşmuyor.
- **Kara map ölçümü:** SLAM benzeri TF ile yapıldı. Gerçek slam_toolbox TF'i ve kovaryansıyla ölçülmedi. Yanlış eşleşmeden gelen p90 kuyruğu belirsizliğe girmiyor.
- **episode_069:** Sevde'nin run_09 dünyasında kazazedenin aynı yerde olduğu kanıtlanmadı.
- **Gemstone:** V5 süreleri kartta ölçülmedi.
