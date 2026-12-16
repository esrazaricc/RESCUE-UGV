# RESCUE Perception V6.2

## V6.2 değişiklikleri (V6.1'e göre; Esra onayı 15.12.2026)
- **Duran robotta gözlem geçmişi bakış açılarını korur** (`victim_tracker._trim_hist`): geçmiş `lifecycle.max_history` (64) sınırını aşınca, önce aynı bakış noktasından (kamera konumu farkı ≤ `approach.stationary_max_translation_m` = 0,05 m) alınmış ardışık kayıtların eskisi düşürülür; böyle bir çift yoksa V6.1'deki gibi en eski kayıt düşer. Yeni kayıt RGB+termal desteği bakımından eskisinden zayıfsa eski kayıt silinmez.
- **Sebep:** V6.1'de gürültülü (benzersiz) duran karelerle 64 kayıtlık geçmiş dolunca yaklaşma sırasındaki farklı bakış açıları siliniyor, `viewpoint_change` false olup `MULTI_OBSERVATION_CONFIRMED` → `RGB_THERMAL` düşüyordu (Sahra live6/live7; VIEW03 deneyi).
- **Değişmeyenler:** doğrulama ve varış eşikleri, 60 s gözlem geçerliliği, TTL, donmuş sensör ve kimlik kontrolleri, belirsizlik, hareket güvenliği, YOLO eşiği 0,50, modeller, `schema_version`.
- **Sürüm:** `tracking.runtime_version = "ARZU_PERCEPTION_RUNTIME_V6.2"`, `config_version: "V6.2"`, `config_changes_v6_2`.
- **Testler:** 3 yeni V6.2 testi; `pytest test_perception.py` → 70 geçti, 2 atlandı.

# RESCUE Perception V6.1 (önceki sürüm)

## V6.1 değişiklikleri (V6'ya göre)
- **Tekrarlanan içerikte TTL** (Esra'nın V5.2 düzeltmesi, `victim_tracker._content_repeat`): aynı kare/içerik tekrar ederken iz ömrü uzamaz; TTL (`lifecycle.ttl_s` = 30 s) son ÖZGÜN gözlemden ölçülür. V6'da bu yolda TTL uygulanmıyordu, iz süresiz `LOST_TEMPORARY` kalıyordu.
- **Süresi dolmuş iz varış veremez:** `approach.criteria.track_not_expired`; `EXPIRED` izde `ARRIVAL_VERIFIED`/`IN_BAND_UNCERTAIN` düşürülür. Yalnız daha sıkı; eşik değişmedi.
- **Sürüm alanları:** çıktıda `tracking.runtime_version = "ARZU_PERCEPTION_RUNTIME_V6.1"`; `config.json` ve `tracking_config.json` içinde `config_version: "V6.1"` ve `config_changes_v6_1`.
- **Değişmeyenler:** varış bandı ve eşikleri, belirsizlik sınırı, hareket güvenliği (`motion_authorized` her zaman false), YOLO eşiği 0,50, ONNX modelleri, `schema_version`. Kalibrasyon (`reports/V61_CALIBRATION.json`) sonucunda model σ'sı ve yanlılık düzeltmesi değiştirilmedi.
- **Testler:** 7 yeni V6.1 testi; `pytest test_perception.py` → 67 geçti, 2 atlandı.
- V6/V6.1 karşılaştırması: `reports/V6_V61_KARSILASTIRMA.md`.

# RESCUE Perception V6: Kazazede takibi, varış doğrulaması, gerçek SLAM ve İHA kademesi

## V6 değişiklikleri (Esra'nın V6 isteği)
Ayrıntılı V5/V6 karşılaştırması: `reports/V6_TEST_RAPORU.md`. Çözülen ve devam eden sorunlar raporun sonunda.

**Çıktı sözleşmesi:**
- V5 alanları korundu, yalnızca alan eklendi; `schema_version` değişmedi.
- Hedefe eklenen alanlar:
  - `identity` (`status`, `possible_duplicate_of`, `merged_ids`, `co_observed_with`),
  - `report` (`reportable`, `report_key`, `aliases`, `class`),
  - `human_liveness`,
  - `size_check.status`,
  - `position_map_m.map_status` / `reliable` / `tf_age_s` / `validation`,
  - `approach.window.unique_content_observations` / `content_repeat_observations` / `frozen_sensor_frames`.
- İHA adayına eklenen alanlar: `cascade.active_verified`, `consumable`, `verification_age_s`, `trigger_reasons`.

**Yeni ve değişen yapılandırma** (`tracking_config.json`):
- yeni bölümler: `body_model`, `two_body_split`, `identity`, `human_body_consistency`,
- `approach.v6`, `approach.content_repeat_policy`,
- `map.max_tf_age_s`, `map.require_validation`.

**API:**
- `TrackedGroundRuntime.set_map_validation(True/False, neden)`: SLAM kaynağı doğrulanmadıkça map konumu `reliable` değil.
- `aerial_cascade.AerialCascadeV6`: doğrulama önbellekli İHA kademesi.

**Gerçek SLAM:**
- `config/rescue_slam_params.yaml` (ekip dosyası, SHA-256 `ae0e70b3…`).
- `sim_test/tools/slam_replay.py`: lidarlı kaydı `slam_toolbox`'a verir; map → odom ve `/pose` kayıtlarını saklar.

**Yeniden çalıştırma:**
```
bash sim_test/run_v6_evaluation.sh
```
Gereken: WSL Ubuntu 24.04 + ROS 2 Jazzy + `slam_toolbox` 2.8.5; V5 klasörü karşılaştırma için; İHA test kümesi `RESCUE_AERIAL_DATA` ile verilir.

**Kayıtlar:**
- Bağımsız test kayıtları `sim_test/raw/` altında; lidarlı olanlarda `slam_tf.jsonl`, `slam_pose.jsonl` ve `slam_info.json` var.
- Yeni kayıt: `python3 record.py --world S71 --start A|A2|B|C|O|F|H --variant victims|novictim [--lidar]` ve `python3 aerial_record.py`.

**Testler:** `python -m pytest -q test_perception.py` → 60 geçti, 2 atlandı.

**SHA-256:** `SHA256SUMS.txt`.

---

## V5 değişiklikleri (Esra'nın V5 isteği)
Ayrıntılı sonuçlar `reports/V5_TEST_RAPORU.md` içindedir. Çıktı sözleşmesi V4 ile uyumludur:
- V4 alanlarının hepsi korundu; yalnızca yeni alanlar eklendi.
- `schema_version` değişmedi.
- V4'te hep `null` olan `position_map_m` alanı V5'te dolduruluyor.

Testler yeni kaydedilen **S71 sahnesinde** (Sahra'nın V71 ortak dünyası; kazazedeli, kazazedesiz, düşük ışık, yaklaşma ve episode_069 tekrarı) ve önceki W1, W2, D2 ve V3 kayıtlarında yapıldı.

| # | İstek | V5'te yapılan | Ana sonuç (simülasyon; V4 → V5) |
|---|---|---|---|
| 1 | Sıcak nesne YP'leri | En az 3 tam görünümde hiç 1,0 m insan boyutuna ulaşmayan hedef doğrulanmaz (`size_check`). Hiç tam görünmeyen (örtülü) hedefte kural devreye girmez. | Doğrulanmış YP: W1 + W2 14 → 6, D2 7 → 5, S71 4 → 1. Köpek W1/W2'de ve S71'de 0'a, radyatör D2'de 0'a indi. Manken ayrılamıyor. |
| 2 | episode_069 kenar tespiti | Kenara 16 px'ten yakın ilk gözlem yeni hedef açmaz. Kayıt S71 dünyasında yeniden oynatıldı. | Tekrarda kenardaki kutu 12 m'deki gerçek kazazede (`victim_03`, 0,35 m hata) çıktı. V4 ve V5 bu hedefi takip ediyor ama doğrulanmış yapmıyor. |
| 3 | Map koordinatı | Kara: zaman damgalı map → odom TF (`add_transform`), `position_map_m` ve kovaryansı, hedef başına `calibration` bloğu. İHA: kamera iç parametreleri, derinlik ve zaman eşlemeli map → kamera TF'i; çerçeve adları Esra'nın TF ölçümleriyle aynı. | İHA hata medyanı 0,23 m, %95 kapsama %98,9. Kara (SLAM benzeri TF) medyan 0,32–0,65 m; SLAM düzeltmesi olmadan 1,18 m. |
| 4 | Yakın kazazedeler | Tek RGB kutusundaki ayrık termal bölgeler ayrı gözlem olur. Arada kalan birleşik gözlem hiçbir hedefi güncellemez. 3B ayırma kodda var ama zarar verdiği için kapalı. | ID değişimi: W1 + W2 68 → 37, D2 34 → 30, S71 18 → 20. Paralel yatan çiftin biri hâlâ ayrılamıyor. |
| 5 | Yaklaşma sapması ve belirsizlik | 18 duruşla kalibre sapma (+0,18 m) ve σ (0,112 m), ayrıca görünmeyen gövde uzunluğu terimi. | 27 duruşta mutlak hata medyanı 0,086 m. Bant iddiası DP 7, YP 0. %95 aralık 26/27 kapsıyor. ARRIVAL_VERIFIED hâlâ yok. |
| 6 | İHA 320 + 640 | `aerial_cascade.py`: 320 her karede çalışır; insan bandında termal aday varsa 640 doğrular. | 640 ile aynı duyarlılık (0,871) ve kesinlik (0,967). Boş karelerde 640 hiç çalışmıyor. |

Yeni ve değişen dosyalar:
- `aerial_cascade.py` ve `aerial_cascade_config.json`
- `models/hava_320.onnx` (640 modelinin aynı ağırlıklarla 320 giriş sürümü) ve `models/hava_yolo11n_640.onnx`
- `tracking_config.json` içinde yeni `v5` ve `map` bölümleri, `approach.calibration`
- Değerlendirme araçları `sim_test/tools/`:
  - `eval_aerial_v5.py`, `calib_approach_v5.py`, `compare_v4_v5.py`, `diag_size_v5.py`, `eval_episode069.py`
  - `evaluate.py`: map hatası; `RESCUE_MAP_TF=slam_sim|static_origin`
  - `scenarios.py`: S71 sahnesi (H, P, Q, E rotaları)
- `sim_test/worlds/S71_sahra_v71_derived*.sdf` (S71 dünyası ve düşük ışık sürümü)
- Testler: 44 geçti, 2 atlandı.

Kullanım:
```python
trt.add_transform(stamp_ns, "map", "rescue_ugv/odom", xyz, quat_xyzw)   # SLAM TF'i (V5)
from aerial_cascade import AerialCascade
cas = AerialCascade("aerial_cascade_config.json")
cas.add_transform(stamp_ns, "map", "aerial_recon/sensor_link/aerial_rgb_optical", xyz, quat_xyzw)
out = cas.step(stamp_ns, rgb=rgb640, thermal=th, depth=d, sensor_stamps_ns={...})
```
S71 kayıtları: `gz sim -s -r sim_test/worlds/S71_sahra_v71_derived.sdf`, ardından `python3 record.py --world S71 --start H|P|Q|E --variant victims|novictim`. Dünya, varlıklara (asset) yerel mutlak yolla bağlanıyor; başka makinede `worlds/WORLDS.json` içindeki yolların düzeltilmesi gerekir.

Aşağıdaki bölümler V4 README'sidir. Davranışlar V5'te de geçerlidir; V5 farkları yukarıdadır.

---

Kara robotu için RGB, termal ve derinlik verisiyle kazazede tespiti, kalıcı takip, konum, mesafe ve belirsizlik hesabı yapar.
- ONNX model (`models/v4_kara_320.onnx`) ve V2 runtime (`perception_runtime.py`, `config.json`) **değişmedi**.
- Takip davranışı V3 ile aynıdır: 12 simülasyon kaydında, 1932 karenin hepsinde V3 çıktısıyla aynı sonuç verdi.
- V3'e göre eklenenler:
  - robot merkezine (`rescue_ugv/chassis`) göre konum, kovaryans ve mesafe,
  - 1,8–2 m yaklaşma doğrulaması (`approach`),
  - insan boyutu geometri kuralı.
- Modül hareket komutu üretmez; `motion_authorized` her zaman `false` döner.

## Dosyalar
| Dosya | İçerik |
|---|---|
| `victim_tracker.py` | Kalıcı kazazede takibi. `TrackedGroundRuntime` (V3 ile aynı arayüz), Kalman takibi, Hungarian ilişkilendirme, ID yaşam döngüsü, JSON çıktısı. |
| `multimodal_verifier.py` | RGB-D ve termal doğrulama. Tek kare gözlem (RGB kutusu + termal bölge + derinlik), görünürlük ve örtülme, yanlış pozitif kuralı, çok gözlemli doğrulama kriterleri. |
| `victim_localizer.py` | Konum, mesafe ve belirsizlik. Odometri enterpolasyonu, kamera modeli, yüzey/merkez ölçümü, odom, kamera ve robot merkezi çerçeveleri. |
| `edge_inference.py` | Gemstone çıkarımı ve süre ölçümü (numpy + Pillow + onnxruntime). |
| `test_perception.py` | Algılama ve takip testleri; simülasyon kayıtları için sonuç raporu. |
| `README.md` | Bu dosya. |
| `target_tracker.py` | Uyumluluk modülü. V3 import adını (`from target_tracker import TrackedGroundRuntime`) V4 modüllerine yönlendirir. |

Değişmeden kopyalanan bağımlılıklar:
- `perception_runtime.py`, `config.json`, `npcompat.py`, `edge_pipeline.py`
- `tracking_config.json`: V3 alanları aynen korundu. Yeni alanlar `observation.max_human_extent_m`, `observation.max_human_top_height_m` ve `approach` bölümü.
- `models/`
- `requirements*.txt`

`data/sim_W1_B_victims/`: kartta süre ölçümü için bir simülasyon kaydı (168 kare; gerçek konum dosyası çıkarıldı).

## Model
| Alan | Değer |
|---|---|
| Dosya | `models/v4_kara_320.onnx` (Ultralytics YOLO11n, ultralytics 8.4.230, opset 12) |
| SHA-256 | `97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5` (`config.json` → `ground.model.sha256` ile aynı olmalı; runtime açılışta denetler) |
| Girdi | `images`, float32 [1, 3, 320, 320], RGB, 0–1 |
| Çıktı | `output0`, float32 [1, 5, 2100]: cx, cy, w, h (320 px girdi uzayı), sınıf skoru. Modelde NMS yok. |
| Sınıflar | {0: `person`} |
| Lisans | Model meta verisinde "AGPL-3.0 License" (Ultralytics). Repoya eklenmesi lisans kararına bağlı. |

**Ön işleme** (`edge_pipeline.pre`):
1. 320×240 RGB görüntü oran korunarak 320 px'e ölçeklenir (BILINEAR).
2. 320×320 tuvale ortalanır; dolgu rengi (114, 114, 114).
3. Değerler /255 ile 0–1 aralığına çekilir, CHW düzenine çevrilir.

**Son işleme** (`edge_pipeline.boxes`):
1. Skor ≥ `conf` olan ve w, h > 0 olan kutular alınır.
2. Kutular xyxy biçimine çevrilip dolgu ve ölçek geri alınarak görüntü sınırına kırpılır.
3. Sınıf bağımsız NMS uygulanır (IoU > `nms_iou` olan elenir), en çok 20 kutu kalır.
4. Eşikler `config.json` → `ground.rgb`: `conf` 0,5, `nms_iou` 0,3.

Termal ve derinlik birleştirme kuralları `config.json` → `ground.thermal`, `ground.depth` ve `ground.thermal_hypothesis` içindedir. İnsan bandı `thermal_hypothesis.warm_ck` 30000–31800 cK (300–318 K).

## Kurulum
- PC: `pip install -r requirements.txt`
- Gemstone (ARM64, Python 3.10, ORT 1.20.1): `requirements_gemstone.txt`. SciPy ve ROS gerekmez.

## Kullanım (Python)
```python
from victim_tracker import TrackedGroundRuntime
from perception_runtime import to_json
trt = TrackedGroundRuntime("tracking_config.json")
trt.add_odometry(stamp_ns, "rescue_ugv/odom", "rescue_ugv/chassis", (x, y, z), (qx, qy, qz, qw))
out = trt.step(stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
               sensor_stamps_ns={"rgb": t_rgb, "thermal": t_th, "depth": t_d})
print(to_json(out))
```
Girdiler:
- `rgb`: uint8 RGB, 240×320.
- `thermal`: uint16 centikelvin.
- `depth`: float32 metre.
- Eksik modalite `None` olarak verilir.

Poz, sensör zaman damgasında odometriden enterpolasyonla bulunur. Poz yoksa hedef güncellenmez; gözlemler `untracked_observations` içinde (`pose_unavailable`) kamera ve robot merkezi çerçevesinde verilir.

## ROS 2 entegrasyonu
- Modül ROS'tan bağımsızdır; ROS düğümü onu Python modülü olarak çağırır.
- Esra'nın `rescue_global_final/rescue_verify_observer.py` dosyası **değiştirilmeden** bu klasörle çalışır: `--runtime <bu klasör>`.
- Observer `from target_tracker import TrackedGroundRuntime` satırıyla import eder; bu adı `target_tracker.py` uyumluluk modülü karşılar.
- Bu durum `test_unmodified_observer_runs_with_this_module` testiyle denetlenir: observer sahte bir ROS katmanıyla çalıştırılır, 12 kare toplanır ve `GROUND_LIVE_COMPLETE` beklenir. Observer yolu `RESCUE_OBSERVER` ortam değişkeniyle verilir.

| Kaynak | Topic / TF | Çağrı |
|---|---|---|
| RGB | `/rescue_ugv/camera` (`rgb8`, 320×240) | `step(rgb=...)` |
| Termal | `/rescue_ugv/thermal` (`mono16`, cK) | `step(thermal=...)` |
| Derinlik | `/rescue_ugv/depth` (`32FC1`, m) | `step(depth=...)` |
| Poz | `/tf` içinde `rescue_ugv/odom → rescue_ugv/chassis` veya `/model/rescue_ugv/odometry` | `add_odometry(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)` |

- Üç görüntü aynı zaman damgasıyla eşleştirilir. Odometri, o zaman damgasının iki yanında örnek olacak kadar biriktikten sonra `step` çağrılır; bunun yolu `trt.tracker.poses.lookup(t)` sonucunun `exact` veya `interpolated` olmasıdır.
- `out` JSON'a çevrilerek yayınlanabilir veya dosyaya yazılabilir (`to_json(out)`).
- Kamera iç ve dış parametreleri `tracking_config.json` → `camera` bölümündedir (kalibre dünya ile aynı).

## Çıktı (V2 alanları aynen + takip)
- `targets[]`: hedef başına şu alanlar:
  - `target_id`: kalıcı ID.
  - `state`: `THERMAL_ONLY` / `RGB_THERMAL` / `MULTI_OBSERVATION_CONFIRMED` / `LOST_TEMPORARY` / `EXPIRED`.
  - `confidence_score`: kalibre olasılık değildir.
  - `sensors_used`, `rgb`, `thermal`, `image`, `visibility` (kenar/örtülme), `observations` (sayımlar, zaman aralığı, bakış açısı farkı, `reacquired_count`).
  - `verification`: kriterlerin tek tek sonucu.
  - `position.estimated_center` ve `position.measured_surface`: her biri `odom`, `camera` ve **`base`** (robot merkezi, `rescue_ugv/chassis`) bloğu içerir. Her blokta `xyz_m`, `covariance_m2`, `sigma_xyz_m`, `horizontal_95_radius_m`, `frame_id`, `stamp_ns` ve `sources` bulunur. `base` bloğunda ayrıca `robot_center_distance_m` ve `robot_center_horizontal_distance_m` vardır.
  - `distance`: mesafe alanları.
    - `robot_center_to_estimated_center_m` / `_horizontal_m` ve `robot_center_to_estimated_center_horizontal_sigma_m`.
    - `robot_center_to_measured_surface_m` / `_horizontal_m` (yüzey yalnızca o karede ölçüldüyse).
    - `robot_center_to_nearest_surface_horizontal_m` ve `_sigma_m`: ölçülen yüzeyin robot merkezine en yakın noktası (güvenlik).
    - `range_to_center_m` (kameradan).
  - `image.geometry`: ölçülen noktaların en büyük boyutu, yerden en üst yükseklik ve `plausible_for_human`.
  - `approach`: 1,8–2 m yaklaşma değerlendirmesi (aşağıda).
- `untracked_observations[]`: hedefe bağlanmayan gözlemler ve nedenleri:
  - `rgb_only_no_thermal_support`: termal desteği olmayan RGB kutusu, yanlış pozitif olarak hedef oluşturmaz.
  - `pose_unavailable`
  - `no_depth_no_matching_target`
  - `geometry_implausible_for_human`: ölçülen noktaların boyutu ya da yerden yüksekliği 2,2 m'yi aşıyor (`config.json` `depth.max_physical_size_m` ile aynı değer). Hedef oluşturmaz.
- `tracking`: poz durumu, çerçeve adları, `duplicate_frame`, sayaçlar, gecikme, `motion_authorized=false`.

**Kurallar**
- Aynı sensör karesi tekrar gelirse yeni gözlem sayılmaz.
- Birden fazla kazazede bire bir atamayla ayrı ID alır.
- Hedef görüntüden çıkınca silinmez (`LOST_TEMPORARY`); geri gelince aynı ID ile devam eder.
- 300–318 K bandının dışındaki sıcak nesneler gözlem üretmez.
- Tüm eşikler `tracking_config.json` içindedir; test verisine göre ayarlanmadı.

## 1,8–2 m yaklaşma doğrulaması (`approach`)
- **Birincil ölçüt:** `rescue_ugv/chassis` merkezinden kazazedenin tahmini merkezine yatay XY mesafesi.
- En yakın yüzey mesafesi ayrıca raporlanır (güvenlik).
- Kriterler son 12 işlenmiş karelik pencerede değerlendirilir (`tracking_config.json` → `approach`):
  - `distinct_stamps`: 12 farklı zaman damgalı kare.
  - `min_multimodal_observations`: RGB + termal + derinlik içeren en az 8 gözlem.
  - `same_id_kept`: hedef pencerenin tüm karelerinde var, kayıp değil ve son karede gözlenmiş.
  - `min_duration_s`: en az 2 s.
  - `robot_stationary`: penceredeki odometri pozlarında en çok 0,05 m yer değişimi ve 2° dönüş.
  - `median_distance_in_band`: medyan mesafe 1,8–2,0 m.
- **Belirsizlik:** `sigma_fused` (son gözlemin base kovaryansı) ile `sigma_spread` (penceredeki dağılım) birleştirilir. Güven aralığı medyan ± 1,96·σ_toplam olarak ayrıca raporlanır.
- **Durum değerleri:**
  - `ARRIVAL_VERIFIED`: tüm kriterler geçti ve aralık bantın içinde.
  - `IN_BAND_UNCERTAIN`: kriterler geçti ama aralık bantı aşıyor; kesin varış işaretlenmez.
  - `IN_BAND_CRITERIA_NOT_MET`: medyan bantta ama diğer kriterlerden biri geçmedi.
  - `NOT_IN_BAND_OR_INSUFFICIENT`
- `motion_authorized` her zaman `false`.
- Durağanlık eşikleri ve multimodal tanımı başlangıç değerleridir; ekiple doğrulanacak.

## Testler
```
python -m pytest -q test_perception.py
RESCUE_SIM_RAW=<perception_runtime_v3/sim_test/raw> RESCUE_V3_DIR=<perception_runtime_v3> python -m pytest -q test_perception.py
python test_perception.py --sim-raw <.../sim_test/raw> --v3-dir <perception_runtime_v3> --out reports/TEST_RESULTS_SIM.json
```

| Test | Sonuç |
|---|---|
| Sentetik testler + değiştirilmemiş observer uyumluluk testi | 31 geçti, 1 atlandı; atlanan V3 aynılık testi ortam değişkenleriyle çalıştırılınca geçiyor. |
| 12 simülasyon kaydında V3 ile aynılık (2 dünya × 3 başlangıç × kazazedeli/kazazedesiz) | 1932 / 1932 kare aynı. 3 karede yalnızca hedefe bağlanmayan gözlemin `reason` alanı `geometry_implausible_for_human` oldu. |
| Robot merkezine göre yatay konum hatası (gözlenen ve kazazedeyle eşleşen 622 hedef gözlemi) | medyan 0,23 m, p90 0,65 m, en çok 0,82 m |
| Robot merkezinden kazazede merkezine yatay mesafe hatası | medyan 0,14 m, p90 0,37 m, en çok 0,66 m |
| PC gecikmesi (i7-12700H, WSL2, 2 iş parçacığı; **Gemstone değil**) | model P50 / P95 11,16 / 12,25 ms, tam adım P50 / P95 13,63 / 15,49 ms |

- V3 kayıtlarında kazazede bazında sonuçlar V3 ile aynı (`reports/V4_SIM_V3_WORLDS.json`):
  - kaçırılan kazazede 0 / 12,
  - yanlış pozitif hedef 0,
  - ID değişimi 0,
  - yeniden girişte aynı ID 24 / 24.
- Gerçek konum (Gazebo) yalnızca değerlendirmede kullanıldı.

### V4 simülasyon testleri (özet; ayrıntı `reports/V4_TEST_RAPORU.md`)
**İnsan sıcaklığına yakın 8 nesne** (W1, W2, D2; her biri kazazedeli, kazazedesiz ve düşük ışık):
- Yanlış pozitif: 51 doğrulanmamış hedef, **21 doğrulanmış hedef**. Doğrulanmışların kaynakları köpek, sıcak su kabı, kukla ve radyatör. Boru, motor, beton ve taş hiç doğrulanmadı.
- Yanlış negatif: görünen 20 kazazededen 2'si kaçırıldı. İkisi de W1'de 1,2 m arayla yatan çiftin biri (normal ve düşük ışık kaydı).

**1,8–2 m yaklaşma** (18 duruş):

| | Değer |
|---|---|
| ARRIVAL_VERIFIED | TP 0, FP 0, FN 6, TN 12 |
| Hareket sırasında varış iddiası | 0 |
| Merkez mesafesi hatası | medyan 0,20 m (fazla tahmin yönünde) |

- Simülasyonda dururken kareler bit bit aynı geldiği için V3'ün tekrar kare kuralı pencereyi doldurmuyor ve "robot sabit" ölçütü hiç geçmiyor.
- Bunun yanında σ tabanı (0,25 m) nedeniyle güven aralığı 0,2 m'lik banda sığmıyor.

**Odometri sıçraması** (0,15 m/2°, 0,4 m/5°, 1 m/15°):
- Küçük ve orta sıçramada ID'ler çoğunlukla korunuyor.
- 1 m/15° sıçramada bazı kazazedeler yeni ID alıyor.
- SLAM'in `map → odom` düzeltmeleri takibe girmiyor.

**D2** (Sevde `dunya2_v5`, eşik ayarı yapılmadan bağımsız test): görünen 4/4 kazazede tespit edildi ve doğrulandı; doğrulanmış yanlış pozitif sayıları üç kayıtta 3 / 1 / 3.

### Simülasyon testlerini yeniden çalıştırma
`sim_test/` (V3 araçları + V4 senaryoları):
- Dünyalar: `worlds/*.sdf`, düşük ışık sürümleri `*_lowlight.sdf`.
- Senaryolar: `tools/scenarios.py`; V4'te H ve P rotaları ile D2 eklendi.
```
gz sim -s -r worlds/D2_sevde_dunya2_v5_derived.sdf          # ayrı terminal
cd sim_test/tools
python3 plan.py D2                                          # rota çarpışma denetimi
python3 record.py --world D2 --start H --variant victims    # düşük ışık: *_lowlight.sdf ile açıp --suffix lowlight
python3 record.py --world D2 --start P --variant victims --step 0.2
python evaluate.py --runs ../raw/D2_H_* --out ../../reports/V4_SIM_D2_INDEPENDENT.json
python eval_approach.py --runs ../raw/*_P_victims --out ../../reports/V4_APPROACH_SIM.json
python eval_odom_jump.py --runs ../raw/*_H_victims ../raw/W1_P_victims --out ../../reports/V4_ODOM_JUMP_SIM.json
```
- Dünya dosyaları varlıklara (asset) yerel mutlak yolla bağlanıyor; başka makinede `worlds/WORLDS.json` içindeki yolların düzeltilmesi gerekir.
- Ham kayıtlar (`sim_test/raw`) boyut nedeniyle pakete konmadı.

## Gemstone süre ölçümü (kartta çalıştırılacak)
```
python3 edge_inference.py --run data/sim_W1_B_victims --device-label gemstone --out reports/EDGE_LATENCY_gemstone.json
```
- Çıkarım tamamen kartın üstünde (ONNX Runtime CPU, 2 iş parçacığı) yapılır.
- Rapora yazılanlar:
  - çıkarım süresi: model aşamaları (pre / infer / nms / fusion / total), takip ve tam adım, her biri için P50 / P95,
  - FPS: tam adım, model ve yalnızca ONNX çıkarımı,
  - RAM: model yüklendikten sonra RSS ve tepe değer,
  - ilk çalıştırma: runtime ve model yükleme, ORT oturum yükleme, ısınma ve ilk kare süresi,
  - ortam bilgisi.
- PC ölçümü (Gemstone değil, `reports/EDGE_LATENCY_pc.json`): model P50 / P95 11,16 / 12,25 ms; tam adım P50 / P95 13,63 / 15,49 ms; 71,7 FPS; RSS tepe 258,7 MB.
- Model ve `data/` repoda yoksa (`.gitignore`) karta ayrıca kopyalanmalıdır.

## Açık konular (ekip kararı gerekiyor)
- **Tekrar kare kuralı ve yaklaşma penceresi:** Aynı ham içerikli kareler yeni kare sayılmıyor (V3 kuralı). Gürültüsüz simülasyonda robot dururken pencere dolmuyor. Kural değiştirilmedi.
- **Yaklaşma eşikleri:** σ tabanı 0,25 m, 0,2 m'lik bantta varış doğrulamasını imkânsız kılıyor; merkez mesafesinde yaklaşık +0,2 m sapma var. Eşikler ekiple doğrulanacak.
- **İnsan benzeri sıcak nesneler:** Köpek, kukla, sıcak su kabı ve radyatör doğrulanmış yanlış pozitif üretiyor.
- **Birbirine yakın kazazedeler (1,2 m):** Kutular birleşiyor, ID'ler karışıyor.
- **Gemstone ölçümü:** Kartta henüz çalıştırılmadı.
- **Model lisansı:** Model AGPL-3.0 (Ultralytics). Repoya eklenmesi karara bağlı.
