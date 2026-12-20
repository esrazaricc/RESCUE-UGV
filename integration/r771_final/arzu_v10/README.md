# RESCUE Perception V9 — Final demo: hava taraması → R18 görevi → varış doğrulaması → web paneli

V9, V8'in üstüne Esra'nın final demo isteğini (16.12.2026) ekler. ONNX modelleri (SHA256 V8 ile aynı), YOLO 0,50 eşiği, doğrulama ve güvenlik eşikleri **değişmedi**; yeni model eğitilmedi. `motion_authorized` her zaman `false`. GT yalnız `eval_e2e_v9.py` içinde okunur. Arayüz: **`V9_ENTEGRASYON_ARAYUZU.md`**. Sonuçlar: `reports/V9_YANIT_RAPORU.md`.

| Dosya | İş |
|---|---|
| `aerial_survey.py` (yeni) | tüm alan şerit taraması: rota önerisi, kapsama ızgarası, kazazede başına konum + belirsizlik (gözlem sayısıyla küçültülmez) |
| `map_frame.py` | `validate_registration` (VALIDATED / NOT_VALIDATED / INVALID), `WorldMapConsistency` (hava↔kara, GT'siz) |
| `r18_task.py` (yeni) | Sahra R18 görev JSON'u (Sahra'nın `validate_task` kopyası ile denetlenir) + görev üretilmeme gerekçeleri |
| `arrival_verifier.py` (yeni) | gözlem noktasında aynı kazazede doğrulaması: güncel kara doğrulaması, RGB+termal+derinlik, Mahalanobis kapı |
| `web_panel.py` (yeni) | `result.json` + kazazede başına termal/RGB/derinlik PNG + `index.html`; sıcaklık (°C) |
| `target_manager.py` | kara iz geçmişi / ikincil iz kaydı, hava geçmişi, panel kırpıntısı; V8 `merge_from` hatası ve hava derinlik anahtarı düzeltildi; süresi dolmuş kara kazazedesinin hava gözlemine aynı kapıda bağlanması |
| `live_perception.py`, `vla_interface.py`, `live_node.py` | V9 API'si, zarf alanları, ROS2 konuları |
| `sim_test/tools/live_runner_v9.py`, `sim_test/tools/route_v9.py`, `live_gz_v9.sh`, `run_all_v9.sh`, `eval_e2e_v9.py`, `node_smoke_v9.sh` | Gazebo uçtan uca deneyleri ve değerlendirme |
| `test_v9.py` | V9 birim testleri |

```bash
python3 -m pytest test_perception.py test_v8.py test_v9.py -q      # ROS ortamı açıksa: -p no:launch_testing -p no:launch_pytest
bash run_all_v9.sh all                                              # 5 Gazebo deneyi (her biri taze Gazebo)
python3 eval_e2e_v9.py reports/live_v9 -o reports/V9_E2E_EVAL.json
bash node_smoke_v9.sh                                               # ROS2 düğümü V9 konuları
```

---

# RESCUE Perception V8 — Live Perception & Target Manager

V8, V7 algılama çekirdeğinin (ONNX modelleri, eşikler, takipçi, hava kaskadı) **değişmeden** üstüne kurulan sürekli canlı katmandır. ONNX modelleri ve YOLO 0,50 eşiği değişmedi; yeni model eğitilmedi. Gemstone ARM64 uyumu korunur: yeni modüller yalnız Python standart kütüphanesi + NumPy kullanır (`live_node.py` ve `sim_test/` yalnız PC/ROS tarafıdır).

## Modüller (yeni)
| Dosya | İş |
|---|---|
| `live_stream.py` | `StreamGuard`: sensör zaman damgası, eski/tekrar/eşzamansız/donmuş sensör bayrakları (`OUT_OF_ORDER`, `DUPLICATE_STAMP`, `STALE`, `DESYNC`, `REPEATED_CONTENT`, `SENSOR_STALLED:*`, `MISSING:*`) |
| `map_frame.py` | `WorldMapTransform`: Esra'nın kayıt çıktısından (`world_from_map`) çalışma zamanında World→Map; dönüşüm yoksa harita konumu üretilmez |
| `target_manager.py` | `TargetManager` + `Victim` kayıt defteri: kalıcı kimlik, güncel/geçmiş doğrulama ayrımı, 7 durum, hava-kara ilişkilendirme, cannot-link |
| `observation_advisor.py` | Algısal öneri etiketleri (hız/hareket üretmez) |
| `vla_interface.py` | Makine okunur JSON zarfı (`motion_authorized` her zaman `false`) |
| `live_perception.py` | `LivePerception`: modeller bir kez yüklenir, `process_ground` / `process_aerial` / `tick` |
| `live_node.py` | ROS2 canlı düğüm (Gazebo/robot topic'leri → JSON topic'i) |
| `replay_v8.py`, `eval_live_v8.py`, `sim_test/tools/live_runner_v8.py`, `live_gz.sh`, `live_hepsi.sh` | yeniden oynatma, canlı Gazebo deneyleri, GT'li değerlendirme (GT yalnız burada) |
| `node_smoke.sh`, `node_smoke_aerial.sh` | ROS2 düğümü duman testleri (kara; hava+kara) |
| `V8_JSON_ARAYUZ.md` | JSON arayüz belgesi |

## Çalıştırma
```bash
# kütüphane (ROS gerekmez)
python3 -c "from live_perception import LivePerception; lp = LivePerception(); print(lp.perf())"
# ROS2 canlı düğüm (Gazebo çalışırken)
source /opt/ros/jazzy/setup.bash
python3 live_node.py --ros-args -p registration_json:=/yol/registration.json -p ground_rgb:=/v3_sensor_rig/rgb ...
# canlı deneyler (her biri taze Gazebo ile): bash live_hepsi.sh        (tek dünya/deney: bash live_gz.sh W1 E1_takip)
# testler
python3 -m pytest test_perception.py test_v8.py -q
```
Bağımlılıklar V7 ile aynıdır (`requirements.txt`, Gemstone için `requirements_gemstone.txt`); canlı düğüm ek olarak ROS2 Jazzy (`rclpy`, `nav_msgs`, `sensor_msgs`, `tf2_ros`) ister. venv ile ROS birlikte kullanılacaksa PyYAML yolu eklenmelidir (`live_gz.sh` içinde örneği var).

---

# RESCUE Perception V7 (önceki sürüm notları)

## V7 değişiklikleri (V6.3'e göre; Esra'nın 16.12.2026 isteği)
Mevcut eşikler, doğrulama ve varış ölçütleri, belirsizlik, hareket güvenliği (`motion_authorized` her zaman false), YOLO eşiği 0,50, ONNX modelleri ve `schema_version` **değişmedi**. Çıktıya yalnız alan eklendi. **Güncellenmiş ONNX modeli yok.** YOLO yeniden eğitilmedi.

- **Aktif gözlem penceresi** (`active_observation.py`, yeni; `tracking_config.json` → `active_observation`):
  - Robot hedef yönüne döndüğünde `trt.start_observation_window(stamp_ns, hint_xy_odom=None | hint_xy_map=None)` çağrılır.
  - Pencere 2 s sürer. Bu sürede `step()` çıktısına `active_observation` alanı eklenir; bitiş karesi de dahildir. Pencere açık değilken alan yoktur.
  - Durumlar: `NO_EVIDENCE`, `THERMAL_CANDIDATE`, `RGB_THERMAL_CANDIDATE`, `MULTI_OBSERVATION_CONFIRMED`, `REOBSERVATION_REQUIRED`.
  - Bağımsız gözlem, takipçinin yeni gözlem saydığı karedir. Şu kareler sayılmaz ve ayrıca raporlanır: aynı zaman damgası, aynı ham içerik (duran robotta tekrar), donmuş sensör.
  - `MULTI_OBSERVATION_CONFIRMED` için şunların hepsi gerekir:
    - hedefin doğrulama düzeyi mevcut çok gözlemli doğrulamayı geçiyor (eşikler aynı),
    - kimlik STABLE,
    - boyut insan için küçük değil,
    - pencerede en az bir bağımsız RGB+termal gözlem var.
  - `REOBSERVATION_REQUIRED`: kanıt var ama doğrulama yok ve eksik yeni bir bakışla giderilebilir. Örnekler: bakış açısı değişimi yok, bağımsız gözlem az, kimlik belirsiz, kısmi görünümde merkez belirsiz. Pencerede hiç bağımsız kare gelmemesi de bu durumu verir.
  - Pencere bitmeden verilen durum ön değerlendirmedir (`window_complete=false`).
  - İpucu (ör. hava adayının konumu) verilirse yalnız ipucu kapısındaki hedef değerlendirilir. Kapı: χ² %95 ve 1,0 m.
- **Kısmi örtülmede merkez raporu** (`victim_tracker._center_estimation`, `_visible_ratio`; `occlusion_report`):
  - `position.estimated_center.center_estimation` altına şu alanlar eklendi:
    - `visible_body_ratio` (ve hesap yöntemi),
    - `partial_view`,
    - `center_uncertainty`: model σ ve izin %95 yatay yarıçapı,
    - `alternative_view`: `required`, nedenler, bilinmeyen gövde ucu, önerilen bakış yönü (odom, yalnız bilgi).
  - Alternatif bakış gerekir: kısmi görünüm ve merkezin %95 yatay yarıçapı > 0,30 m (Sahra'nın 0,30 m kontrolü).
  - Merkez kestirimi V6.3 ile aynıdır (boş alan sınırı + çok bakış).
- **Hava-kara hedef eşleştirmesi** (`aerial_ground_matching.py`, yeni):
  - `AerialGroundMatcher.match(aerial_out["candidates"], ground_out["targets"], stamp_ns, T_map_odom=..., ground_view=...)`.
  - Her kontrol çıktıda ayrı yer alır:
    - konum belirsizliği: Mahalanobis, χ² %95,
    - mekânsal tutarlılık: ≤ 1,0 m ve aynı hava adayının önceki konumları,
    - hedef kimliği: STABLE, bire bir atama, önceki eşleşmeyle çelişme yok,
    - termal destek: hava + kara,
    - derinlik tutarlılığı: kara derinlik konumu + boyut, hava derinlik denetimi, yükseklik 3σ.
  - Durumlar: `REACQUIRED_CONFIRMED`, `REACQUIRED_UNCONFIRMED`, `AMBIGUOUS`, `IDENTITY_CONFLICT`, `NOT_REACQUIRED`, `NOT_IN_GROUND_VIEW`.
  - `VictimRegistry` aynı kişiye tek `victim_key` verir (hava `cache_id` + kara `report_key`/`aliases` + konum). `unique_victims` alanı bu sayıdır.
  - `ground_view_checker(trt, T_map_odom, stamp)`: hava adayının kara kamerasının görüş alanına girip girmediği. Bu sayede "görüş alanına girmedi" ile "girdi ama bulunamadı" ayrılır.
- **Sürüm:** `tracking.runtime_version = "ARZU_PERCEPTION_RUNTIME_V7"`, `config_version: "V7"`, `config_changes_v7`.
- **Testler:** 12 yeni V7 testi; `pytest test_perception.py` → 94 geçti, 2 atlandı.
- **Değerlendirme:** Yeni sahneler `reports/V7_RAPOR.md` içindedir (W1/W2/D2 dünyalarında yeni yerleşimler; S71 kalibrasyon dünyası kullanılmadı).
  - Kayıt: `sim_test/record_v7_all.sh` (`tools/scenarios_v7.py`, `layout_v7.py`, `record_v7.py`).
  - Değerlendirme: `tools/eval_range_v7.py` (mesafe/modalite), `tools/eval_track_v7.py` (pencere, merkez, hava-kara).

```python
trt.start_observation_window(stamp_ns)                 # robot hedefe döndü
out = trt.step(...)                                    # out["active_observation"]["status"]
from aerial_ground_matching import AerialGroundMatcher, ground_view_checker
agm = AerialGroundMatcher()
m = agm.match(aerial_out["candidates"], out["targets"], stamp_ns, T_map_odom=(x, y, yaw),
              ground_view=ground_view_checker(trt, (x, y, yaw), stamp_ns))
```

# RESCUE Perception V6.3 (önceki sürüm)

## V6.3 değişiklikleri (V6.2'ye göre; Esra'nın 15.12.2026 isteği)
Mevcut eşikler, belirsizlik sınırları, varış bandı, hareket güvenliği (`motion_authorized` her zaman false), YOLO eşiği 0,50, modeller ve `schema_version` **değişmedi**. Çıktıya yalnız alan eklendi.

- **Boş alan sınırlı gövde merkezi** (`victim_localizer.free_bound`, `axial_interval`; `tracking_config.json` → `body_model.free_space`):
  - Kısmen görünen, yatan kazazedede gövde ekseni boyunca görünen uçların ötesine derinlikle bakılır.
  - Örtücü varsa o taraf bilinmiyor sayılır. Boş zemin görünüyorsa gövde orada bitmiş olmalıdır. Görüntü kenarı ya da gövde boyu içinde boş alan yoksa o tarafta bilgi yoktur.
  - Merkez, 1,76 m'lik gövdenin görünen kısmı kapsayıp sınırları aşmadığı aralığın ortasına konur.
  - Belirsizlik = aralık genişliği / √12 + boy önbilgisi σ/2. Bilgi yoksa sonuç V6.2'deki `partial_side` kestirimiyle aynıdır.
- **Çok bakışlı birleşim** (`victim_tracker._multi_view`, `_mv_solve`; `body_model.multi_view`):
  - İzin güvenilir bakışlarının ekseni, görünen aralığı ve boş alan sınırları odom'da saklanır. Güvenilir bakış: görünen boy ≥ 0,5 m, mesafe ≤ 4 m, `end_on` değil.
  - Bakışlar en uzun görünen bakışın eksenine izdüşürülüp birleştirilir. Böylece yaklaşma sırasında uzaktan görülen bir uç, yakında örtülse de hatırlanır.
  - Aynı bakış noktasından gelen yeni kayıt öncekinin yerine geçer. Çelişen bakış eklenmez.
  - Yalnız merkezin eksen bileşeni ve eksen σ'sı değişir, o da yeni σ eskisinden küçükse.
  - **Uygulama koşulları:**
    - gözlem ize bağlandıktan sonra (ilişkilendirme ve yeni iz kararı V6.2 ile aynı),
    - gözlem görüntü kenarında kesik ya da birleşik değil,
    - duruş düz yatan (yan yatan/kıvrılmış ve oturan hariç).
- **Kovaryans tabanlı eşleştirme** (`target_matching.py`, yeni modül):
  - Görev noktası (örnek: supervisor'ın kazazede noktası) ile hedefler arasında Mahalanobis d², kapı χ²(2 sd) %95 = 5,991.
  - Kovaryans: hedef konumu + isteğe bağlı lokalizasyon (AMCL) kovaryansı + görev noktası σ'sı.
  - Durumlar: `MATCH`, `AMBIGUOUS` (birden fazla hedef kapıda), `NO_MATCH`, `NO_CANDIDATE`.
  - `request_reobservation` alanı şu durumlarda true olur: eşleşme yoksa, belirsizse, hedef doğrulanmamışsa ya da şu an görülmüyorsa, belirsizlik > 0,5 m ise.
  - `euclid_limit_m` verilirse (öneri: 0,30 m) kapıdaki tek aday bu sınırın dışındaysa sonuç `NO_MATCH` olur (`euclidean_limit_exceeded`). Hareket komutu üretmez.
  - Yanlış hedef testi (sim): Mahalanobis tek başına, kazazedenin hedefi yokken %14 başka hedefe MATCH verdi; 0,30 m ile birlikte %0. **Tek başına kullanılmamalı.**
- **Yeni çıktı alanı:** `position.estimated_center.center_estimation`. İçerik: duruş, kip, `axial_constraint` (`none` / `free_space_single_view` / `free_space_multi_view`), boş alan nedenleri, kullanılan/saklanan/reddedilen bakış sayısı, eksen σ'sı.
- **Sürüm:** `tracking.runtime_version = "ARZU_PERCEPTION_RUNTIME_V6.3"`, `config_version: "V6.3"`, `config_changes_v6_3`.
- **Testler:** 12 yeni V6.3 testi; `pytest test_perception.py` → 82 geçti, 2 atlandı.
- **Değerlendirme:** `reports/V63_RAPOR.md` (live5/6/7, Esra LOC03/VIEW03, S71/W1/W2/D2/V3 dünyaları, yanlış hedef testleri). Araçlar: `sim_test/tools/eval_matching_v63.py`, `diag_bounds_v63.py`, `compare_evals_v63.py`.

# RESCUE Perception V6.2 (önceki sürüm)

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
