# V9 Entegrasyon Arayüzü — Final Demo

V9, V8 algılama çekirdeğinin üstüne final demo akışını ekler. ONNX modelleri, YOLO 0,50 eşiği, doğrulama ve güvenlik eşikleri **değişmedi**; yeni model eğitilmedi. Tüm çıktılarda `motion_authorized` her zaman `false`. Gerçek kazazede konumu (GT) çalışma zamanı modüllerinin hiçbirinde girdi değildir; yalnız `eval_e2e_v9.py` içinde ölçüm için okunur (`test_v8.py` bunu kaynak taramasıyla denetler).

V8 JSON zarfının (`V8_JSON_ARAYUZ.md`) **bütün alanları aynen** durur. Şema adı `rescue_perception_v9` oldu, V9 yalnız alan ekler.

## 1. Demo akışı

```
Esra görev yöneticisi            Arzu algılama (V9)                          Sahra R18
---------------------            ------------------                          ---------
survey_cmd start  ─────────────► start_survey(alan, irtifa)
                                 └─ önerilen şerit rotası (IHA için)
IHA rotayı uçar  ── hava kareleri ► process_aerial  (kalıcı kimlik V001…)
survey_cmd finish ─────────────► finish_survey → aerial_survey raporu
                                 r18_tasks      → r18_candidates (görev + gerekçe)
görevi seçer ─────────────────────────────────────────────────────────────► /rescue/r18/task
                                                     ◄───────── /rescue/r18/status (OBSERVING / ARRIVED)
                                 verify_arrival(target_id) → arrival_verification
SAME_VICTIM_VERIFIED ise rapor ─► mark_reported(target_id)
panel  ◄──────────────────────── export_panel → result.json + PNG + index.html
```

## 2. Kütüphane (ROS gerekmez)

```python
from live_perception import LivePerception
lp = LivePerception()                                     # modeller bir kez yüklenir
lp.world_map.set_from_registration("registration.json")   # Esra'nın kaydı; doğrulama sonucu: lp.world_map.info()
lp.start_survey([x0, y0, x1, y1], altitude_m=15.0)       # dünya çerçevesi alan; lp.survey.plan_waypoints()
env = lp.process_aerial(stamp_ns, rgb, thermal, depth, sensor_stamps_ns)   # + lp.add_aerial_transform(...)
rep = lp.finish_survey(stamp_ns)                          # hava taraması raporu
tasks, candidates = lp.r18_tasks("oturum1", stamp_ns)     # Sahra R18 görevleri
env = lp.process_ground(stamp_ns, rgb, thermal, depth, sensor_stamps_ns)   # + add_odometry / add_transform
res = lp.verify_arrival("V001", stamp_ns)                 # gözlem noktasında aynı kazazede doğrulaması
lp.world_map_check()                                      # World->Map: kayıt durumu + çalışma zamanı tutarlılığı
lp.export_panel("panel/", env, tasks)                     # web paneli klasörü
```

## 3. ROS2 düğümü (`live_node.py`)

| Konu (std_msgs/String JSON) | Yön | İçerik |
|---|---|---|
| `output_topic` (`/rescue/perception_v9`) | çıktı | her çıkarımda V9 zarfı (V8 alanları + §6) |
| `/rescue/perception/survey_cmd` | girdi | `{"cmd":"start","area_world_xyxy":[x0,y0,x1,y1],"altitude_m":15}` · `{"cmd":"finish","session_id":"s1"}` |
| `/rescue/perception/aerial_survey` | çıktı | `start` sonrası önerilen rota; `finish` sonrası tarama raporu (§4) |
| `/rescue/perception/r18_candidates` | çıktı | `{"tasks":[…], "candidates":[…]}` (§5) |
| `/rescue/r18/status` | girdi | Sahra R18 durumu; `OBSERVING`, `ARRIVED`, `TARGET_CONFIRMED` için `target_id` doğrulanır |
| `/rescue/perception/verify_request` | girdi | `{"target_id":"V001"}` |
| `/rescue/perception/arrival_verification` | çıktı | doğrulama sonucu (§7) |

Parametreler: `registration_json`, `require_validated_world_map` (varsayılan `true`), `observation_range` (2,175), `panel_dir`, `panel_period_s` ve V8 sensör parametreleri.

Simülasyonda (Gazebo) düğüm `use_sim_time:=true` ile çalıştırılmalıdır. Aksi halde sensör damgaları bilgisayar saatine göre eski görünür, kareler `STALE` işaretlenir ve tarama boş kalır.

**Düğüm R18'e görev göndermez.** Görevler Sahra'nın `/rescue/r18/task` biçimindedir; hangisinin gönderileceğine görev yöneticisi karar verir.

## 4. Hava taraması raporu (`rescue_aerial_survey_v9`)

| Alan | Anlam |
|---|---|
| `coverage` | `covered_fraction`, `multi_view_fraction`, `uncovered_cells`, `frames`, `footprint_m`, `altitude_m`, `area_world_xyxy` |
| `victims[]` | kazazede başına kayıt (aşağıda) |
| `confirmed_victims` | `AERIAL_CONFIRMED` kimlikler |

Kazazede kaydı:
- `victim_id`: kalıcı kimlik (V001…). Kara robotu sonra aynı kişiyi görünce bu kimliğe bağlanır.
- `status`:
  - `AERIAL_CONFIRMED`: ≥ 2 bağımsız hava karesi ve ≥ 1 RGB+termal.
  - `AERIAL_SINGLE_OBSERVATION`: bu koşul sağlanmıyor; bu durumda görev üretilmez.
- `map_xy`, `world_xy`: konum.
- `covariance_m2`, `sigma_h_m`: belirsizlik. `sigma_components_m`, tek gözlemin ve yayılımın payını ayrı verir.
- `aerial_observations`, `aerial_rgb_thermal_observations`: gözlem sayıları.
- `detection_confidence_max` / `_median`, `first_seen_ns`, `last_seen_ns`, `world_map`.

Konum ve belirsizlik şöyle hesaplanır:
- **Konum:** hava gözlemlerinin medyanı.
- **Kovaryans:** medyan tek gözlem kovaryansı + gözlem yayılımı. Bu kovaryans World→Map belirsizliğini de içerir.
- **Belirsizlik gözlem sayısıyla küçültülmez.** Gövde merkezi ve dönüşüm hatası kareler arasında bağımsız değildir.
- Hava konumu bir **navigasyon hedefidir, doğrulama değildir.**

## 5. Sahra R18 görevi ve aday kaydı

Görev JSON'u yalnızca R18 alanlarını taşır. Biçim Sahra'nın `ARAYUZ_R18.md` belgesiyle birebir aynıdır ve Sahra'nın `validate_task` fonksiyonundan geçer (`test_v9.py`):

```json
{"task_id": "v9demo-V001-001", "target_id": "V001", "target_xy_map": [-1.23, 4.56],
 "target_uncertainty": 0.38, "observation_range": 2.175, "deadline": null, "map_stamp": null,
 "session_id": "v9demo"}
```

- `target_uncertainty`: yatay 1σ (kovaryansın en büyük özdeğeri), **yukarı** yuvarlanır (cm).
- `task_id`: benzersizdir ve `/` içermez.

Görev üretilmeyen durumlar (aday kaydında `sendable=false` ve `reasons`):

| Neden | Açıklama |
|---|---|
| `AERIAL_NOT_CONFIRMED` | hava kaydı `AERIAL_SINGLE_OBSERVATION` |
| `WORLD_MAP_TRANSFORM_UNAVAILABLE` | World→Map dönüşümü yok |
| `WORLD_MAP_NOT_VALIDATED` | kayıtta `registration_validated=false`. Görev yöneticisi `require_validated_world_map=false` ile bilerek kabul edebilir; o zaman `warnings` alanında kalır |
| `TARGET_UNCERTAINTY_ABOVE_R18_LIMIT` | σ > 1,0 m. Değer **kırpılmaz** |
| `ALREADY_REPORTED` | kazazede zaten raporlandı |

Aday kaydı: `victim_id`, `sendable`, `reasons`, `warnings`, `task`, `perception` (tarama durumu, σ bileşenleri, gözlem sayıları, güven), `world_map`, `motion_authorized=false`.

## 6. V9 zarfına eklenen hedef alanları

| Alan | Anlam |
|---|---|
| `identity.ground_track_ids` | bu kazazedeye bağlanmış kara izleri (T0001, T0002…; ilk görülme sırası) |
| `identity.secondary_tracks` | 1 m içinde ikinci iz olarak bağlananlar: `{iz: {n, max_dist_m}}` |
| `identity.aerial_keys` | hava önbellek anahtarları |
| `aerial_survey` | tarama kaydının özeti (§4) |
| `confidence_score` | V6 takipçi skoru (kalibre olasılık değil) |
| `temperature` | §8: `human_band_median_c`, `human_band_max_c`, `bbox_max_c`, `source`, `stamp_ns` |
| `observation_content_hashes[].sensors` | bu gözlemde kullanılan sensörler (`rgb`, `thermal`, `depth`) |
| `world_map.validation_status` | `VALIDATED`, `NOT_VALIDATED`, `INVALID`, `UNAVAILABLE`; `validation_reasons` |

**Kimlik kuralı (Supervisor / kanıt oluşturucu için öneri):** kanıt, tracker kimliğine (T000x) göre değil, `target_id` (V00x) kazazede kimliğine göre toplanmalı. Aynı kazazedenin 1 m içindeki ikinci izi (`identity.secondary_tracks`) "kimlik değişti" sayılmamalı. Ayrıntı: `reports/V9_YANIT_RAPORU.md`, madde 5.

## 7. Varış doğrulaması (`rescue_arrival_verification_v9`)

`verify_arrival(target_id, stamp_ns)` → `status`, `checks`, `reasons`, `same_victim` (`d2`, `dist_m`, `residual_xy_m`), `other_ground_victims`, `window` (`ground_independent_observations`, `ground_rgb_thermal_observations`, `sensors`), `target_xy_map`, `ground_xy_map`, `ground_track_ids`, `secondary_tracks`, `historical_confirmation_only`, `range_to_center_m`, `motion_authorized=false`.

Ölçütlerin hepsi gerekir. Yeni eşik eklenmedi; değerler V8 TargetManager ayarlarıdır.
1. `CURRENT_GROUND_CONFIRMATION`: tarihsel kara doğrulaması var. Ayrıca son 2 s'de ≥ 2 bağımsız **kara** gözlemi var ve bunlardan ≥ 1'i RGB+termal. Hava gözlemleri ve eski pencereler sayılmaz.
2. `RGB_THERMAL_DEPTH`: penceredeki kara gözlemlerinde üç sensör de var.
3. `FRESH_GROUND_POSITION`: kara konumu ≤ 2 s yaşında.
4. `SAME_VICTIM`: kara konumu ile görevdeki hava konumu arasında Mahalanobis d² ≤ 5,991 ve uzaklık ≤ 1,0 m.
5. `UNAMBIGUOUS`: aynı kapıda güncel olarak görülen başka bir kazazede yok.

Durumlar:
- `SAME_VICTIM_VERIFIED`
- `NOT_CURRENTLY_CONFIRMED`: geçmiş doğrulama tek başına yetmez.
- `MODALITY_MISSING`
- `POSITION_INCONSISTENT`
- `AMBIGUOUS`
- `NOT_OBSERVED_BY_GROUND`
- `UNKNOWN_TARGET`
- `NO_TARGET_POSITION`

**Gözlem önerisi (Supervisor):**
- Durağan robotun kareleri bağımsız gözlem sayılmaz (0,05 m / 2° eşiği).
- Bu yüzden gözlem noktasında küçük bir bakış değişikliği gerekir: ±6° dönüş, her bakışta yaklaşık 1 s, toplam yaklaşık 6 s (`SMALL_VIEW_CHANGE`).
- Sonuç `NOT_CURRENTLY_CONFIRMED` ya da `NOT_OBSERVED_BY_GROUND` ise ikinci bir bakış turu istenmesi önerilir. D2 simülasyonunda ikinci turla 2/3 → 3/3 oldu.

Bu sonuç Supervisor'ın kendi varış ve mesafe denetimlerinin **yerine geçmez**.

## 8. Web paneli klasörü (`rescue_panel_v9`)

`export_panel(dir)` şu dosyaları yazar:
- `result.json`,
- her kazazede için bir klasör: `<V00x>/{ground,aerial}_{thermal,rgb,depth}.png`,
- `index.html` (çevrimdışı açılır).

Klasör düzeni Esra'nın `rescue_adaptive` paneliyle aynıdır: `result.json` + kazazede klasörü + rgb/thermal/depth PNG. Termal renk eşlemesi de aynıdır: `(c, c², 1−c)`.

`result.json` → `victims[]` alanları:
- konum: `victim_id`, `map_xy`, `world_xy`, `position_source` (`current` | `aerial_survey`), `sigma_h_m`
- durum: `tracking_status`
- `temperature`
- güven: `detection_confidence`, `confidence_score`, `association_confidence`
- doğrulama: `aerial_survey`, `current_confirmation`, `historical_confirmation`, `arrival_verification`
- görev ve kimlik: `r18_task_id`, `reported`, `ground_track_ids`
- `images`

**Kazazede listesi:**
- `victims` yalnız hava taramasında `AERIAL_CONFIRMED` olan ya da karada doğrulanmış kayıtları içerir.
- Diğer kayıtlar (ör. sıcak radyatörün doğrulanmamış kara adayları) `unconfirmed_candidates` altında durur: `victim_id`, `tracking_status`, `map_xy`, `temperature`, `detection_confidence`, `ground_track_ids`, `reason`. Bu kayıtlar için görüntü listelenmez.
- `python3 web_panel.py <panel_klasoru>` mevcut bir paneli `result.json` dosyasından yeniden yazar.

**Sıcaklık hesabı:**
- Termal görüntü santikelvin cinsindendir: K = değer/100, °C = K − 273,15.
- Kutudaki insan bandı (298,29–312,25 K, hava kaskadı ayarı) piksellerinin medyanı ve en büyüğü verilir, ayrıca kutudaki en sıcak piksel.
- Bu, termal kameranın yüzey sıcaklığıdır; simülasyonda modelin sıcaklığıdır. Vücut içi sıcaklık değildir.

**Güven değerleri** kalibre olasılık değildir; panel bunu `notes` alanında belirtir.

## 9. World→Map doğrulaması

- `validate_registration(reg)` → `VALIDATED` | `NOT_VALIDATED` | `INVALID` + `reasons` + `quality`.
  - Esra'nın bayrağı (`registration_validated`) ve alanların varlığı/sonluluğu denetlenir.
  - `ground_truth_used=true` olan kayıt `INVALID` sayılır.
  - `INVALID` kayıtla dönüşüm kurulmaz.
- Dönüşüm belirsizliği her hava konumuna eklenir: σ_xy = max(p90_nn_error, 0,05) ve σ_yaw·r.
- `WorldMapConsistency`: çalışma zamanında, GT kullanmadan çalışır.
  - Aynı kazazedenin hava (map'e çevrilmiş) ve kara (map) konumları karşılaştırılır: d² = eᵀ(C_hava + C_kara)⁻¹e.
  - Durumlar: `CONSISTENT`, `INCONSISTENT` (medyan d² > 5,991), `INSUFFICIENT_DATA` (< 2 kazazede).
  - `mean_residual_xy_m` ve `systematic_offset_suspected` sistematik kaymayı gösterir.
  - Karar vermez, dönüşümü değiştirmez.
