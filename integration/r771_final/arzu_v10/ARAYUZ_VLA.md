# RESCUE V10 — VLA Arayüzü (giriş / çıkış sözleşmesi)

Temel: V9.1 hava–kara arama + Nav2 sistemi. Algılama V9.2'dir ve değiştirilmedi. Sistem hedef SEÇMEZ; seçim dış VLA kararıdır.
Tüm mesajlar `std_msgs/String` JSON'dır, `use_sim_time`. Her çıkışta `motion_authorized: false` bulunur.
VLA katmanı hız yayınlamaz, Watchdog'a ve STOP kilitlerine dokunmaz. Hız zinciri değişmedi:
Nav2 → `rescue_nav2_watchdog_bridge` → `safety_watchdog_v2`.

Gerçek örnekler canlı Gazebo testinden alındı: `vla_bridge/ornek_json/` (test 3: `giris_*` girişler, `cikis_*` çıkışlar) ve `canli_test/ornek_json_canli/` (sensör paketleri, kazazede listesi, görev durumu).

## 0. Başlatma (tek komut)

```bash
cd ~/rescue_ugv/rescue_vla_v10
bash rescue_vla_baslat.sh            # sürekli çalışır, Ctrl+C (ya da kill -TERM) ile kapanır
bash rescue_vla_baslat.sh --test     # + TEST komut oynatıcısı (gerçek VLA değil)
```

- Sistem hazır olunca `SISTEM_HAZIR` satırını yazar.
- Seçenekler:
  - `--nav adapter|sahra`: Sahra'nın gerçek köprüsü kullanılacaksa `sahra`.
  - `--world`, `--reg`, `--panel-port`, `--session`.
- Kayıtlar `reports/vla_canli/<zaman>/` altına yazılır. `vla_io.jsonl` tüm karar ve olay giriş-çıkışlarını içerir.

Tek karar göndermek için (elle test):

```bash
python3 vla_bridge/vla_send.py vla_bridge/test_komutlari/02_approach.json --target V001
```

## 1. Zaman eşlemeli sensör arayüzü (`vla_sensor_bridge.py`)

Her araç (`ground`, `aerial`) için en yeni ortak an bulunur: RGB ile ±50 ms içindeki termal ve derinlik karesi. Konum o an için TF'ten alınır ve map çerçevesine çevrilir. Üç görüntü ve konum **aynı damga** ile yeniden yayınlanır (en çok 5 Hz).

| Konu | Tip | İçerik |
|---|---|---|
| `/rescue/vla/{ground,aerial}/rgb` | sensor_msgs/Image | rgb8 |
| `/rescue/vla/{ground,aerial}/thermal` | sensor_msgs/Image | mono16, santikelvin |
| `/rescue/vla/{ground,aerial}/depth` | sensor_msgs/Image | 32FC1, metre |
| `/rescue/vla/{ground,aerial}/pose` | geometry_msgs/PoseStamped | map çerçevesi |
| `/rescue/vla/sensor_sync` | String JSON | `rescue_vla_sensor_bundle_v1` (aşağıda) |

```json
{"schema":"rescue_vla_sensor_bundle_v1","vehicle":"ground","seq":79,"stamp_ns":102200000000,
 "sensor_stamps_ns":{"rgb":102200000000,"thermal":102200000000,"depth":102200000000},"max_skew_ms":0.0,"age_ms":250.0,
 "images":{"rgb":{"topic":"/rescue/vla/ground/rgb","encoding":"rgb8","width":320,"height":240,"source_topic":"/rescue_ugv/camera"}, "...":"..."},
 "pose":{"frame_id":"map","child_frame_id":"rescue_ugv/chassis","xyz":[-12.773,-1.192,0.0],"quat_xyzw":[0,0,0.0004,1.0],"yaw_rad":0.0008},
 "pose_topic":"/rescue/vla/ground/pose","units":{"thermal":"16UC1 santikelvin","depth":"32FC1 metre"},
 "stats":{"bundles":79,"pose_missing":2},"motion_authorized":false}
```

- Hava aracı konumu `world → aerial_recon/.../aerial_rgb_optical` TF'inden alınır. `--reg` World→Map kaydı ile map çerçevesine çevrilir.
- Konumu olmayan paket yayınlanmaz.

## 2. Kazazede adayları (`/rescue/vla/victims`, 1 Hz)

Şema `rescue_vla_target_candidates_v1`. Algılama paneli + R18 adayları + varış doğrulamaları birleştirilir (V9.1 `vla_hedef_ornek.py` yapısı). Her hedefte şunlar bulunur:

- `target_id`, `map_xy`, `world_xy`, `sigma_h_m`, `covariance_m2`: koordinat ve belirsizlik.
- `verification`: algılamanın son varış doğrulaması (`SAME_VICTIM_VERIFIED`, `NOT_OBSERVED_BY_GROUND`, `POSITION_INCONSISTENT` vb.).
- `eligible_for_visit`, `r18_task`.
- `mission`: görev durumu. Alanları: `approach_attempts`, `last_r18`, `visit_verified`, `visit_contradicted_by`, `reported`.

Tepe alanları: `mission_state`, `active_target`, `eligible_target_ids`.

**Kazazede konumu yalnız algılamadan gelir. SDF'ten ya da Gazebo'dan okunmaz.**

## 3. Görev arayüzü — karar girişi (`/rescue/vla/decision`)

```json
{"schema":"rescue_vla_decision_v1","decision_id":"vla-0001","decision":"APPROACH","target_id":"V001",
 "params":{"observation_range":2.175},"source":"GEMSTONE_VLA"}
```

| Karar | target_id | Ne yapar | Reddedilme nedenleri |
|---|---|---|---|
| EXPLORE | – | Hava aracına şerit taraması (`params.lanes/alt/speed` isteğe bağlı) | STOPPED |
| APPROACH | gerekli | Sahra R18 görevi gönderir (`/rescue/r18/task`) | UNKNOWN_TARGET_ID, TARGET_MERGED_INTO_Vxxx, BUSY_*, TARGET_ALREADY_REPORTED, TARGET_HAS_NO_MAP_POSITION, WORLD_MAP_NOT_VALIDATED, STOPPED |
| VERIFY | gerekli | Algılamadan varış doğrulaması ister (`params.dwell_s`, varsayılan 12 s) | UNKNOWN_TARGET_ID, BUSY_*, STOPPED |
| REPORT | gerekli | Doğrulanmış kazazedeyi raporlar; aramaya devam edilir | TARGET_NOT_VERIFIED, TARGET_ALREADY_REPORTED, STOPPED |
| STOP | – | R18 görevini iptal eder, hava aracını HOLD'a alır, durum STOPPED | her zaman kabul |

Kurallar:

- `decision_id` benzersiz olmalıdır; tekrar gelirse `DECISION_ID_ALREADY_USED` ile reddedilir.
- STOP'tan sonra yalnız operatör kaldırabilir. Mesaj `/rescue/vla/operator {"cmd":"RESUME"}` olmalıdır; bu mesaj Supervisor ya da Watchdog kilitlerini açmaz. RESUME gelene kadar EXPLORE, APPROACH, VERIFY ve REPORT reddedilir.
- Sahra R18 `STOPPED` durumu da görev yöneticisini STOPPED'a alır (OPERATOR_REVIEW).
- REPORT, ancak hedef bu ziyarette (son APPROACH ya da VERIFY başlangıcından beri) algılamadan `SAME_VICTIM_VERIFIED` aldıysa ve sonra çelişen bir sonuç gelmediyse kabul edilir.
  - Çelişen sonuçlar: POSITION_INCONSISTENT, AMBIGUOUS, MODALITY_MISSING.
  - `NOT_OBSERVED_BY_GROUND` "yeni kanıt yok" anlamına gelir. Algılama, durağan robotun aynı karelerini bağımsız gözlem saymaz (V6.1 kuralı, değişmedi).

Her karar için onay `/rescue/vla/decision_ack` konusuna yazılır:

```json
{"decision_id":"vla-0001","decision":"APPROACH","target_id":"V001","accepted":true,"reason":null,
 "mission_state":"IDLE","result":{"r18_task":{"task_id":"vla-vla-V001-003","...":"..."}},"motion_authorized":false}
```

## 4. Sahra güvenli navigasyon bağlantısı

Görev yöneticisi Sahra'nın ARAYUZ_R18 sözleşmesini kullanır:

- Görev: `/rescue/r18/task` (`task_id`, `target_id`, `target_xy_map`, `target_uncertainty` 0<σ≤1, `observation_range` 2.08–2.27, `deadline`, `map_stamp`, `session_id`).
- Durum: `/rescue/r18/status`.
- Hedef konumu ve σ algılamanın R18 adayından alınır. Yoksa güncel kazazede listesindeki değerler kullanılır; σ 1'e kırpılır ve bu kırpma olayda belirtilir.

**İptal (V10 önerisi):** `/rescue/r18/cancel {"task_id":...}`. Sahra'nın köprüsünde şu an böyle bir konu yok. STOP kararında bu konu yayınlanır.

**Canlı test:** Sahra'nın yürütücüsü (Supervisor, R17 LOOK-AT) bu makinede bulunmadığı için `r18_nav2_adapter.py` kullanıldı.

- Aynı konu sözleşmesini Nav2 ile uygulayan bir TEST bağdaştırıcısıdır.
- Doğrulama kurallarını uygular: benzersiz `task_id`, σ ve mesafe aralıkları, BUSY durumu.
- Durum sırası: READY → NAVIGATING → ARRIVED. Hata durumları: BLOCKED, STOPPED, FAILED, REJECTED.
- Gözlem noktası haritada 0.65 m boş ve costmap'te 99'dan düşük olmalıdır. Aynı hedefe sonraki görevde bakış yönü ≥60° farklıdır.
- `TARGET_CONFIRMED` vermez; doğrulamayı algılama yapar.

Sahra'nın köprüsüyle çalıştırmak için `--nav sahra` kullanılır; görev yöneticisi değişmez.

## 5. Geri bildirim olayları (`/rescue/vla/events`)

| Olay | Ne zaman | Önemli alanlar |
|---|---|---|
| EXPLORE_STARTED / EXPLORE_DONE | hava taraması başladı / bitti | `aerial_cmd`, `sweep_id` |
| R18_TASK_SENT / R18_STATUS | görev gönderildi / Sahra durumu geldi | `task`, `status`, `reason`, `navigation_result`, `metrics`, `robot_pose` |
| ARRIVED | varıştan sonra | `ground_observation`, `arrival_verification` |
| VERIFICATION_RESULT | VERIFY sonucu | `status`, `verification`, `visit_verified`, `visit_contradicted_by`, `ground_observation` |
| NAVIGATION_FAILED | R18 BLOCKED, STOPPED, FAILED ya da REJECTED | `status`, `reason`, `next_action` |
| REPORTED | REPORT kabul edildi | `report` |
| STOPPED / RESUMED / RESUME_REFUSED | STOP, operatör onayı | `reason`, `requires` |
| TARGET_MERGED | algılama adayı başka kimlikle birleştirdi (ör. ikinci taramadaki yeni kimlik, varışta mevcut kazazede çıktı) | `target_id`, `merged_into`, `verification_status` |

ARRIVED olayındaki alanlar:

- `ground_observation`: yeni kara gözlemleri. Kare sayısı, hedefin görüldüğü kare sayısı, rgb/termal/derinlik, bağımsız gözlem sayısı, en yüksek güven, görünür gövde oranı, son kara konumu ve σ.
- `arrival_verification`: algılamanın varış doğrulaması.
- `merged_into`: aday birleştirildiyse korunan kimlik. Ziyaretteki doğrulama o kimliğe aktarılır; sonraki kararlar o kimlikle verilmelidir. Birleşen kimliğe gelen kararlar `TARGET_MERGED_INTO_Vxxx` ile reddedilir.

Ayrıca şu konular yayınlanır:

- `/rescue/vla/mission_status` (1 Hz): `state` ∈ IDLE, EXPLORING, NAVIGATING, ARRIVED, VERIFYING, STOPPED; ayrıca aktif hedef, raporlananlar, doğrulananlar.
- `/rescue/vla/reports`: şema `rescue_vla_report_v1`. Algılamaya da `/rescue/perception/mark_reported` gider.
- Raporlanan hedef APPROACH ile tekrar seçilemez. Arama EXPLORE ve diğer hedeflerle sürer.

## 6. Test komutları

`vla_bridge/test_komutlari/*.json` ve `vla_test_player.py` **TEST KOMUTUDUR, gerçek VLA değildir**. Hepsinde `"source": "TEST_COMMAND_NOT_VLA"` alanı bulunur. Gemstone'daki VLA aynı `/rescue/vla/decision` konusuna yazdığında test oynatıcısı çalıştırılmaz.
