# V8 JSON Arayüz Belgesi — Live Perception & Target Manager

Şema: `rescue_perception_v8`. Her çıkarım sonunda (`process_ground`, `process_aerial`, `tick`) bir **zarf** üretilir; `targets` listesindeki her kayıt aşağıdaki sabit alanlara sahiptir. `motion_authorized` zarfta ve her hedefte **her zaman `false`**: algılama modülü hareket yetkilendirmesinden sorumlu değildir; `recommended_observation` bir hız/hareket komutu değildir, navigasyon kararını görev yöneticisi ve Supervisor verir.

## Zarf

| Alan | Anlam |
|---|---|
| `schema` | `rescue_perception_v8` |
| `stamp_ns`, `source` | çıkarımın karesi (ns) ve kaynağı: `ground`, `aerial`, `tick` (kare yok, zamanlayıcı) |
| `frame_id` | `map` |
| `frame_check` | `StreamGuard` sonucu: `flags`, `independent`, `content_hash`, `sensor_hashes`, `status` |
| `stream_health` | kaynak başına `stream_status` (`LIVE`, `STALLED`, `NO_DATA`), `stream_age_s`, bayrak sayaçları |
| `world_map` | World→Map dönüşümü durumu (`available`, `validated`, `source`, `sigma_xy_m`) |
| `warnings` | örn. `WORLD_MAP_TRANSFORM_UNAVAILABLE`, `*_STEP_ERROR` |
| `latency_ms` | kare başına işlem süresi |
| `targets`, `target_count` | kazazede kayıtları |
| `motion_authorized` | **false** |

## Hedef kaydı (zorunlu alanlar)

| Alan | Tür | Anlam |
|---|---|---|
| `target_id` | str | Kalıcı kazazede kimliği (`V001`…). Tracker kimliği değişse de aynı kişi için sabit kalır. |
| `stamp_ns` | int | Bu kaydın üretildiği an. |
| `frame_id` | str | `map` |
| `map_xy` | [x, y] \| null | Tahmini map konumu (m). **`LOST` iken `null`**; kesin hedef olarak sunulmaz. |
| `position_uncertainty` | obj | `sigma_h_m` (yatay 1σ en büyük özdeğer), `status`, `last_known_map_xy`. `status`: `OBSERVED` (son ~0,5 s'de ölçüldü), `REMEMBERED` (bellek; belirsizlik zamanla büyür), `LAST_KNOWN_UNVERIFIED` (LOST; konum yalnız `last_known_map_xy`'de), `NONE`. |
| `detection_confidence` | float \| null | Son RGB tespit güveni. |
| `sensor_support` | obj | `aerial` ve `ground` için `rgb`/`thermal`/`depth` (bu kazazede için en az bir kez destek geldi mi) ve `last_ns`. |
| `current_confirmation` | obj | **Güncel gözlem penceresinde doğrulama:** `confirmed`, `window_s` (2 s), `independent_observations`, `rgb_thermal_observations`, `required` (2). |
| `historical_confirmation` | obj | **Geçmiş doğrulama:** `confirmed`, `first_confirmed_ns`, `last_confirmed_ns`. |
| `independent_observation_count` | int | Güncel pencerede bağımsız gözlem sayısı. |
| `last_seen_ns` | int \| null | Geçerli bir karede son görülme. |
| `tracking_status` | str | `HYPOTHESIS`, `TRACKED`, `CURRENTLY_VISIBLE`, `CONFIRMED`, `LOST`, `REOBSERVATION_REQUIRED`, `REPORTED`. |
| `recommended_observation` | str | Algısal öneri (aşağıda). |
| `motion_authorized` | bool | **false** |

### Madde 2 için ek alanlar
`seen_current_frame` (bu karede görüldü mü), `last_reliable_observation_ns` (son bağımsız gözlem), `total_independent_observation_count` (tüm zaman), `observation_content_hashes` (penceredeki gözlemler: `stamp_ns`, `source` (ground/aerial), `content`, `rgb`, `thermal`, `depth` hash'leri), `recommendation_reasons`, `association` (`match_confidence`, `status`, `ground_ids`, `aerial_ids`), `visible_body_ratio`, `reported`.

## Güncel ve geçmiş doğrulama

* `historical_confirmation.confirmed`: kazazede bir zamanlar V7 takipçisinin birikimli ölçütlerini (≥ 3 gözlem, ≥ 2 RGB+termal, ≥ 1,5 s, bakış değişimi) sağladı.
* `current_confirmation.confirmed`: geçmiş doğrulama var **ve** son 2 s'de ≥ 2 bağımsız gözlem (farklı zaman damgası + farklı içerik hash'i + sağlıklı kare) **ve** en az biri RGB+termal.
* **Yeni APPROACH/REPORT kararı yalnız `current_confirmation.confirmed == true` ile alınmalıdır.** Geçmiş doğrulama tek başına yetmez; bu durumda `tracking_status = REOBSERVATION_REQUIRED` ve öneri `CURRENT_CONFIRMATION_SUFFICIENT` olmaz.
* Pencere gözlemleri hem kara hem hava robotundan gelebilir (`observation_content_hashes[].source`); yalnız kara gözlemi isteyen görev yöneticisi bu alanı süzebilir.
* Aynı içerikli, bayat, eşzamansız (`DESYNC`) ya da donmuş sensörlü kareler bağımsız gözlem sayılmaz.

## Durumlar (öncelik sırası)

`REPORTED` (görev yöneticisi `mark_reported` çağırdı; kimlik korunur, yeniden görülünce yeni kazazede açılmaz) → `CONFIRMED` (güncel doğrulama) → `LOST` (> 8 s görülmedi) → `REOBSERVATION_REQUIRED` (geçmiş var, güncel yok) → `CURRENTLY_VISIBLE` (≤ 0,5 s) → `TRACKED` (≤ 6 s bellek) → `HYPOTHESIS`.

## Aktif gözlem önerileri (`recommended_observation`)

`TARGET_LOST`, `CURRENT_CONFIRMATION_SUFFICIENT`, `TARGET_OUT_OF_VIEW`, `ALTERNATIVE_VIEW_REQUIRED`, `TARGET_PARTIALLY_OCCLUDED`, `OUTSIDE_RELIABLE_RANGE` (> 4 m), `REOBSERVE_TARGET`. Yalnız etikettir; hız, yön ya da hedef pozu içermez.

## Giriş sözleşmesi (Sahra / Esra modülleri)

* **World→Map:** `WorldMapTransform.set_from_registration(json)` Esra'nın `registration.json` biçimini (`world_from_map.xy_m`, `yaw_deg`, `registration_validated`, `p90_nn_error_m`) çalışma zamanında alır. Dönüşüm yokken hava adayları map'e çevrilmez, eşleştirilmez ve `WORLD_MAP_TRANSFORM_UNAVAILABLE` uyarısı verilir. Sabit dünya koordinatı ve gerçek kazazede konumu girdi değildir.
* **Kara:** `add_odometry` (`odom→chassis`) ve `add_transform` (`map→odom`, SLAM). **Hava:** `add_aerial_transform` (dünya ← optik TF).
* **Görev yöneticisi:** `mark_reported(target_id, stamp_ns)`.
* Kare girişi: `process_ground` / `process_aerial` (`rgb` uint8 HxWx3, `thermal` uint16 santikelvin, `depth` float32 metre, `sensor_stamps_ns` her sensör için ns, isteğe bağlı `now_ns`). Sensör yoksa `None`; kare yine işlenir ve `MISSING:<sensör>` bayrağı düşer.
