# RESCUE V10 — VLA ile Dışarıdan Yönetilen Hava–Kara Arama Sistemi

**Tarih:** 17.12.2026 · **Hazırlayan:** Arzu

V9.1 hava–kara arama + Nav2 sistemi, hedef seçimini dış VLA kararlarına bırakan ve sürekli çalışan bir sisteme dönüştürüldü.

- Algılama V9.2'dir ve değiştirilmedi.
- Model eğitimi yapılmadı.
- Güvenlik eşikleri ve STOP mekanizmaları değiştirilmedi.
- Kazazede koordinatları SDF dosyasından alınmadı.

## 1. Teslim edilenler

| İstenen | Nerede |
|---|---|
| Kaynak kodları | `rescue_vla_v10/` (V9.2 tabanı + `vla_bridge/`). `models/` V9.2 ile aynı olduğu için pakete konmadı; mevcut V9.2 `models/` klasörü kopyalanır. |
| Başlatma komutu | `bash rescue_vla_baslat.sh` (tek komut, sürekli çalışır) · `--test`: test komutlarıyla birlikte |
| Giriş-çıkış JSON örnekleri | `vla_bridge/ornek_json/` (canlı test 3'ten), `vla_bridge/test_komutlari/`, `ARAYUZ_VLA.md` |
| Canlı Gazebo test sonuçları | `canli_test/` (3 koşu + sensör ölçümü), bu belge bölüm 4 |

## 2. İstenen maddeler → yapılan

1. **Tek komutla çalışan simülasyon.** `rescue_vla_baslat.sh` şunları sırayla başlatır:
   - Gazebo (Sahra enkaz dünyası) ve ROS köprüleri,
   - `safety_watchdog_v2`,
   - harita, AMCL ve Nav2,
   - Watchdog üzerinden hız köprüsü,
   - algılama (V9.2) ve canlı panel,
   - hava aracı keşif düğümü,
   - VLA sensör arayüzü,
   - Sahra R18 bağlantısı,
   - VLA görev yöneticisi.

   Sistem hazır olunca `SISTEM_HAZIR` yazar ve Ctrl+C'ye (ya da `kill -TERM`) kadar çalışır; kapanırken başlattığı her şeyi durdurur.
2. **Zaman eşlemeli RGB, termal, derinlik ve konum (hava + kara).** `vla_sensor_bridge.py` iki araç için de çalışır.
   - RGB ile ±50 ms içindeki termal ve derinlik kareleri eşlenir.
   - Konum o anın TF'inden alınır ve map çerçevesine çevrilir.
   - Üç görüntü ve konum aynı damga ile `/rescue/vla/{ground,aerial}/*` konularına yazılır.
   - Paket özeti `/rescue/vla/sensor_sync` konusuna yazılır.
3. **Aday, koordinat, belirsizlik ve doğrulama durumu (JSON).** `/rescue/vla/victims` konusuna 1 Hz yazılır. Şema: `rescue_vla_target_candidates_v1`. Kaynak algılamadır; SDF kullanılmaz.
4. **EXPLORE / VERIFY / APPROACH / REPORT / STOP + hedef kimliği.**
   - Karar girişi: `/rescue/vla/decision`. Her karara `/rescue/vla/decision_ack` ile kabul ya da ret ve gerekçesi döner.
   - Şunlar reddedilir:
     - doğrulanmamış hedefe REPORT,
     - meşgulken yeni hareket,
     - STOP sonrası operatör onayı (RESUME) gelmeden hareket,
     - bilinmeyen ya da birleşmiş kimlik,
     - tekrar kullanılan `decision_id`.
5. **Seçilen kazazedenin Sahra'nın güvenli navigasyonuna gönderilmesi.** APPROACH, Sahra'nın ARAYUZ_R18 sözleşmesindeki görev JSON'unu `/rescue/r18/task` konusuna gönderir ve `/rescue/r18/status` konusunu dinler. Hedef konumu ve belirsizliği algılamanın R18 adayından gelir.
6. **Varıştan sonra yeni kara gözlemleri ve doğrulama sonucunun aktarılması.** Bunlar `/rescue/vla/events` konusuna ARRIVED olayı olarak yazılır. İçinde şunlar bulunur:
   - `ground_observation`: görülen kare sayısı, RGB/termal/derinlik, bağımsız gözlem sayısı, güven, son kara konumu ve σ;
   - `arrival_verification`: algılamanın varış doğrulaması.

   VERIFY sonucu ayrıca VERIFICATION_RESULT olayı olarak yazılır.
7. **Doğrulamadan sonra aramaya devam.** REPORT'tan sonra görev yöneticisi IDLE'a döner. Raporlanan hedef tekrar seçilemez; EXPLORE ve diğer hedefler devam eder. Testte üç kazazede art arda işlendi.
8. **Test komutları.** `test_komutlari/*.json` dosyaları ve `vla_test_player.py` kullanıldı. Hepsinde `"source": "TEST_COMMAND_NOT_VLA"` alanı var. Gemstone'daki VLA aynı konuya yazacak; test oynatıcısı o zaman çalıştırılmaz.

## 3. Kısıtlar nasıl korundu

- **Model eğitimi ve algılama algoritması:** Değişmedi. `live_node.py` dosyasına yalnız iki arayüz konusu eklendi:
  - panelin JSON'unun konu olarak yayınlanması,
  - REPORT'ta mevcut `mark_reported` çağrısı.

  pytest sonucu: 154 geçti, 2 atlandı (V9.2 ile aynı).
- **Güvenlik eşikleri ve STOP:**
  - Hız zinciri aynı: Nav2 → Watchdog köprüsü → `safety_watchdog_v2`.
  - VLA katmanı hız yayınlamaz ve Watchdog'a dokunmaz; tüm çıktılarda `motion_authorized: false` bulunur.
  - VLA STOP kararı yalnız R18 görevinin iptalini ister ve hava aracını HOLD'a alır. Var olan durdurma mekanizmalarına ek bir yoldur, onları değiştirmez.
  - STOP'tan sonra operatör RESUME gelmeden hareket kararı kabul edilmez. RESUME, Supervisor ve Watchdog kilitlerini açmaz.
- **Kazazede koordinatları:** SDF'ten alınmadı. Dünya dosyası yalnız Gazebo'yu başlatmak için kullanılır; içinden yalnız varlık yolları yerelleştirilir. Gerçek gövde merkezleri yalnız test sonrası puanlamada (`vla_eval.py`) kullanıldı.

## 4. Canlı Gazebo test sonuçları

### Test 3: düzeltmelerden sonraki tam koşu (`canli_test/20261217_211448`)

Tek komutla başlatıldı: `bash rescue_vla_baslat.sh --test`.

- 19 karar verildi, 0 beklenmeyen sonuç.
- 3 kazazede doğrulandı ve raporlandı.

| Hedef | Rapor konumu → gerçek gövde merkezi | Hava–kara mesafesi (≤0,30) | Gidiş | Gözlem mesafesi |
|---|---|---|---|---|
| V001 (victim_01) | 0,261 m | 0,267 ✔ | 1. bakış NOT_CURRENTLY_CONFIRMED → 2. bakış (60° farklı yön) doğrulandı | 2,32 / 2,19 m |
| V002 (victim_03) | 0,218 m | 0,281 ✔ | STOP testi + RESUME → 149 s sim, varış hatası 0,14 m | 2,31 m |
| V003 (victim_02) | 0,066 m | 0,061 ✔ | 136 s sim, varış hatası 0,15 m | 2,32 m |

- Raporlar üç farklı gerçek kazazedeye karşılık geliyor; yanlış ya da çift rapor yok.

Olumsuz testler beklendiği gibi reddedildi:

| Karar | Ret gerekçesi |
|---|---|
| Bilinmeyen hedefe REPORT | `UNKNOWN_TARGET_ID` |
| Doğrulanmadan REPORT | `TARGET_NOT_VERIFIED` |
| STOP sonrası APPROACH | `STOPPED_OPERATOR_RESUME_REQUIRED` |

- STOP geldiğinde Nav2 hedefi iptal edildi (R18 STOPPED, CANCEL). Görev yöneticisi STOPPED'a geçti; operatör RESUME'u gelince devam etti.

**Sensör arayüzü canlı ölçümü:** `canli_test/ornek_json_canli/` (`sensor_sync_olcum.json`, `cikis_sensor_ground.json`, `cikis_sensor_aerial.json`).

- Paketlerde RGB, termal ve derinlik damgası aynı (zaman farkı 0 ms); konum map çerçevesinde.
- Kara aracı: 1,7–2,9 paket/s (duvar saati; simülasyon gerçek zamandan yavaş).
- Hava aracı: tarama sırasında 40 saniyede 1 paket geldi. Aynı damgalı üçlü ve konum doğru (ör. xyz −5, −6, 15), ama hız düşük.
  - Nedeni: keşif düğümü her adımda simülasyonu duraklatıp hava aracını konumlandırıyor (V9.1 tarama yöntemi), hava kameraları da az kare üretiyor.
  - Hava verisi süreklidir ama seyrektir. Hava aracı daha sık veri gerektiriyorsa keşif düğümünün adım hızı ayarlanmalı; buna dokunmadım.

### Önceki koşular: bulunan hatalar ve düzeltmeleri

| Koşu | Ne oldu | Düzeltme |
|---|---|---|
| 0 (silindi) | Test bağdaştırıcısında `self.handle` adı ROS Node'unun özelliğiyle çakıştı; görev FAILED oldu | Ad değiştirildi (`goal_handle`) |
| 1 `20261217_204251` | Gezinme, varış ve STOP çalıştı, ama hiç rapor çıkmadı. Varışta algılama SAME_VICTIM_VERIFIED verdi. Sonraki VERIFY'da durağan robot yeni bağımsız gözlem üretmedi (algılama, durağan robotun aynı karelerini bağımsız gözlem saymaz; V6.1 kuralı, değişmedi). Görev yöneticim bu "yeni kanıt yok" sonucunu doğrulamayı silmiş gibi kaydetti. Ayrıca ikinci taramadaki yeni aday V005, varışta algılamanın V001 ile birleştirdiği kimlikti; sonraki kararlar "bilinmeyen hedef" diye reddedildi. | Görev yöneticisinde "ziyaret doğrulaması" kuralı ve birleşme bildirimi (TARGET_MERGED). Algılamaya dokunulmadı. |
| 2 `20261217_210442` (yarım) | V001 doğrulandı ve raporlandı, STOP/RESUME çalıştı. Ama `live_node.py`'ye eklediğim rapor satırında yazım hatası (`d[target_id]`) algılama düğümünü çökertti; V002 doğrulanamadı. | Satır düzeltildi (`d['target_id']`). Koşu durduruldu ve test 3 yapıldı. |

Ek notlar:

- Sensör arayüzünün ilk sürümü eşleşme ararken yalnız en yeni RGB'ye bakıyordu ve paketlerin çoğunu atıyordu. Test 1 sırasında düzeltildi: en yeni ortak an aranıyor. Bundan sonra paket hızı 0,56 Hz'den 2,9 Hz'e çıktı.
- Test 3'te test oynatıcısının ilk turda adaylar için beklediği 240 s duvar saati yetmedi; oynatıcı ikinci keşfe geçip sonra hedefleri işledi. Bu test oynatıcısının bekleme süresiyle ilgili, sistemin değil.

## 5. Bilinmesi gerekenler

1. **Sahra'nın yürütücüsü bu makinede yok.** Sahra'nın R18 yürütücüsü (Supervisor, R17 LOOK-AT, snapd) bu makinede bulunmadığı için canlı testte `r18_nav2_adapter.py` kullanıldı.
   - Aynı konu sözleşmesini Nav2 ile uygulayan bir TEST bağdaştırıcısıdır.
   - Görev doğrulama kurallarını uygular: benzersiz kimlik, σ 0–1, gözlem mesafesi 2,08–2,27, BUSY.
   - Gözlem noktası güvenli boşlukta seçilir; aynı hedefe sonraki görevde bakış yönü ≥60° farklıdır.
   - `TARGET_CONFIRMED` vermez.

   Sahra'nın köprüsüyle çalıştırmak için `--nav sahra` yeterli; görev yöneticisi aynı kalır.
2. **İptal konusu önerisi:** `/rescue/r18/cancel {"task_id"}`. Sahra'nın köprüsünde iptal konusu yok; STOP kararının Nav2 hedefini iptal edebilmesi için bunu öneri olarak ekledim. Sahra eklemezse VLA STOP yine kabul edilir ve yeni hareket kararları kilitlenir. Ama sürmekte olan R18 görevi bu konu olmadan iptal edilemez; o zaman Sahra'nın kendi durdurma mekanizması gerekir.
3. **VERIFY'ın durağan robottaki anlamı:** Varıştaki doğrulama, yaklaşma sırasındaki kareleri kullanır. Durağan robotta VERIFY yeni bağımsız gözlem üretmez ve `NOT_OBSERVED_BY_GROUND` (yeni kanıt yok) döner; bu ziyaret doğrulamasını silmez. Çelişen sonuçlar ise (POSITION_INCONSISTENT, AMBIGUOUS, MODALITY_MISSING) ziyaret doğrulamasını iptal eder.
4. **Hava aracı kesintisi:** Hava aracı keşif düğümü, V9.1 tarama aracındaki yöntemi kullanır (duraklat → konumla → TF). Simülasyon her adımda kısa süre durur.
5. **Watchdog kaydı:** Watchdog kaydında `STOP_NO_LIDAR` satırları V9.1 koşusundakiyle aynı biçimde görülüyor (V9.1'de 62, test 3'te 126 satır; test 3 daha uzun). Watchdog'a dokunulmadı.
