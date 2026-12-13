# RESCUE-VLA keşif karar modülü

Taban commit `e689a2666ddd1ef28751ed671971b0d4eb5408df`, branch `esra/global-navigation-20261213`. Çalışma branch'i `sahra/exploration-decisions`. Arayüz, `rescue_global_final` içindeki görev yönetimine geometri raporu, alternatif gözlem pozları ve kazazede öncelik sırası sağlar. Çıktı her zaman `motion_authorized: false` içerir. Nav2 ve mevcut görev güvenlik zinciri uygulamanın yürütme yetkisini taşır.

| Dosya | İçerik |
|---|---|
| `traversability.py` | Hava/yer katmanları, yönelimli ayak izi, erişilebilirlik ve rota maliyeti |
| `information_gain.py` | Sınırlı görüş mesafesindeki yeni bilinmeyen hücreler |
| `frontier_selector.py` | Alternatifler, görev şeması adaptörü, snapshot CLI |
| `target_priority.py` | Konum belirsizliği, görüş hattı ve hareket maliyetiyle kazazede sıralama |
| `exploration_memory.py` | Tamamlanan/başarısız keşif noktaları, yeniden deneme süresi |
| `test_exploration.py` | Karşılaştırmalar, regresyonlar ve sentetik snapshot testi |
| `RESEARCH.md` | Araştırma kaynakları, tasarım kararları ve ölçülen sonuçlar |
| `README.md` | Kullanım ve entegrasyon sözleşmesi |

Mevcut `rescue_heading_audit.py` içindeki lattice fonksiyonuna yalnızca isteğe bağlı ters geçiş ve başlangıç seçenekleri eklendi. Önceki çağrının varsayılanları korunur.

## Çalıştırma

Python 3.10+, NumPy ve SciPy gerekir. Repo kökünden:

```bash
cd rescue_global_final
python -m unittest -v test_exploration
python test_exploration.py
python -m unittest discover -v -p 'test*.py'
```

Son komut mevcut navigasyon regresyon paketini de tarar. Bazı mevcut testler arşiv sağlandığında çalışır. Bu komutlar ROS 2 veya Gazebo açmaz.

### Mevcut görev kaydından rapor

```bash
python frontier_selector.py --snapshot /yol/mission/snapshot_00 --out kesif_raporu.json
```

Snapshot; `SNAPSHOT_CHECK.json`, `REGISTRATION_GEOMETRY_V1_REPORT.json`, `AERIAL_MAP_PREVIEW.json` ve `capture/` altında `MAP_REPORT.json`, `SLAM_MAP.npz`, `AERIAL_CANDIDATES_V1.json` ile onun işaret ettiği depth NPZ dosyasını içermelidir. Şema güncel `registration_snapshot_v1.py` ve `rescue_global_exploration.build` üzerinden kullanılır. Kayıt tutarlılığı ve hava verisi zaman damgası kontrol edilir. `FINAL_REAL_REPLAY.json` önceki çalışmanın çıktı raporudur ve bu komutun girdi dosyalarını içermez.

### Görev yönetimi ve VLA bağlantısı

`rescue_mission_final.py` içindeki canlı `grid_data()` sözleşmesi ile bir kenar analizinde şu şekilde çalıştırılabilir. İlk değerlendirme için aynı snapshot'tan alınan harita, poz ve hedefleri kullanın.

```python
from exploration_memory import ExplorationMemory
from frontier_selector import mission_report

memory = ExplorationMemory()  # Bir simülasyon görevi boyunca aynı nesne.
report = mission_report(
    grid, resolution, origin, rotation, pose, aerial_preview_rows,
    aerial_floor=aligned_aerial_floor,  # Hava katmanı yoksa None.
    memory=memory, sensor_range_m=scan_range_max,
)
```

- Grid, ROS OccupancyGrid düzeninde `[satır, sütun]` dizisidir. `-1` bilinmeyen, `0` boş, `1–100` dolu veya temkinli ele alınan hücredir. Poz ve harita orijini metre, açı radyandır. `rotation` grid eksenlerinden `map` eksenine döndüren 2×2 matristir. Harita boyutu en fazla 250.000 hücredir. Genel geometri çözünürlüğü 0.02–1 m, mevcut `MapGuard` adaptörü 0.02–0.25 m destekler.
- Geçilebilir bölge maskesi için `Traversability.costs` üzerindeki sonlu durumlar kullanılabilir. `np.isfinite(terrain.costs).any(axis=0)` en az bir yönelimle erişilebilen hücreleri, `np.isfinite(terrain.costs[heading])` seçilen yönelimle erişilebilenleri verir.
- `aerial_floor` eşlenmiş, aynı boyutlu bir bool dizisidir. `snapshot_report` depo içindeki 3B depth izdüşümünden otomatik üretir. `propose` ayrıca güvenilir ve çakışması doğrulanmış hava engelleri için `aerial_obstacles` kabul eder. Taslaktaki geçici hava kaydı keşif puanı içindir. Bu akışta hava engeli vetosu için ek kayıt doğrulaması gerekir.
- `alternatives` alanı açıklamayı, skor ve kazanımı, aday pozunu ve yönelimli geometrik rota ipucunu taşır. `staging_prefix` mevcut MapGuard ve duruş bölgesi kontrolünden geçmiş, 5.5 m ile sınırlı adaydır. Alan `null` ise bu hedef için uygun kısa duruş bulunamamıştır. Rota ipucunda ters geçiş ve yerinde dönüş bulunabilir.
- `targets` varsayılan 1.8–2.3 m gözlem bandı içinde geometrik duruşu bulunan adayları önce sıralar. Varsa `uncertainty_m` konum belirsizliği yarıçapı bandı iki yandan daraltır. Güncel hava önizlemesinde güven skoru ve konum belirsizliği bulunmayabilir. Bu durumda JSON güven skorunu `null` gösterir, skorlamada nötr ağırlık ve geometride 0 m ek belirsizlik kullanılır. Gözlem pozu yakınlık hipotezidir. Arzu'nun yer doğrulaması ve kimlik eşleştirmesi ayrıca gerekir.
- VLA karar girdisine `diagnostics`, `alternatives` ve `targets` alanlarını verin. Güvenli aday önerileri görev bağlamı olarak kalır. Gelecekte bir aday Nav2'ye gönderilecekse mevcut `ComputePathToPose`, rota/standoff ve duruş kontrolü, TF, watchdog, collision monitor ve görev geçiş kuralları uygulanmalıdır. Aday skoru VLA komutuyla güvenlik onayına çevrilemez. Bu branch'te canlı VLA inference ve Nav2 yürütme bağlantısı açılmadı.
- Gözlem tamamlanırsa `memory.record(option['pose'][:2], 'observed', option['site_revision'])` kullanın. Başarısız ve teyit edilmiş preflight veya ilerleme için sırasıyla `blocked` ve `stalled` kullanın. Her yeni karar döngüsünde `memory.advance()` çağırın. Bellek bir görev boyunca sabit `map` çerçevesinde tutulur. Çerçeve yeniden konumlanırsa bellek yeniden başlatılmalıdır. Geçiş sırasında uğranan pozları keşif tamamlandı olarak işaretlemeyin.
- Her öneri güncel geometriye göre yeniden hesaplanır. Adaylardan biri başarısız olursa aynı yerel harita koşullarında aynı bölge üç karar döngüsü bekletilir. Gözlemlenmiş hedef yerel iz değişene kadar bastırılır. Başka hedeflere giderken bu hücrelerden tekrar geçilebilir.

## Doğrulama kapsamı

Sentetik testler farklı geometriler, harita öteleme/dönüşümü, kapalı görüş, hava–kara katmanı çelişkisi, çıkmaz geri dönüşü ve görev snapshot şemasını kapsar. Karşılaştırmalar ve metrikler [RESEARCH.md](RESEARCH.md) dosyasında. Farklı Gazebo dünyalarında kapalı çevrim testi, WSL'deki gerçek A6/A7 snapshot'larının yeniden oynatılması ve fiziksel kazazede varışı bu çalışmada doğrulanmadı.
