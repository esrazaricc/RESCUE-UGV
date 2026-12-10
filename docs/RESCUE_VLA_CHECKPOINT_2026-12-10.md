# RESCUE-VLA — 10 Aralık 2026 geliştirme kontrol noktası

**Durum:** Araştırma prototipi. Algılama ve deterministik kara navigasyonu doğrulandı; hava-kara koordinasyonu, konumlandırma doğruluğu ve öğrenilmiş VLA kararları henüz doğrulanmadı.

## Doğrulanan deneyler

### Kara algılama ve füzyon

456 yeni simülasyon görüntüsü (260 pozitif, 196 negatif; 330 referans kutu), aynı confidence=0.50 ve NMS IoU=0.45, kutu eşleşmesi IoU≥0.50.

| Hat | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 RGB | 206 | 148 | 124 | 58.19% | 62.42% | 60.23% |
| V4 RGB | 219 | 82 | 111 | 72.76% | 66.36% | 69.41% |
| V4 RGB + termal | 219 | 59 | 111 | 78.78% | 66.36% | 72.04% |
| V4 katı RGB + termal + derinlik (Fusion V3) | 165 | 48 | 165 | 77.46% | 50.00% | 60.77% |

V4 RGB+termal ile 196 negatif görüntüde görüntü düzeyinde yanlış alarm yok; kutu düzeyindeki FP sayısı sıfır değildir. Derinlik, adayları katı biçimde elemek yerine 3B konumlandırma ve güvenli yaklaşma için kullanılacak. Termal bant tabanlı simülasyon etiketleri termal füzyonu iyimser gösterebilir. Eski eğitim verisiyle tüm olası çakışmalar bağımsız biçimde denetlenmiş değildir; gerçek dünya başarısı gösterilmemiştir. Nihai eşik yalnız doğrulama verisinden seçilecektir.

### Hava algılama

Canlı sensör aktarımında zaman eşleştirme denetimi 10/10 başarılı, ölçülen RGB/termal/derinlik zaman farkı 0 ms. Mevcut oturumdan kaydedilen beş karede 3 termal-derinlik hipotezi, 3 birebir RGB eşleşmesi ve bir düşük güvenli RGB-only aday elde edildi. RGB güvenleri: %94.44, %93.85, %92.62; model işlem süresi medyanı 101.35 ms (yerel CPU). Beş kare yalnız bir benzersiz sensör üçlüsü içerir. Bu deney genel doğruluğu, hedef kimliğini veya hareketli hava-kara entegrasyonunu kanıtlamaz.

### Güvenli kara navigasyonu ve poz denetimi

Üç ayrı tek hedefli deterministik keşif çalıştırması NAV2_SUCCEEDED ile tamamlandı. Aynı hedef/benzer başlangıç koşulları nedeniyle bunlar üç bağımsız dünya testi değildir. İlk plan 42/254 bilinmeyen gövde alanı örneği nedeniyle reddedildi. Kabul edilen plan 3.893 m, minimum planlanan açıklık 1.641 m, 239/239 bilinen gövde alanı örneği. Bu değerler plan metrikleridir, kat edilen fiziksel mesafe veya ölçülmüş gerçek engel açıklığı değildir.

Son birleşik deney: `paired_20261210_235257`, navigasyon raporu `v4_search_once/20261210_235306/REPORT.json`.

| Metrik | Sonuç |
|---|---:|
| Sonuç | PAIR_COMPLETE / NAV2_SUCCEEDED |
| Eşzamanlı poz örneği / başarısız örnek | 89 / 0 |
| Navigasyon gözlem aralığı kapsandı / hareket gözlendi | true / true |
| Maksimum gerçek yer değiştirme | 3.8086 m |
| Maksimum gerçek yön değişimi | 102.6764° |
| Maksimum ham odometri yön hatası | 48.8885° |
| Maksimum SLAM yön hatası | 22.6934° |
| Son ham odometri XY hatası | 2.3897 m |
| Son SLAM XY hatası | 0.1876 m |
| Son odometri durağan | true |

Gazebo gerçek pozu yalnız değerlendirme referansıdır, navigasyon girdisi değildir. World–map kalibrasyonu onaylanmadı. Önceki sabit sahne offline karşılaştırmasında LiDAR–harita medyan mesafesi mevcut SLAM yönüyle 57.18 cm, Gazebo yönüyle 3.89 cm olarak raporlandı. Tekerlek geometrisi nominal olarak uyumludur; kayma veya SLAM ayarlarının kök neden olduğu henüz kanıtlanmamıştır. Gazebo bellek büyümesi ayrı açık sorundur.

### VLA / Gemstone O1

- Temporal VLA mimarisi: 243607 parametre, yaklaşık 1.25 MB ONNX; EXPLORE, VERIFY, APPROACH, REPORT, STOP eylem sınıfları ve 16 hedef yuvası + NO_TARGET.
- Gemstone O1 üzerinde CPU ile ayrı bileşen testleri: temporal ağ medyan 105.65 ms, V3 kara modelinin forward medyanı 230.04 ms, V3 kara füzyon hattı 243.17 ms, 640 hava modelinin forward medyanı 834.60 ms. Bunlar uçtan uca sistem ölçümleri değildir. NPU, fiziksel sensör ve bütünleşik V4 hattı doğrulanmadı.
- Temporal model ağırlıkları eğitilmemiştir. Rastgele ağırlıkların ONNX eşdeğerliği, öğrenilmiş karar başarısı değildir. Uzman eylem/ hedef etiketleri eğitim için eksiktir.

## Öncelikli işler — bir günlük paralel sprint

| Sorumlu | Teslim | Kabul ölçütü |
|---|---|---|
| Arzu | ARZU_PERCEPTION_RUNTIME_V1.zip | Mevcut V4 kara ve 640 hava modelleri için ortak salt-okuma arayüzü; örnek JSON, regresyon testleri, CPU performans raporu |
| Sahra | SAHRA_VLA_EXPERT_DATASET_V1.zip | Epizot bazında denetlenen gerçek uzman etiketleri; manifest, split, veri doğrulayıcı ve kapsam raporu |
| Esra | Poz denetimi ve güvenli hava-kara planı | 89 ham poz kaydından hata gelişimi; kontrollü düz/dönüş karşılaştırması; doğrulanmamış koordinatla hareket yok |

### Arzu: Runtime sözleşmesi (öneri)

Girdi: `source`, `stamp_ns`, `rgb`, `thermal`, `depth`, sensör başına zaman damgası ve birimler. RGB uint8, termal centikelvin, depth metre float32; geçersiz depth ayrı maskelenir. Kamera kalibrasyonu ve frame ID sağlanırsa metadata olarak taşınır. Girdi şekilleri ve zaman eşleştirme kontrol edilir. Çıktı: `source`, `stamp_ns`, `candidates`, `latency_ms`, `sensor_status`, `model_sha256`. Aday: `bbox_xyxy`, `confidence` (RGB yoksa null), `rgb_support`, `thermal_support`, `valid_depth_fraction`, `depth_valid`, `status`. RGB-only/thermal-only adaylar korunur; aday kimliği kare içidir, kalıcı kimlik değildir. `motion_authorized=false`, `registration_validated=false`. Tespitler adaydır, kesin kazazede değildir. Mevcut 456 testte sabit eşik regresyonu; val tabanlı eşik seçimi ayrı. Eksik, geçersiz, eşleşmeyen ve zaman uyumsuz girdi testleri; CPU medyan/P95, RAM ve model hash kaydı. Yeniden eğitim veya yeni mimari zorunlu değil.

### Sahra: Veri sözleşmesi (öneri)

Manifest satırı: `episode_id`, `scene_id`, `world_id`, `stamp_ns`, `language_instruction`, `expert_action_label`, `executed_action`, `previous_executed_action`, `target_id`, `sensor_paths`, `sensor_stamps_ns`, `pose`, `safety_status`, `action_result`, `label_valid`, `label_evidence`, `split`. Eylemler: EXPLORE, VERIFY, APPROACH, REPORT, STOP. Eksik alan null, geçersiz etiket eğitim dışı. Hedef: mümkünse 15 farklı epizot ve 100 doğrulanmış karar örneği; gerçekleşmeyen hedefler açıkça raporlanır. Eksik modaliteye sıfırdan görüntü uydurulmaz. Eylem önerisi ve gerçekleşen eylem ayrıdır; başarısız navigasyon başarılı APPROACH/REPORT değildir. Türkçe talimat kaynağı ve eylem etiket kanıtı korunur. Split epizot/sahne bazında, veri hash çakışması yok. Hareketli hava-kara veri toplama kalibrasyon doğrulanana kadar zorunlu değil. Mevcut eğitim yükleyicisine dönüştürme gerekebilir; yeni şema doğrudan uyumluluk iddiası değildir.

## Yeniden üretim ve açık işler

Kodlar `fusion_v3_dev/` altında, dış model ağırlıkları, Sevde simülasyon teslimi, ROS ortamı ve mevcut fusion yardımcıları gerektirir. Salt-okuma testleri ile başlanır; `--paired-run` mevcut tek hedefli simülasyon navigasyonunu otomatik başlatır, salt-okuma deneyi değildir. Gerçek araçta çalıştırılmamalıdır.

- [x] Ortak eşikte V3/V4 test ve füzyon ablasyonu
- [x] Canlı sensör aktarımı; sabit hava replay eşleştirmesi
- [x] Deterministik tek hedef keşif ve eşzamanlı poz denetimi
- [ ] Odometri/SLAM kök neden ve bağımsız world–map doğrulaması
- [ ] Güvenli hava hedefi gözlem noktasına ulaşma, kara doğrulaması, 3B raporlama
- [ ] Uzman eğitim pilotu, ardından yeterli çeşitlilikte veri ve VLA eğitimi
- [ ] Ayrılmış senaryolarda öğrenilmiş policy / deterministik baseline karşılaştırması
- [ ] Bütünleşik eğitilmiş VLA + V4 Gemstone O1 testi

Bu belge terminal sonuçlarından hazırlanmış özet kontrol noktasıdır; ham rapor/arşivlerin yerine geçmez. Büyük model/dataset arşivleri, ham görüntüler, yerel kullanıcı yolları ve erişim anahtarları GitHub'a eklenmemelidir. Ekip teslimlerinin paylaşım izni ayrıca kontrol edilmelidir.
