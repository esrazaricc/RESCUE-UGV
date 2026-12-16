# RESCUE-VLA — Bütünleşik simülasyon baseline

**Amaç:** Bir Türkçe görev talimatından başlayıp mevcut Gazebo/ROS 2 Jazzy simülasyonunda kazazede adayını aramak, tekrar gözlemek, yaklaşma önerisi üretmek ve konum tahminini raporlamak. Bu paket yalnızca simülasyon içindir. Gerçek robotta kullanma.

## Kullanım (WSL Ubuntu)

```bash
unzip -o /mnt/c/Users/Esra/Downloads/RESCUE_VLA_BUTUNLESIK.zip -d ~/rescue_vla_butunlesik && bash ~/rescue_vla_butunlesik/run.sh
```

Varsayılan komut: Enkaz alanındaki kazazedeyi bul, doğrula, güvenli şekilde yaklaş ve konumunu bildir.
Alternatif: `bash ~/rescue_vla_butunlesik/run.sh --prompt 'Kazazedeyi bul ve konumunu bildir.'` (yaklaşma becerisi yasak, keşif yapılabilir). `--headless` GUI açmadan simülasyon çalıştırır. Varsayılan en fazla 36 karar ve yaklaşık 20 dakika görev bütçesi; başlatma/iptal süreleri hariç, aktif eylem tamamlanana/iptal edilene kadar uzayabilir. `Ctrl+C` iptal başlatır. Yeni çalışma ROS domain ve Gazebo partition kullanır, yalnız kendi başlattığı process gruplarını kapatır. Var olan yerel start_ros.sh betiğinin davranışı burada doğrulanamadı.

## Yerel gereksinimler

- `~/rescue_ugv/.venv_flir`, ROS 2 Jazzy, Gazebo Harmonic, Nav2, Ultralytics, PyTorch, NumPy, Pillow, OpenCV.
- `~/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_aerial_exact_normals.sdf` ve yerel mesh/model dosyaları.
- `~/rescue_fizik_normal/start_ros.sh` (alternatif `~/rescue_ugv/rescue_fizik_normal/start_ros.sh`), `~/rescue_ugv/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py`. Bunlar önceki başarılı kullanıcı çalıştırmasından bilinen yollar. Paket bunların yerine yeni bir ROS altyapısı kurmaz. Yerel dosyalar eksikse açık hata verir. Kaynak kodlar değiştirilmez.

## Tasarım ve sınırlamalar

- Arzu'nun doğrulanmış SHA-256 ağırlığı ile YOLO (victim). Eşik .65 önceki doğrulama setinden. Önceki 32 test görüntüsünde 15 TP, 5 FP, 9 TN, 3 FN. Bağımsız dünya yok; veri çakışması bilinmiyor.
- Karakter n-gram öğrenilmiş dil sınıflandırıcı: sınırlı Türkçe arama/yaklaşma/rapor, arama/rapor, dur ve desteklenmeyen görevler. Genel amaçlı LLM değil. Negasyon/durma için ayrıca emniyet kilidi.
- Küçük sinir ağı görev becerisini öğrenilmiş ağırlıklardan seçer. Eğitim 18.000 sentetik soyut durum, 5.000 ayrı sentetik durum; gerçek uzman yörüngesi sayısı sıfır. Çevrimdışı doğruluk gerçek robot başarısı değildir. GRU ağırlıkları kullanılmıyor; tekrar tespit, ziyaret edilen noktalar ve hata sayısı açık bellek olarak tutuluyor. Bu, hiyerarşik VLA baseline'dır, uçtan uca eğitilmiş Temporal VLA değildir.
- Keşif hedefi geometrik aday üretimi ve sentetik ödülden öğrenilmiş regresyon skoru ile seçilir. Görsel algı yüksek seviyeli eylemi etkiler; aday keşif ranker'ı semantik görsel harita değildir. Nav2 sadece güvenli aday rotasını yürütür. Planlanan rotanın kendisi FollowPath ile uygulanır. Kendi motor yayıncısı yoktur. Mevcut collision_monitor, smoother, watchdog, RPP ve unknown-space guard korunur. Güvenli rota yoksa veya sensör/TF/graph bozulursa iptal eder; güvenlik kontrolleri kaldırılmaz.
- RGB ve depth aynı kaynak SDF'de eş kamera pozu ve FOV ile tanımlı, ancak gerçek piksel hizalaması ve depth konvansiyonu doğrulanmadı. 120 ms en büyük kaynak zaman damgası farkı, aralık boyunca ölçülen hareketsizlik koşuluyla kabul edilir. Üç ayrı zaman damgası/benzer kutu ve tutarlı yaklaşık konum aday kanıtıdır; yanlış pozitifler hâlâ mümkündür. Depth kutu alt yüzdelik değerinden hesaplanır; tahmini konum ve mesafe kesin değildir. Yaklaşma kısa ve güvenli rota denetimli simülasyon adımıdır. Termal ve hava girdileri bu baseline'da yoktur.
- Gazebo ground truth, runtime politikada okunmaz. Sadece görevden sonra `evaluate.py` ile robotun fiziksel pozu ve statik model orijinleri karşılaştırılır. Model orijini gerçek kazazede yüzeyini temsil etmek zorunda değildir. Çarpışma sayısı/bağımsız görünürlük doğrulaması yapılmadığı için `task_success_verified` false kalır.
- `CANDIDATE_REPORTED` aday raporunun üretildiğini belirtir, kesin tespit veya bağımsız doğrulanmış görev başarısı değildir. `SAFE_ABORT`, `NO_SAFE_PROGRESS`, `STEP_LIMIT`, `TIME_LIMIT_OR_INTERRUPT` gibi durumlar hata/limitleri gösterir. Başarısızlıkta da ZIP üretilir. `final_stationary` gerçek odometri kontrolünün sonucudur.
- `run.sh` ve `mission.py` canlı ROS/Gazebo ortamında burada çalıştırılamadı (ROS, Gazebo, Ultralytics yok); 9 çevrimdışı test, Python derleme, shell syntax, önceki gerçek 48 kayıtla replay yapıldı. Yeni YOLO çıkarımı veya motor hareketi yok. Gemstone cihazında test yapılmadı.

## Sonuç

`/mnt/c/Users/Esra/Downloads/VLA_BUTUNLESIK_KANIT.zip` otomatik oluşturulur. `launcher.log`, `gazebo.log`, `start_ros.log`, `mission.log`, `mission/MISSION_REPORT.json`, RGB/Depth/LiDAR kayıtları ve varsa `POSTRUN_EVALUATION.json` içerir. Başlangıçta hata olursa sadece eldeki loglar içerilir. Kaydedilen eylemler politika davranışıdır; onaylı uzman etiketi değildir.

## Dayanaklar

- SayCan: https://say-can.github.io/ (2022)
- Goal-Oriented Semantic Exploration: https://arxiv.org/abs/2007.00643 (NeurIPS 2020)
- VLMaps: https://vlmaps.github.io/ (ICRA 2023)
- VLFM: https://arxiv.org/abs/2312.03275 (ICRA 2024)
- OpenVLA: https://arxiv.org/abs/2406.09246 (2024)
- Nav2 Jazzy FollowPath: https://api.nav2.org/actions/jazzy/followpath.html

Makalelerden esinlenen hafif, uzmanlaşmış mimari; onların eğitimli ağırlıklarını veya algoritmalarını birebir çoğaltmaz.
