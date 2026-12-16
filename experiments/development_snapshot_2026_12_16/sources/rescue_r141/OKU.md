# R14.1 güncellemesi
Ubuntu komutu `bash baslat.sh --rescue`. Sonuçlar R141_ önekiyle yazılır. Hata halinde de ZIP içindeki error.txt dosyasına bak. Dönüşüm tamamlanınca run1/audit.json her modelin başlangıç çevresindeki dolu hücrelerini, run1/map.pgm ise izdüşümü gösterir. OBJ yüzeyleri 25 cm hücrelerle kesişim üzerinden işlenir. Sabit 2–65 cm yükseklik aralığı düz zeminli deney aracı için varsayımdır. Kapalı katıların içi doldurulmaz. Bu haritayı gerçek sürüşte kullanma. Robot konumu taşınmaz, 85 cm planlama payı korunur. `python3 regression.py` iki ayrı geçit kontrolü yapar.

# RESCUE R14 | Enkaz arama deneyi

ZIP’i ayrı bir klasöre çıkar. WSL Ubuntu varsayılan dağıtımsa Windows’ta BASLAT.cmd dosyasını aç. Alternatif olarak Ubuntu’da paketin içinden `bash baslat.sh` çalıştır. Python 3, NumPy ve SciPy gerekir. Ubuntu paketleri eksikse `sudo apt install python3-numpy python3-scipy` ile kurabilirsin. Windows başlatıcısı bu ortamda denenmedi.

## Ne görürsün?

Beş deney otomatik çalışır. A ve B aynı sahada üç farklı konumun değişimini, C yeni enkazda yedi kapalı kaynağı gösterir. Boş dünya yanlış alarmı, son deney sinyal yokluğunu sınar. Sonuçlar Windows Esra Downloads klasörüne, yoksa paket dizinine yazılır. Her çalıştırma yeni bir R14_ dizini ve ZIP üretir. R14.html sonuçtan açılır. Oynat ile güzergâhı izle. Paketteki hazır HTML tohum 42 ile üretilmiştir. summary.json karşılaştırmayı, her deneyde world_xy.json metre cinsinden tahminleri içerir. Turuncu robotu, yeşil noktalar kestirimleri gösterir.

## Düzeni değiştir

worlds/C.sdf dosyasını worlds/deney.sdf olarak kopyala. victim_ ile başlayan modelin ilk pose öğesindeki ilk iki sayıyı (x ve y, metre) değiştir. Yeni bir kaynak eklemek için modeli benzersiz adla çoğalt. debris_ kutularının konumu ve boyutları da değişebilir. Kutular döndürülmemeli, başlangıç (0,0) açık bırakılmalı. Deneyi `bash baslat.sh --world worlds/deney.sdf --seed 123` ile çalıştır. Değişiklikleri görevden önce yap. Çalışma sırasında hareket eden insan takibi yok.

## Deneyin sınırları

Robot bilinen iki boyutlu engel planında tarama duraklarını kendi seçer. Dijkstra ile ulaşılabilir rotalar arar. Ayrı sensör süreci sahne konumlarından gürültülü, periyodik, menzil ve açı içeren yapay ölçümler üretir. Konum listesi ve beklenen kişi sayısı arama algoritmasına verilmez. Algoritma frekans analizi ve farklı noktalardan tutarlı ölçümlerle aday üretir. Puanlama görevden sonra 60 cm içinde bire bir eşleme yapar. Bu eşik navigasyon izni sağlamaz. Kapsama geometriktir. INCOMPLETE_COVERAGE taramanın eksik kaldığını belirtir. Sıfır tespit, alanın boş olduğunu kanıtlamaz.

Bu model gerçek radar fiziğini, insan sınıflandırmasını, ROS algısını, SLAM hatalarını veya saha başarısını doğrulamaz. Sinyal zayıfsa, kaynaklar yakınsa veya uygun tarama konumu yoksa kişiler kaçabilir. 70 koşuyu paket klasöründe `OPENBLAS_NUM_THREADS=1 python3 benchmark.py` ile tekrarlayabilirsin. benchmark_results.json yenilenir. Rastgele yedi kişi testinde her kutuya en fazla bir kaynak yerleşir.

## İsteğe bağlı deneysel seçenekler

- `bash baslat.sh --rescue` yerel ~/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf dosyasından basitleştirilmiş bir kopya oluşturur. Özel yol için --rescue sonrasına tam yol yaz. 30 m alan, rescue_ugv, victim_ modelleri ve kutu veya yerel OBJ çarpışmaları varsayılır. İç içe modeller ve göreli pozlar tam desteklenmez. Kendi dosyanla doğrulanmadı. Rapor haritası başlangıca göre, world_xy.json dünya koordinatlarındadır.
- `bash baslat.sh --gazebo` Gazebo Harmonic ve Python gz.transport13, gz.msgs10 gerektirir. Yalıtılmış bölümde basit deney aracıyla C sahnesini dener. Burada Gazebo çalıştırılmadı. Sinyaller yine yapaydır.
- R13, Nav2, gerçek araç, STOP kilitleri ve mevcut simülasyon yönetimi bu paketin dışında kalır. Hiçbir sonuç sahada hareket veya kurtarma kararı için kullanılmamalıdır.
