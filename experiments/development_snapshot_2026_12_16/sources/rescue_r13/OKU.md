# RESCUE R13 • Gazebo araştırma paketi

Bu paketin canlı modu Esra'nın 15 Aralık R111 Gazebo oturumuna bağlıdır. Önceki çalışma dizinini değiştirmez. ROS 2 Jazzy, Gazebo, mevcut Nav2, watchdog ve Python bağımlılıkları kurulu olmalı. Yeni oturumda eski hedefleri yürütmez.

## Başlangıç

Ubuntu'da bu klasörde `bash kontrol.sh` çalıştır. Yedi R13 testi ve altı Supervisor testi, diskteki duruş kaydı ve ardından sadece canlı rota planlaması çalışır. STOP dosyası silinmez. Planlama da yeni bir görev raporu yazabilir. Her denetim için Downloads klasöründe R13_*.zip oluşur. En yeni canlı kanıtı ve denetim arşivini sakla. Ekranda SHADOW_ONLY görünen öneriler kilitliyken sürüş hedefi değildir.

- `bash run.sh --offline` paketteki R12 haritasını kullanır. ROS gerektirmez. Python, NumPy ve SciPy kullanır.
- `bash run.sh --audit` yerel kilidin görev kaydını, duruşunu, SHA256 değerini ve kayıtlı alternatifi okur. Canlı ROS çalıştırmaz.
- `bash run.sh --plan --resume-from blind-c826c5a0dca7` kilitteki göreve ait ilk onaylı alternatifi kontrol eder. Yalnız bu oturumdaki kimlik için kullan. Başka bir kilit çıkarsa dur ve o görevi incele.
- `bash run.sh --plan` kilitsiz durumda global gözlem planından kısa bir rota kontrol eder. Varsayılan çalışma denetimdir.
- Sadece Gazebo'da, mevcut plan ve oturum doğrulandıktan sonra hareket seçeneği `--execute-sim` ile açıkça seçilir. Kilitli devam için aynı `--resume-from` zorunlu ve sınır tek etaptır. Kilitsiz durumda `--steps 1` varsayılandır, en çok 3 etap vardır. Hiçbir kilit otomatik aşılmaz. Kimlik, poz, TF, sensör, rota veya harita hatalarında hareketi tekrarlama.
- `bash air/R12_MAP.sh` ayrı bir hava kaydı alır. Mevcut görev girdisini otomatik değiştirmez. Yeni bir simülasyon için yeni kayıt ve dünya-harita doğrulaması gerekir.

## Kapsam

stack/nav/guidance13.py, katı açıklık filtresiyle bilinen hücrelerde sekiz komşulu Dijkstra grafı kurar. Görünür bilinmeyen hücreleri 360 ışınla tahmin eder. Uzak gözlem noktası puanında hava adayına mesafe, ağırlıklı yol maliyeti ve öngörülen yeni görüş alanı kullanılır. Yerel etapta bu görüş noktasına graf mesafesini azaltan 0,70–1,40 m adaylar değerlendirilir. Kazazedeye kuş uçuşu mesafesi geçici olarak artabilir. Uygun aday yoksa sıradaki hedef denenir. Ziyaret hafızası aynı çağrı içindedir. Gerçek geçişi yalnız Nav2 ve Supervisor değerlendirebilir.

R12 harita ipuçları sabittir. Yarıçaplar kalibre edilmiş güven garantisi değildir. Öneri ve Nav2 plan çizgilerinde tüm ipuçları için 1,80 m + bildirilen yarıçap + 0,25 m koruma uygulanır. A003 için 3,888 m. Bu kural gerçek izleme hatasını garanti etmez. Kayıtlı alternatif başka bir yöne gidebilir. STOP sonrası yalnız Supervisor'ın önceden kaydettiği alternatifin aynı poz ve yönle sınanmasına izin verilir. Yön düzeltmesi sadece yeni keşif planlarında çalışır. 15 cm ve 0,25 rad son toleransları korunmuştur.

R13, R111 akışı ve V6.3.1 tabanındaki kara modeli ile R9.6 hava araçlarını içerir. VLA modeli eğitimi, gerçek donanım kontrolü, bağımsız dünya dönüşümü doğrulaması, otomatik hassas varış ve tüm kazazedelerin bulunduğunu kanıtlama kapsam dışıdır. Görsel adayda inceleme için durabilir. STAGE_VERIFIED bir ara etabı gösterir. Ana giriş run.sh'dir. stack içindeki eski betikler referans içindir.

## Tasarım kaynakları

Bu projelerin fikirlerinden yararlanıldı. Harici projelerin tamamı veya ağırlıkları eklenmedi.

- https://www.cmu-exploration.com/tare-planner
- https://github.com/robo-friends/m-explore-ros2
- https://arxiv.org/abs/2207.04914
- https://robotics.jpl.nasa.gov/what-we-do/research-tasks/nebula-autonomy/
- https://arxiv.org/abs/2510.20818
