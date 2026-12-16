# R19 | Canlı hava adayları ve ilk ara nokta planı

Ubuntu WSL üzerinde ana Gazebo enkaz simülasyonu, hava köprüleri, SLAM, Nav2 ve güvenlik düğümleri açık, araç durmuş olmalı. R17'nin sanal kamera kopyası bu oturumun yerini tutmaz. R16 ortamındaki ROS 2 Jazzy, NumPy, SciPy, Pillow ve ONNX Runtime kullanılır. bash baslat.sh --live canlı veriyi okur. Simülatörü başlatmaz. Çalışan Supervisor durum dizinini gösteren ~/R111_STATE_DIR.txt gerekir. STOP kilidi varsa yalnızca öneri sıralaması yapılır. Yoksa Supervisor plan komutunu kullanır ve mevcut durum dizinine yeni plan kayıtları yazabilir. Sürüş veya kilit kaldırma komutu göndermez.

Ön kontrol tek ve ilerleyen /clock kaynağını ve gerekli yayıncıları arar. Yayıncı bulunması tek başına veri geçerliliğini kanıtlamaz. Hava RGB, derinlik ve termal görüntüleri eşzamanlı yakalanır. Arzu V6.2 hava modelleri yeni bir aday listesi üretir. Kimlikler yalnız oturum içinde geçerlidir. Sahne değiştiğinde eski hedef listesi yüklenmez. Derinlik ve SLAM üzerinden tahmini dönüşüm hesaplanır. Bu yöntem önceki sahnenin sabit koordinatlarını canlı hedef olarak kullanmaz.

Bilinen serbest hücrelerdeki erişilebilir öneriler maliyet, yeni görülebilecek sınır hücreleri, mesafe ve üç görüş ışını ile karşılaştırılır. Işın ağırlıkları deneyseldir. Bilinmeyen veya kısmen engelli ışınlarda FRONTIER_ONLY haritayı genişletmeye yönelik plan önerisidir. CLEAR_2D görüşü üç boyutta doğrulamaz. Kısa ara noktanın rota yönü hedefe bakmayabilir. PLAN_ONLY_PASSED yalnızca ilk ara nokta planının kabulüdür. İnsan kimliği, harita dönüşümü, görev bitişi ve hareket yetkisi doğrulanmaz.

Bu paket R18'in çevrimdışı STOP sınıflandırıcısını canlı komut zincirine bağlamaz. Mevcut Supervisor kontrolleri korunur. R18 aynı veride bir koşullu komutu erken STOP saydı. Kart testi ayrı yapılmalıdır.

bash baslat.sh --check yalnızca paket içindeki eski harita ve kayıtlı hava adaylarıyla geometriyi sınar. Canlı çalışmada eksik veri yerine arşiv kullanılmaz. Downloads/R19_*.zip içindeki console.log ve üretilen preflight.json, review.json, rank.json ile varsa passed.json incelenebilir.
