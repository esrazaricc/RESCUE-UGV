# R17.2 | A003 görüş karşılaştırması

WSL'de bash baslat.sh önce R171_HHDkhV7N içindeki 0,6 s yan ve dar açı karelerini tekrar işler. İki kayıt aynı konumdadır. 40° için yalnızca deneysel derinlik görüş açısı değiştirilir. YOLO ve füzyon eşikleri aynıdır. Bu optik için model kalibre edilmemiştir. replay.json iki sonucu ayrı tutar. Yalnızca bu testi yapmak için bash baslat.sh --replay yeterlidir.

Sonra aynı R17.1 dünya dosyasının SHA-256 değerini denetler ve ayrı Gazebo kopyasında, ROS domain 67 ve özel GZ_PARTITION ile çalışır. Üçlü sensörler 80° yatay açıda sabittir. A003 ipucuna bakarak önceki yan konumu, sola ve sağa 40 ve 80 cm kaydırılmış sanal kameraları karşılaştırır. Haritadaki bilinmeyen hücreler görüşü engelleyebilir. Konumlar Nav2 hedefi değildir. Robot sürülmez, STOP kaydına erişilmez. Kamera görüşü veya kare sayısı kazazede sayısı anlamına gelmez. Mevcut A003 ipucu ve kayıtlı harita tek dünyaya aittir.

ROS 2 Jazzy, Gazebo Harmonic, ros_gz_bridge, SciPy ve R17.1 ONNX/Pillow ortamını kullanır. Çıktı Downloads/R172_*.zip. report.json içindeki THERMAL_DEPTH_ONLY termal bölgenin derinlik testini geçtiğini, CANDIDATE_ONLY üç kanalda destek olduğunu belirtir. Hiçbiri kimlik doğrulamaz. views.png satırları look.json sırasındadır. stop_audit.json ve stop_audit.py önceki STOP denetimidir, deneyden bağımsızdır.
