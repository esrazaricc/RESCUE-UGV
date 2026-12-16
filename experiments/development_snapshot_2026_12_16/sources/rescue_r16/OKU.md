# RESCUE R16 | Canlı hava verisinden ilk ara nokta planı

Gazebo, ROS 2 Jazzy, /clock, hava kameraları, /map, map → rescue_ugv/chassis TF, Nav2 ve mevcut güvenlik düğümleri çalışırken, robot durmuş halde Ubuntu içinde `bash baslat.sh` çalıştır. R15.2 ile aynı ONNX ortamları kullanılır. ~/R111_STATE_DIR.txt mevcut Supervisor çalışma dizinini göstermelidir. Başlatıcı simülatörü yeniden başlatmaz ve STOP kilidini kaldırmaz. Supervisor bu klasöre yeni plan kayıtları ekler.

R16 canlı görüntüleri toplar, V6.2 ile hava adaylarını çıkarır, son kalibre edilmiş derinlik görüntüsü ile SLAM haritasının engellerini eşleştirir. Aday konumları world çerçevesinden map çerçevesine tahmini olarak çevrilir. Bilinmeyen hücreler ve harita dışındaki adaylar yalnızca yön bilgisi sağlar. Arama, mevcut haritanın bilinen bölümünde kısa ara noktalar önerir. Supervisor Nav2 üzerinde ilk kabul edilebilir planı arar. Hareket veya görev devamı komutu göndermez. PLAN_ONLY_PASSED bir ara nokta için plan kabulüdür. Kazazede doğrulaması, tüm rotanın geçilebilirliği veya varış anlamına gelmez.

Gazebo Python bağlayıcıları mevcutsa dynamic_pose/info ile aynı zaman damgasındaki TF üzerinden robot poz farkı ölçülür. Gazebo model orijini ile chassis aynı kabul edilir. Bu tek ölçüm tüm haritayı doğrulamaz. Kontrol başarısızsa POSE_CHECK_UNAVAILABLE kaydedilir. Karşılaştırma hedef seçimini değiştirmez. Başlangıç ve bitişte STOP kilidi içeriği karşılaştırılır. Dönüşüm kesin kabul edilmez, hareket yetkisi sürekli kapalıdır.

Downloads içindeki R16_ ZIP arşivinde console.log, inventory.json, registration.json, review.json, rank.json ve üretilmişse pose_check.json ile passed.json bulunur. Hangi aşamada durduğuna bağlı olarak bazı dosyalar oluşmayabilir. Başarısızlıkta canlı sonuçlar yerine eski kayıt kullanılmaz.

`bash baslat.sh --check` yalnızca arşivli R13.2 verisinde kayıtlı aday listesini, hava derinliğini ve haritayı kullanır. ROS veya ONNX çağırmaz. Bu testte A003 yönünde dört seçenek beklenir. Canlı koşuda yeni sahneye göre farklı sonuç normaldir.
