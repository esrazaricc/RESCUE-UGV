# R9.6 çevrimdışı konum denetimi

WSL içinde bash run96.sh çalıştırın. Gazebo, kart ve SSH gerekmez. ROS komutu gönderilmez. Çalışma kopyasında V6.2 kullanılır, kurulu R9.5 değiştirilmez. V6.2 teslimindeki üç model ve SLAM yapılandırması önceki Arzu tesliminden SHA-256 eşleşmesiyle tamamlandı. SLAM yapılandırması sadece dosya bütünlüğü kontrolüne girer.

board_inventory.json ve board_mission.json kartın 17.35 kaydından alındı. check.py yalnızca değerlendirme yapar. Varsayılan referans rescue_thermal_world_optimized_v1.sdf dosyasıdır. Başka dosya için RESCUE_WORLD_FILE değişkenini kullanın. Dosya daha sonra değiştiyse sonuç o koşuyu temsil etmeyebilir. Sabit victim_N modellerinin OBJ sınır kutusu merkezleri dünya düzleminde karşılaştırılır. Minimum toplam uzaklıkla bire bir eşleşme zorlanır. Yanlış pozitif veya kaçan hedef oranı ölçülmez. Hatalar kimliğin kanıtı değildir.

Özgün kayıt klasörü mevcutsa harita dönüşümü tekrar hesaplanır. v62/replay96.py kayıtlı hava görüntüsünü ve kamera metaverilerini kullanır. Kazazede referanslarını okumaz. Bu test kara iz takibini canlı doğrulamaz. Çıktı ZIP'i görüntü, harita ve değerlendirme verileri içerir. Navigasyon girdisi olarak kullanmayın.
