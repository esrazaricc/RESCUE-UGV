# Enkaz ortamında rota denetimi

Mevcut rescue_min V2 ve enkaz.py yanına açılır. Önce önceki oturumu kapat. WSL'de bash enkaz_map.sh plan çalıştır. Yalnız geometri için bash enkaz_map.sh audit kullan. Her iki modda da hareket kapalıdır. Bu deneyde konum ve engeller simülasyon verisinden gelir, algılama başarısı ölçülmez.

Harita doğrudan yerel SDF, çarpışma kutuları ve OBJ yüzlerinden üretilir. Orijinal dünya ve eski SLAM haritası değiştirilmez. Map eksenleri dünya ile aynıdır. Sabit map → odom başlangıç dönüşümü yalnız hareketsiz plan testi içindir. Odom başlangıcının sıfır olduğu varsayımı canlı pozla kontrol edilir.

5 cm hücreli haritada yer üstü çarpışma yüzlerinin tamamı ve kazazede geometrisi engel olarak işaretlenir. Üstten geçen yapılar ve dar geçitler fazla kısıtlayıcı görünebilir. Hareketli engeller ve zemin eğimleri modellenmez. Dört komşulu bağlantı kontrolü 1 m yol ve 1,10 + 0,25 m duruş açıklığını, hücre köşesi için ek payla sınar. 2 m çemberi birer dereceyle tarar. nearest_m_xy sırasıyla kuş uçuşu mesafe ve duruş hücresinin dünya X,Y değerleridir. Yol uzunluğu veya fiziksel erişim garantisi vermez.

Mavi nokta robot, kırmızı noktalar kazazedeler, turuncu çemberler 2 m, lacivert engeller, açık mavi rota açısından bağlantılı alan, yeşil duruş için de yeterli görünen bölge, koyu yeşil aday, gri bu testte elenen diğer hücrelerdir.

NO_REACHABLE_2M_SAMPLE çıkarsa simülasyon başlamaz. PLAN_OK yalnız plan başarısıdır. Hedefe komut gönderilmez. Canlı SLAM, motor denetimi ve gerçek varış için ayrı doğrulama gerekir.
