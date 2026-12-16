# RESCUE V6.3.1 | Gazebo, ROS 2 Jazzy
Arzu V6.1 kara algısı, Sahra Supervisor tabanlı navigasyon ve Sevde oturumu. V6.2 ile aynı ROS_DOMAIN_ID, canlı SLAM, Nav2, watchdog ve Collision Monitor gerektirir. Önceki klasörü değiştirmez. Kilit dizini ortaktır. Aynı anda başka görev başlatmayın.

## Mevcut oturum
    old="$HOME/rescue_blind_v62/runs/v62_20261214_230415"
    /usr/bin/python3 audit63.py "$old" "$HOME/V62_KANIT_$(date +%s).zip"
    bash run.sh --history "$old"

Bu komutlar hareket başlatmaz. --history son koşunun doğrulanmış duruşlarını okur. Simülasyon yeniden başladıysa veya harita değiştiyse eski geçmişi kullanmayın. Aynı zaman çizelgesi ve yakın son konum kontrolleri oturum kimliğini tek başına doğrulamaz. Yeni, kilitsiz oturum için bash run.sh yeterlidir. PLAN_ONLY_PASSED yalnız plan kabulüdür. Simülasyonda hareket için aynı komuta --execute-sim eklenir. Her başlatmada yeniden planlama yapılır. --steps 1..6 (varsayılan 1), --tf-retries 0 veya 1 (varsayılan 0). STOP kilidi elle silinmez. Yalnızca doğrulanmış alternatif için --resume-from görev kimliği kullanılır. Kilitli hedefin yönelimi değiştirilmez.

## Kararlar
En çok 240 kısa hedef örneklenir. SLAM, bilinen gövde alanı, 25 cm duruş marjı, görünür yeni bilinmeyen hücreler ve global costmap üzerinden istenen uç noktada 1,30 m açıklık kontrol edilir. İlk süzgeç düz hatları değerlendirir, dolambaçlı bir geçişi atlayabilir. En çok 8 farklı konum sıralanır, ilk 6 denenir. Sahra'nın Nav2 kontrolü gerçek son noktayı da inceler. Yönelim uyuşmazlığında kilitsiz hedef bir kez Nav2 teğetiyle yeniden planlanır. Rota 1,8 m, TF sınırı 15 cm, rota sapması 25 cm. Kısa hedef üretilemezse NO_ACCEPTED_SHORT_PLAN alanın boş olduğunu göstermez. COVERAGE bilinen hücrelerin anlık alanıdır, görüş kapsaması değildir. Kayıtlar runs/v63_* altındadır. Hassas yaklaşma ve Gemstone kararı dahil değildir.

## Kayıt analizi
audit63.py zamanlı NPZ kayıtlarında her sensörün ardışık bayt eşitliğini ve benzersiz üçlüleri sayar. En yakın odometri örneği en çok 50 ms uzaktaysa ardışık konum farkı 2 mm veya dönüş 0,005 radyanı geçtiğinde moving sınıfı kullanılır. still ve moving yaklaşık sınıflardır. warm12_frames 300–318 K aralığında en az 12 piksel bulunan karelerdir, insan tespiti değildir. Kanıt arşivine en çok 13 örnek üçlü, görev kayıtları ve haritalar girer. Görüntüler örneklemdir.

## Çevrimdışı sınama
python3 -m unittest test62 test63 (11 geçti), nav/supervisor_nav içinde python3 -m unittest test_supervisor_nav (6 geçti), python3 -m pytest test_perception.py (67 geçti, 2 atlandı). Dört eski SLAM kaydında Nav2 costmap olmadan aday üretildi. Sentetik costmap engel ve bilinmeyen hücre testleri yapıldı. Canlı V6.3 testi bekleniyor.

## V6.3.1
Aynı Gazebo oturumunda bash kontrol631.sh ile önce kayıtlı V6.2 map3 ve V6.3 cost0 üzerinden yaklaşık tekrar, ardından canlı plan kontrolü yapılır. Bu iki arşiv farklı anlara aittir. Canlı sınama güncel veriyi kullanır. Bu komut sürüş komutu vermez. Eski oturum kapatıldıysa geçmişi aktarmayın. Yeni oturumda bash run.sh ile sıfırdan plan kontrolü yapın.

Doğrudan kazanç veren hedef yoksa TRANSIT devreye girer. SLAM üzerinde daha ilerideki gözlem noktalarına olan yaklaşık yol mesafesi en az 20 cm azalan ara duruşlar aranır. Uzak noktalar yalnızca sıralama içindir. Adayın daha önceki duruşlara yakınlığı için ara geçişte 45 cm, normal keşifte 65 cm dışlama kullanılır. Bunlar ziyaret belleği parametreleridir. Engel açıklığı, STOP ve TF kontrolleri aynıdır. TRANSIT sırasında eligible ve selected doğrudan keşif adaylarını, transition_count ara hedefleri sayar. Yeni üç test test631.py içindedir. V6.3.1 canlı testi bekleniyor.
