# Supervisor navigasyon arayüzü · test raporu

| Test | Ortam | Sonuç |
|---|---|---|
| Görev girdi doğrulaması ve duruş bandı | Çevrimdışı | Geçti |
| İptal isteğinin ilk zamanının korunması | Çevrimdışı | Geçti |
| Nav2 abort, doğrulanmış duruş, yeni plan ve yeni görevin tamamlanması | Sahte Nav2 bağımlılığıyla arayüz testi | Geçti |
| Duruş doğrulanamadığında alternatif planlama engeli | Sahte Nav2 bağımlılığıyla arayüz testi | Geçti |
| Kazazede kanıtının görev/kimlik eşleşmesi, iki ayrı zaman ve tazelik | Çevrimdışı | Geçti |
| İlk rota, kontrollü iptal ve duruş, iptal sonrası rota planlama | Önceki V71 canlı Gazebo koşusu | İlk etap 2,112 m odometri ve 0,138 m varış hatası. İptal denemesi 0,357 m. İptal sonrası plan geçti. |
| Yeni arayüzle alternatif rotanın canlı tamamlanması | Gazebo | Bekliyor |
| Canlı Nav2 arızası, otomatik toparlanma ve yeni telemetri | Gazebo | Bekliyor |
| Kazazede algılama kanıtıyla canlı gözlem durağı doğrulaması | Gazebo | Bekliyor |
| Sevde'nin koşan sürümüyle yapılandırma eşleşmesi | İkinci makine | Bekliyor |

`OPENBLAS_NUM_THREADS=1 python -m unittest -v test_supervisor_nav`

Canlı kapanış testi için simülasyonda açık ve doğrulanabilir bir duruş bölgesiyle başlayın. Yeni arayüzle bir rota başlatıp Supervisor'dan iptal isteyin. `STOPPED_ALTERNATIVE_PLANNED` gelirse çıktının duruş snapshot'ı ve alternatif hedefiyle yeni bir görev başlatın. Geçme koşulları terminal başarı, bağımsız duruş doğrulaması ve hedef konum/yönelim toleranslarıdır. Ayrıca elle iptal vermeden Nav2'nin abort döndürdüğü kontrollü bir simülasyon koşusu çalıştırın ve aynı toparlanma durumlarını kaydedin. Ayrı olarak iptal süresi, iki minimum açıklık metriği ve rota izini karşılaştırın.

Mevcut navigasyon regresyon paketi ayrıca çalıştırıldı. 153 test keşfedildi, 128 test geçti ve gerçek arşiv gerektiren 25 test atlandı.
