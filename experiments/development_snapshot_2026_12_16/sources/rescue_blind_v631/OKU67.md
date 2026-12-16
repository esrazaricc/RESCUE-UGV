# V6.7 • Tek gözlem etabı

Yalnızca aynı Gazebo simülasyonunda V6.3.1 dizinine açın. Gazebo ya da SLAM yeniden başlatıldıysa eski görevle devam etmeyin. Başka bir kontrolcü veya teleop çalıştırmayın.

- bash view67.sh ile yalnızca plan kontrol edilir.
- bash view67.sh --execute-sim ile canlı kontroller tekrarlanır ve en fazla bir kısa hareket başlatılır. Plan öncesinde aday görülürse hareket yapılmaz. Hareket sırasında yeni doğrulanmış gözlem gelirse Supervisor iptal isteği alır. Yeni bir etap otomatik başlatılmaz.
- Önceki V6.3.1 çalışması (v631_20261214_232013), son MULTI65 klasörü ve .rescue_nav_tasks kayıtları gerekir. Görev hedefi görüntülerden türetilir. V6.6 plan koordinatları sabit girilmez. Birden fazla eski yer izi bu sürümde desteklenmez.
- Kilitli harita ve canlı harita aynı olmalıdır. Yeni planı Supervisor üretir. recovery67.py kontrol edilen seçeneği navigation.lock altında önceki görevdeki recovery listesine ekler. Önceki rapor stop_before.json olarak saklanır. Supervisor validate_restart kontrolü ve start sırasındaki Nav2 kontrolleri korunur. Kilit dosyası kullanıcı tarafından silinmez. Normal başarı durumunda Supervisor kendi kilidini kaldırır.
- VIEW_STOPPED sonrasında yeni görüntülerin ayrıntıları tracks.jsonl dosyasındadır. Tekrarlanan görüntüler bağımsız kanıt sayılmaz. CHECK_STOP durumunda eski komutu tekrarlamayın. Manuel iptal için ayrı bir terminalde cd ~/rescue_blind_v631 ardından python3 nav/supervisor_nav/supervisor_nav.py cancel GOREV_ID çalıştırın. GOREV_ID olarak start satırındaki task değerini kullanın. İptal isteğinden sonra duruşun doğrulandığını kontrol edin.
- Simülasyon dışında kullanmayın. Bu bir gözlem denemesidir. Yakın varış, kimlik doğrulama ve kalan adaylara geçiş yapılmaz.

Çevrimdışı test için V64_TEST_PATH, MULTI_TEST_PATH ve VIEW_TEST_PATH değişkenlerine sırasıyla supervisor dizinini içeren V6.3.1 kanıtı, MULTI65 ve V66 kanıt dizinlerini verip python3 -m unittest -v test_view67 çalıştırın.
