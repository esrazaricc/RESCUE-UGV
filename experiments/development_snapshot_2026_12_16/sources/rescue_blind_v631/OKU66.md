# V6.6 • Gazebo gözlem planı

V6.3.1 dizinine açın ve aynı Gazebo oturumunda bash view66.sh çalıştırın. Eski hareketi yeniden başlatmayın. Gazebo veya SLAM yeniden başladıysa bu oturuma ait eski kayıtlarla devam etmeyin.

Girdi olarak son rescue_multi65/MULTI65_... dizini ve v631_20261214_232013 kaydı kullanılır. Kod kişi sayısı veya hedef koordinatı almaz. Kilitli duruşla ilişkili tek bir eski yer izi ve tek anlamlı hava eşleşmesi gerektirir. Adayların geri kalanını review.json içinde tutar. Eski yer izini güncel dönüşümle tekrar hesapladığı için ilk raporla birkaç cm fark olabilir. İki tahmini kapsayan yarıçap gözlem yönünü sınırlar. Bu bir konum doğrulaması değildir.

VIEW_PLAN_ONLY_PASSED kısa bakış planı kabul edildi anlamına gelir. VERIFY_REQUIRED yeni görüntüde inceleme gerektirir. NO_VIEW_PLAN durumunda plan bulunamadı. Bu sürüm hareket komutu göndermez, ziyaret kaydetmez ve diğer adaylara otomatik geçmez. Çıktı Downloads/V66_view66_*.zip içinde. Canlı ROS testi kullanıcı ortamında yapılmalıdır.

Kayıtlarla çevrimdışı test için V64_TEST_PATH değerini supervisor alt dizinini içeren V631 kanıt dizinine, MULTI_TEST_PATH değerini MULTI65 kanıt dizinine ayarlayıp python3 -m unittest -v test_view66 çalıştırın.
