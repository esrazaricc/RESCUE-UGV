# V6.4 • Yeniden gözlem planı
RESCUE_BLIND_V631 kurulu dizinine çıkarın. Aynı Gazebo oturumunda bash view64.sh çalıştırın. Önceki betikleri değiştirmez. Sürüş komutu kabul etmez. Supervisor yalnız plan denetimi yapar, mevcut STOP kilidi ve kayıtlı alternatif değişmez.

V631 koşusu v631_20261214_232013 ve kilitli son görev birlikte denetlenir. Eski iki sensör gözleminin odometri merkezlerinden bir arama yönü hesaplanır. Bu geçmiş ipucu yeni gözlem, gerçek kişi doğrulaması veya güvenilir navigasyon hedefi değildir. Gerçek kazazede koordinatı okunmaz. Geçmiş belirsizlik değeri ek görüş payı sağlar, güncel konum garantisi vermez. Eski ve canlı poz ve saat kontrolleri tek başına aynı oturumu kesin kanıtlamaz. Simülasyon yeniden başlatıldıysa bu betiği kullanmayın.

VIEW_PLAN_ONLY_PASSED, yalnızca yeniden gözlem için aday durağın plan kontrolünden geçtiği anlamına gelir. Engel nedeniyle görüş yine kapanabilir. VERIFY_REQUIRED yeni sensör kanıtı incelemesi gerektirir. NO_VIEW_PLAN durumunda plan kabul edilmemiştir. Her durumda sonraki hareket ayrı değerlendirilmelidir. İlk kontrol ortama göre birkaç dakika sürebilir. V64_view64_*.zip Downloads dizinine yazılır. Gazebo GUI açık kalabilir.

Çevrimdışı denetim için paket kurulduktan sonra aynı STOP kaydı korunuyorken python3 -m unittest test_view64 komutu kullanılır. Testteki cost3.npz sürüş öncesi haritadır. Canlı kontrol güncel maliyet haritasını kullanır.
