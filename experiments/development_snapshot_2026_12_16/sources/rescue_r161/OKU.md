# RESCUE R16.1 | Yalnızca mevcut Gazebo oturumu

Ubuntu'da mevcut ~/rescue_r13 kurulumu ve R13.5 ile R16'nın çalıştığı aynı oturum gerekir. Sadece simülasyonda, fiziksel araç bağlantısı olmadan kullan. Düz baslat.sh veya --check yalnızca arşivi karşılaştırır.

--execute-sim mevcut kilidin blind-0f086e6a20f9 olduğunu ve kayıtlı duruş kanıtının değişmediğini kontrol eder. Geçici R13 kopyasında yalnızca R16'da onaylanan ara nokta ve rota teğeti için Supervisor replan-stopped çalışır. Bu işlem mevcut simülasyon görevinin kurtarma kaydını ve kabul halinde duruş anlık görüntüsünü günceller. Önceki kayıtlar çıktı dizininde yedeklenir. R111 eski kilidi silinmez. Önceki kayıt değişirse paket tekrar çalışmayı reddeder.

Rota canlı olarak yeniden kabul edilir, duruş, kamera ve Supervisor kontrolleri geçerse --resume-from ile en fazla bir kısa aşama yürütülür. Supervisor kilidi kendi görev akışında yönetir. Hava konumları R16'da kayıtlı tahmini ipuçlarıdır. Hareketli sahne veya konumları değiştirilen kazazedeler için kullanma. Bu işlem kazazedeye son yaklaşma veya varış doğrulaması değildir.

HOLD veya hata halinde kilitleri elle değiştirme. Downloads altındaki R161_ ZIP ve console.log son durumu içerir. Gazebo'yu yeniden başlatmak bu tek oturumluk paketi geçersiz kılar.
