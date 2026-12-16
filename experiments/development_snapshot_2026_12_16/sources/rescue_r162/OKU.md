# R16.2 | A003 yönünde kamera gözlemi

Yalnızca R161_Ce5Z1BUH koşusunun açık kaldığı aynı Gazebo simülasyonu ve değişmemiş dünya içindir. Fiziksel araca bağlı ortamda kullanma. ~/rescue_r13 kurulumu gereklidir. Başlatıcı geçici bir kopya üzerinde çalışır. R16'nın hava koordinatları yalnızca tahmini yöndür. Bağımsız konum doğrulaması yoktur.

`bash baslat.sh --check` arşivdeki son SLAM haritasında iki aşamayı örnekler. ROS ve Nav2 kullanmaz.
`bash baslat.sh --execute-sim` Gazebo'da en fazla iki kısa sürüş başlatabilir. İlk nokta dönüşe yer açmak için hedeften uzaklaşabilir. İkinci nokta yeni haritaya göre hesaplanır. İkinci rotanın istenen ve planlanan son yönleri A003 tahminine en fazla 14 derece sapmalıdır. Bu ölçüt gerçek duruş açısını veya görüş hattını garanti etmez. Yön ve gözlem sayısı sonda ayrıca kaydedilir. Görüntüde aday çıkması doğrulama anlamına gelmez. Algı, rota reddi veya STOP koşulu görevi erken sonlandırabilir.

Deneme yeniden başlatma kilidi içerir. Supervisor duruş kilitlerini silme. Yeni oturumda veya hareketten sonra aynı paketi tekrar çalıştırma. Kanıt Windows Downloads klasöründeki R162_ ZIP içindedir.
