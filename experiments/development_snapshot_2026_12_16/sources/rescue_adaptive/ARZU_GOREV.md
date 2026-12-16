# Arzu için V6.1 doğrulama görevi

V6_TEST_ARRIVAL.json içindeki 22 bağımsız duruşun 9'u hedef bantta. Sekizinde IN_BAND_UNCERTAIN, birinde NOT_IN_BAND_OR_INSUFFICIENT kaydı var. Bant dışı 13 duruşta hatalı onay yok. Kalibrasyon kümesindeki 9 pozitifin 4'üne onay verilmiş. Bu ölçüm, insan tespit başarısından farklıdır.

1. Yeni kalibrasyon kayıtlarında oturan, yan yatan ve baş tarafından gözlenen kişileri ayrı incele. 1,8 ve 2,0 m sınırlarının iki yanını ve 1,9 m merkezini örnekle. Aynı sahnenin komşu karelerini eğitim ve teste dağıtma. Eski bağımsız testi ayar seçmekte kullanma.
2. Her poz için örnek sayısı, mesafe yanlılığı, mutlak hata medyanı ve p90, sigma ve aralık kapsamasını ver. 1,8–2,0 m bandına medyan ± 1,96 sigma tamamen sığacaksa ideal merkezde bile sigma en fazla 0,05102 m olabilir. Oturanlarda gözlenen 0,065 m bu sınırın üzerinde. Belirsizliği yapay olarak küçültme. Yeni veriyle modeli ve kalibrasyonu denetle.
3. Köpek, sıcak su kabı, radyatör, manken ve boş enkazda yanlış alarm sayısını ayrı raporla. Sadece RGB, RGB + termal ve RGB + termal + derinlik sonuçlarını aynı örneklerde karşılaştır. YOLO güven eşiği için doğrulama kümesinde precision, recall ve F1 eğrisini paylaş. Konum belirsizliği ve YOLO güveni ayrı metriklerdir.
4. Yeni bir bağımsız test grubunda V6 ve V6.1 için TP, FP, FN, TN, belirsiz sayısı ve hareket sırasında yanlış onayı karşılaştır. Pozitif tahmin yoksa precision tanımsızdır. Ayrıca sabit gövde tahmini ile poz türüne göre uyarlanan tahmini karşılaştır. Mevcut hareket güvenliğini değiştirme.

Teslim dosyaları: eşik seçimi CSV, V6/V6.1 karşılaştırma raporu, sürümlenmiş config, testler ve örnek JSON çıktıları. Gazebo kayıtları simülasyon verisidir. Gerçek donanım doğrulaması ayrıca yapılır.
