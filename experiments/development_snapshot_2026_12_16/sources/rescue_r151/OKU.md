# RESCUE R151 | Çevrimdışı hava ve kara deneyi

Ubuntu WSL içinden paket dizininde `bash baslat.sh --rescue` çalıştır. Python 3, NumPy ve SciPy gerekir. Komut, ~/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf dosyasını ve yerel OBJ çarpışma dosyalarını okur. Alternatif yol için --rescue sonrasına tam yolu yaz. SDF'yi kaydetmeden Gazebo'da yapılan sürüklemeler okunmaz. Dönüştürme başarısızsa eski sahneye otomatik dönmez.

`bash baslat.sh` tek başına veya BASLAT.cmd ile açıldığında paketteki R141_6d6yqeae geometrisi ve R9.6 gövde merkezlerinden üretilmiş saha.sdf kopyası kullanılır. Windows başlatıcısı WSL gerektirir ve burada denenmedi. `bash baslat.sh --test` aynı haritada taşınmış üç kaynak, yedi kapalı kaynaklı ayrı enkaz, boş harita ve sessiz kaynak kontrollerini de ekler. --seed 17 ile gürültü değiştirilebilir. --no-open raporu otomatik açmayı kapatır.

## Çıktılar

Esra'nın Windows Downloads klasörüne, yoksa paket dizinine yeni bir R151_ klasörü ve ZIP kaydedilir. R151.html içinde Kara sonu ve Birleşik düğmelerini karşılaştır. summary.json son eşleştirme sonuçlarını, run1/world_xy.json dünya tahminlerini, report.json rota ve ölçümleri içerir. Hata halinde error.txt dosyasına bak. Bir kaynağın görüldüğü tarama sayısı kişi kimliğini doğrulamaz. Konumlar simülasyon dünya eksenlerinde metredir, Nav2 hedefi olarak kullanılmamalıdır.

## Yöntem ve sınırlar

R14.1 kara planlayıcısı 0,85 m payı korur. Ek sanal sensör 3 m yükseklikte en fazla 2,5 m aralıklı satırları tarar. İki yolun kayıtları ardışık tutulur. İlk hava noktası ayrı bir platforma aittir. Yatay mesafe 7 m altındaki eğik menzil ölçümlerinden ve bilinen yükseklikten türetilir. Engeller 1,5 m yüksekliğinde kutularla temsil edilir. Hava taraması kusursuz konum bilgisi, düz zemin ve üstte açık alan varsayar. Uçuş dinamiği, batarya, engelden kaçınma veya gerçek radar fiziği içermez. Sinyal modeli yapay periyodik kaynaklar kullanır. Sensör simülatörü SDF konumlarını bilir. Arama algoritması hedef listesini veya sayısını almaz. En az üç tarama, 1,4 m taban mesafesi ve konumsal kümeler kullanılır. Görev sonrası değerlendirmede 60 cm içinde bire bir eşleştirme yapılır. Yakın kaynaklar birleşebilir. Kapsama, 1 m ızgarada 5,5 m içindeki üç geometrik gözlemin oranıdır. Sinyalin geçtiğini kanıtlamaz.

Yeni dünya aktarımı R14.1 için desteklenen 30 m sahne, rescue_ugv modeli, victim_ adları, yerel OBJ ve kutu çarpışmaları varsayar. Çok farklı dünya yapıları, kapalı başlangıç ve erişilemez haritalar hata verebilir. Yedi kaynak testi ayrı yedi.sdf dosyasını kullanır. R13, canlı Gazebo, ROS, V6.2 görüntü takibi, Gemstone ve motor komutları devreye alınmaz. Sensör donanımı gerektiren saha tespitinin yerini tutmaz.

## R15.1 referans kontrolü

--rescue modunda tek görsel OBJ dosyasındaki yerel sınırlayıcı kutu merkezi model, link ve visual dönüşümleriyle dünyaya taşınır. Eksik veya belirsiz geometri hata verir. run1/centers.json sahne ve model özetlerini içerir. R96_REFERENCE_HASH_MATCH yalnız aynı dosyalar için doğru olur. Taşınmış modeller farklı özet üretebilir. reference.json yalnız karşılaştırma içindir. Test 2–4 sabit örneklerdir, test 5 ilk dünyanın sessiz kopyasıdır. Paketteki HTML tarihsel merkezlerle çevrimdışı örnektir. Küçük hata, bilinen bir noktada üretilen sentetik sinyalin geri kazanımını ölçer.
