# R9.5 hava taraması

Gazebo açıkken WSL'de bash run.sh çalıştırın. Üç hava görüntüsünü aynı simülasyon damgasında toplar. Yayıncıların tamamı reliable ise o kanalda reliable kullanır. Diğer durumlarda best effort seçer. Önce en fazla 8 s keşif, ardından 70 s içinde en fazla altı üçlü toplar. streams.json alınan mesajları, damgaları ve DDS kayıp bildirimlerini gösterir. Bildirim gelmemesi sıfır kayıp kanıtı değildir. CameraInfo, optik TF ve eşleşme başarısızsa konum üretmez. Kayıt bittikten sonra çıkarım yapılır. Windows Downloads altında R95_*.zip oluşur.

Kartta bash board.sh paket içindeki kayıtlı örneği işler. Yeni kayıt için bash board.sh /tam/yol/R95_... kullanın. Bu klasörde rows.json ve air_*.npz birlikte olmalı. Kamera kalibrasyonu ve TF giriş olarak kullanılır. Kazazede koordinatı okunmaz. HDC2010 varsa ortam telemetrisi olarak eklenir. Algı kararına girmez. ONNX modelleri işlemci üzerinde çalışır.

result.json içindeki queue yalnızca world koordinatlı adaylardır. Aynı üçlü içerik tekrar sayılmaz. Sarı kutular view_*.png içinde gösterilir. confirmed_people sıfırdır. Tek bakış, dünya-harita kaydı ve kişi kimliği doğrulamaz. Motor komutu gönderilmez ve STOP dosyasına dokunulmaz. ZIP görüntü ve konum verileri içerir.
