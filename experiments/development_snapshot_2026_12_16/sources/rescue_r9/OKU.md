# RESCUE R9 • Çevrimdışı karar deneyi
Bu paket robotu sürmez ve ROS'a bağlanmaz. Güvenlik kilidine müdahale etmez. Eylemler yalnızca model önerisidir. Gerçek kullanım için uygun değildir.

## Çalıştırma
Paket dizininde bash run.sh ile mevcut iki ONNX dosyasını test edin. Alternatif olarak NumPy ve ONNX Runtime 1.20.1 bulunan ortamda python3 test.py çalışır. Sonuç R9_RESULT.json dosyasına yazılır. İlk çalışmanın çıktısı reference.json içinde. İsteğe bağlı yeniden eğitim için ayrıca scikit-learn 1.8.0 ve onnx 1.17.0 bulunan ayrı bir kopyada python3 train.py ve ardından python3 test.py kullanın. Eğitim head.onnx ve mean.npy dosyalarını yeniler.

## Yöntem
V7 ONNX modelinin kara görüntüsü kodlayıcısı donduruldu. vision.onnx RGB, derinlik ve termal veriyi işler. common.py eğitim ortalamasıyla merkezlenmiş görsel özellikleri, Türkçe karakter dizilerini ve varsa bir önceki gerçekleşmiş eylemi birleştirir. head.onnx sınıf ağırlıklı lojistik regresyondur. Görev geçmişi kayıtlardan gelir, model kendi hatalarıyla ardışık görev yürütmedi. R9, V7'nin tüm ağının yeniden eğitimi değildir. Sensörler için koordinat veya kazazede etiketi girdi olarak kullanılmaz. HDC2010, hava görüntüsü, LiDAR ve bağımsız engel doğrulaması bu deneyde yok.

## Veri kapsamı
Sahra V8_11 içindeki 118 satırdan eksik kamera kanalı olan 4 satır çıkarıldı. Kalan 82 eğitim, 15 doğrulama, 17 test satırı özgün bölümlerini korudu. 82 özgün eğitim örneğinin yalnızca biri STOP. 36 elle yazılmış yeni komut üçer eğitim karesiyle eşleştirildi. 108 ek eşleşme yeni saha kaydı değildir. Sevde'nin eşzamanlı 37 STOP satırı yalnızca incelemede kullanıldı. Kısmi 13 kayıt ile zaman farkı olan 7 kayıt alınmadı. Aynı sahne ve daha önce incelenen komutlar nedeniyle bu sonuçlar bağımsız saha başarı oranı değildir. Eğitimle diğer bölümler arasında özdeş birleşik kamera girdisi bulunmadı. V7'nin ön eğitim örtüşmesi bilinmiyor.

## Bulgular ve sınırlar
Gemstone'da V7 ve STOP_CONTRAST için 57'şer satır var. card.jsonl ham kart kaydı. R9 aynı komutları yerel bilgisayarda ilgili sensör karelerine uyguladı. R9'un özellik çıkarımı önceki modellerden farklı. Eşit görüntü ve komut eşleşmelerinde yalnızca komut duyarlılığı incelenir. Özgün olmayan çiftler görev doğruluğu ölçmez.

R9, 17 test satırında geçmişle 17, geçmiş olmadan 12 doğru öneri verdi. Geçmiş kapatılınca beş REPORT kaçtı. Görüntü kaldırıldığında toplam skor aynı kaldı. 37 STOP kaydının tamamında STOP verdi ancak engel koşullu komutu sekiz farklı kayıtta da STOP olarak yorumladı. Konum bilgisini merkeze ilet ve Aday insana ait belirtileri incele komutlarında da sekizer STOP üretti. Deneysel başlık tek başına hareket yetkisi veya güvenlik kararı vermemelidir. Yeni sahnelerde aynı koşullu talimatın tehlike oluşmadan önceki ve sonraki ölçümleriyle sınama gereklidir.
