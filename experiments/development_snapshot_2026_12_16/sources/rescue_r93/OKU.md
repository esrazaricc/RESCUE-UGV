# RESCUE R9.3 • Çevrimdışı STOP karşılaştırması

Ubuntu altında bash run.sh komutu NumPy ve ONNX Runtime ile çalışır. R93_RESULT.json dosyasını üretir, varsa Windows İndirilenler dizinine de kopyalar. reference93.json ilk denemenin sonucudur. Ağ, ROS, hareket veya STOP kilidi erişimi yoktur. Önceki modellerin ağırlıkları değişmemiştir.

## Yöntem
R9, RGB, derinlik, termal ve Türkçe talimatı işler. STOP grubunda geçmiş verilmez. R9.2, derinlik ve LiDAR değişimini değerlendirir. R9 önerisi ve sensör çıktısı yan yana kaydedilir. Son inceleme durumu policy.py içindeki sınırlı Türkçe komut kurallarıyla belirlenir. Test edilen STOP örneklerinde açık komut ve koşul kuralları R9 önerisinden önceliklidir. Kazanım kural katmanına aittir. Yeni bir VLA ağı eğitilmedi.

- before ve event aynı 7 koşunun iki anıdır. Her seferinde o koşunun tamamı dışarıda tutularak R9.2 diğer altı koşuyla yeniden eğitilir. Önceden incelenen tek sahne ve tek kutu düzenidir. Sonuçlar yeni enkaz ortamına genellenemez.
- direct 15 operatör, 10 hareket sırasında STOP ve 10 navigasyon iptalidir. R9.2'nin tam ONNX modeli ile NO_CHANGE çıksa da açık duruş talebi korunur.
- loss için doğrulanmış iki manifest kaydında karar anında LiDAR yokluğu işareti kullanılır. R9 çıkarımı yapılmaz. Bu işlem canlı bir iletişim kesintisi deneyi değildir.
- normal_without_sensor_pair 17 V8_11 kaydında önceki gerçekleşmiş eylemle R9'u yeniden sınar. Zaman içinde eşlenmiş derinlik ve LiDAR referansı bu bölüme verilmez. 17 HOLD, görevin icra edilmediğini belirtir.
- 42 doğrudan komut deneyi, 28 sensör durumu ve 51 kilit önceliği kontrolü yazılımsal karşılaştırmalardır. Bağımsız saha kayıtları değildir.

MONITOR_ONLY koşulun bu ölçümde görülmediğini, HOLD yeterli kanıt olmadığını veya kapsam dışı bir isteği, STOP duruş önerisini ifade eder. Hiçbiri hareket izni vermez. Harici STOP hiçbir şekilde kaldırılamaz. Koşullu dil için dört kalıp ve basit düzenli ifadeler vardır. Bilinmeyen Türkçe ifadeler hatalı sınıflanabilir. Sabit yakın engel, kısmi örtülme ve başka sensör arızaları bu deneyle doğrulanmadı.

## Dosyalar
R9.2 paketinden index.json, samples.npz, model.py ve change92.onnx alınmıştır. R9'dan görsel kodlayıcı, başlık, normalizasyon ve normal test bölümü gelir. prepare.py orijinal 57 kayıtlı ZIP ile eşleşen kamera dosyalarını yeniden çıkarır, test için çalıştırılması gerekmez. STOP grubunda sensör damgaları en fazla 100 ms ayrıdır. Kısmi 13 kayıt kullanılmaz.
