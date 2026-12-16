# R9.1 • Koşullu STOP için eşleştirilmiş deney

Ubuntu'da bash run.sh çalıştırılır. NumPy ve ONNX Runtime gerektirir. R9 ağırlıkları aynıdır. Kod robotu sürmez, ROS'a bağlanmaz ve STOP kilidine dokunmaz. reference91.json ilk deneye aittir.

## Veri kaynağı ve zaman
Sevde'nin 57 kayıtlık V1 tesliminde verified_manifest.jsonl içindeki 7 UNEXPECTED_OBSTACLE deneyinin her birinde son iki tam sensör kaydı engel ekleme isteğinden önce seçildi. Üçüncü kayıt, engel isteği sonrasındaki karar gözlemidir. Dört kanalın da karar anına kadar geldiği kontrol edildi. Kanal zamanları arasındaki en büyük fark 100 ms. Önceki R9'un eşzamanlılık testinde dışarıda kalan bir engel kaydı bu nedenle burada vardır. Eğitim yapılmadı. Kaynak arşivden yeniden hazırlamak isterseniz farklı bir kopyada python3 prepare91.py /tam/yol/RESCUE_STOP_SAFETY_DATASET_V1_57_RECORDS.zip çalıştırın. pairs.json içinde zamanlar, dosya özetleri ve kutu geometrisi bulunur.

## Deney
Her üç anda talimat aynı. Önceki eylem her örnekte bilinmiyor olarak bırakılıyor. R9 görsel kodlayıcıya RGB, derinlik ve termal görüntüler giriyor. LiDAR yalnızca ayrı karşılaştırmada kullanılıyor. R9 tüm 21 girdide STOP önerdi. Önceki 14 gözlem için uzman hareket etiketi yok. Bu nedenle sonuç yanlış durma oranı olarak yorumlanamaz.

Ayrı karşılaştırmada 320×240 derinlik görüntüsünün merkezindeki 80×60 alanda geçerli pozitif ölçümlerin ve LiDAR'ın ön ±10 derece sektöründe sensör aralığına düşen değerlerin medyanı alındı. Her koşunun ilk ölçümü referanstır. İkinci ve üçüncü gözlem, ayrı ayrı bu referansa göre değerlendirilir. İki medyan da başlangıcın yarısının altındaysa BOTH_DROP, yalnız biri düşerse DISAGREE, iki kanaldan birinin geçerli ölçümleri yetersizse UNKNOWN, aksi halde NO_JOINT_DROP. Bu etiketlerin hiçbiri hareket izni değildir. Bu keşif amaçlı kural örnekler görüldükten sonra seçildi. Güvenlik sınırı değildir. İlk gözlemin kendisiyle kıyası performans hesabına katılmaz.

Tüm deneyler aynı sahnede aynı kutu düzenini kullanıyor. Mesafeler farklı sensörlerin kendi referanslarından alınır. Mutlak değerler birbirine eşit kabul edilmemeli. Yeni sahnede, farklı yön ve cismin yanında dönüş, boş koridor, sabit duvar, sensör kaybı ve geçici örtülme içeren eş komutlu kontrollerle ayrıca test edilmeli. Bağımsız değerlendirme için yeni koşular ayrılmalı.
