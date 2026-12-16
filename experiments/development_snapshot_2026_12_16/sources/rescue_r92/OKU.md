# RESCUE R9.2 • Engel değişimi için çevrimdışı deney

Ubuntu'da bash run.sh ile çalışır. NumPy ve ONNX Runtime yeterli. R92_RESULT.json yerel dizine ve erişilebiliyorsa Windows İndirilenler dizinine yazılır. reference92.json önceki çıktıdır. ROS, motor komutu ve hareket yetkisi yoktur. R9 ve STOP kilidi değişmez.

## Neyi ölçer?
Yedi Gazebo koşusunda sabit bir kutu eklenmesi öncesi ve karar anı arasındaki farkı öğrenen yardımcı sınıflandırıcıdır. R9.1'de kullanılan yedi koşu burada geliştirme seti olarak yeniden kullanıldı. R9'un 37 STOP örneğinden altısı da bunlar arasında. Bu nedenle bağımsız nihai test yoktur. R9.1'in yüzde 50 düşüş etiketi kullanılmadı. Etiket, kutunun eklenme sırası ve senaryo kaydındaki LiDAR doğrulamasından gelir. Bu doğrulama LiDAR'dan bağımsız yer gerçeği değildir. Hiçbir etiket hareket izni değildir.

Her koşuda ilk sensör çifti referans, ikinci çift ekleme talebinden önce, üçüncü çift karar anından önce alınmış son karar gözlemidir. Derinliğin ortasındaki 80×60 alandan ve LiDAR ön ±10 dereceden geçerli ölçümlerin medyanı hesaplanır. İki log(referans / anlık) değeri özellik olarak kullanılır. Zaman, görev adı, sıra ve STOP etiketi model girdisi değildir. Referansın zaman uzaklığı iki sınıfta farklıdır. Bu da yeni deneylerde eşitlenmelidir.

## Değerlendirme
Her turda altı koşunun 12 örneğiyle L2 düzenlemeli lojistik regresyon yeniden eğitilir. Dışarıda tutulan bir koşunun iki örneği aynı modelle değerlendirilir. Tek kanallı modeller aynı bölünmeyi kullanır. Nihai change92.onnx ise yedi koşunun tamamından çıkarılmış katsayıları içerir. ONNX uyumu eğitim dışı başarının ölçüsü değildir. Modelin iki girdisi yukarıdaki log oranları, üç çıktısı sırasıyla birleşik, derinlik ve LiDAR skorlarıdır. Bu skorlar kalibre edilmiş olasılıklar değildir.

CHANGE üç sınıflandırıcı da değişim yönünde, NO_CHANGE üçü de aksi yönde, DISAGREE sonuçlar çelişkili, UNKNOWN yetersiz veri demektir. Karar eşiği 0,5'tir. Tek kanal sonuçları yalnızca deneysel karşılaştırmadır. 182 eksik kanal kontrolü 91 ölçüm çiftinin her birinde sırayla bir sensör çıkarılarak yazılımsal yapıldı. Gerçek LiDAR kesintisi kaydı kullanılmadı.

Ek 35 kayıtta operatör, hareket sırasında duruş veya iptal nedeniyle STOP vardır. Bunlar bağımsız engel yokluğu etiketi taşımaz. NO_CHANGE, bu STOP kararlarını hiçbir biçimde iptal etmez. 13 kısmi kayıt ve doğrulanmış iki LiDAR kaybı bu farklı amaçlı karşılaştırmaya katılmadı.

## Tekrarlama
Hazır örnekler pakette. Kaynaktan yeniden çıkarmak istenirse ayrı dizin kopyasında python3 extract.py /tam/yol/RESCUE_STOP_SAFETY_DATASET_V1_57_RECORDS.zip çalıştırılır. python3 export.py ONNX dosyasını yeniden üretir ve ayrıca onnx modülünü gerektirir. test92.py her çalışmada ayrık koşu testlerini yapar.

## Sıradaki kontrol
Aynı komut ve benzer hız ile eş süreli engelli ve engelsiz koşular, farklı sahne ve görünüşler, dönüşler, yanal engel, farklı boy, mesafe ve şekiller gerekir. Yeni sahnelerde model sabit tutulmalı. Önceden tanımlı ölçütlerle kaçırma, yanlış alarm, çelişki, yetersiz veri ve ilk algılama gecikmesi ayrı ölçülmeli.
