# R9.4 Gazebo gölge testi

WSL Ubuntu üzerinde R9.3 ile aynı ONNX ortamını ve sistem Python'ındaki ROS 2 Jazzy kurulumunu kullanır. Gemstone bağlantısı gerekmez.

- Sadece kayıt kontrolü için `bash run.sh --self-test` çalıştırın. Bu test R9.1'in tek bir engel kaydını tekrar kullanır.
- Simülasyon tamamen kapalıysa `bash start.sh` Sevde'nin mevcut tam oturumunu arayüzle açar. Bu ayrı betik Nav2 ve motor köprüsünü de başlatır. Fiziksel robota bağlı olmayan Gazebo oturumunda kullanın. Açık oturumu yeniden başlatmayın.
- Robot hareketsiz ve Gazebo oynatılırken `bash run.sh` çalıştırın. Ön testten sonra canlı okuyucu başlar. R9.4 hareket komutu göndermez, hareketi durduramaz ve kilide yazmaz. Bağımsız güvenlik denetleyicisi çalışmaya devam etmelidir.
- Windows Downloads içindeki R94_*.zip dosyasında konsol, canlı aşamaya ulaşılmışsa özet, eşleşen karelerin JSONL kayıtları ve görülen her değişim sınıfından ilk NPZ örneği yer alır. Görüntü içerir. Klasör yoksa runs dizinine yazar.

## Yorumlama

İlk bir simülasyon saniyesinden sonra RGB8, 16 bit termal, 32FC1 metre derinlik (320×240), LiDAR ve odometri eşleştirilir. En fazla 100 ms fark, 1 s yaş, farklı zaman damgaları ve 200 ms örnek aralığı aranır. 30 eşleşme hedeflenir. Tekrarlanan RGB içeriği ayrı sayılır. Kilit değişikliği, saat geri sarma, belirgin odometrik hareket veya zaman aşımı çalışmayı keser. Bu kontroller güvenlik garantisi vermez.

R9 geçmişsiz komut önerisi üretir. R9.2 ilk geçerli derinlik ve LiDAR medyanlarını referans alır. Başlangıçta mevcut olan engeli kaçırabilir. NO_CHANGE alanın boş olduğunu göstermez. Geçersiz bölgede UNKNOWN ve kilit yoksa HOLD kaydedilir. Tüm akışın kesilmesi örnek üretimini keser ve zaman aşımında INCOMPLETE verir. R9.3 kuralı kilit varsa STOP kaydeder. Hiçbir çıktı hareket yetkisi vermez. CAPTURE_COMPLETE yalnızca kayıt aşamasını ifade eder. RGB tekrarları, termal değişkenlik ve değişim kararları ayrıca incelenmelidir. Kazazede tespiti, varış ve canlı engel başarısı bu deneyle ölçülmez.
