# RESCUE-UGV | R77.1 Final

RESCUE-UGV, Gazebo'da bir enkaz alanını tarayan, kazazede adaylarına rota planlayan ve bulgularını yer sensörleriyle doğrulayan bir insansız kara aracı simülasyonudur.

**Final denemesinde robot 7 adayın tamamını ilk ziyarette doğruladı.** Bu sonuç tek bir simülasyon oturumuna aittir. Fiziksel robot, hedef kart ve çevrimdışı çalışma testleri bu ölçümün kapsamı dışındadır.

## Sistemi çalıştırma

Final denemesinde Python 3.12.3, ROS 2 Jazzy, Gazebo Sim 8.15.0 ve ONNX Runtime 1.20.1 kullanıldı. Kurulum betiği mevcut ROS ve Gazebo kurulumunu kullanır. Temiz bir bilgisayarda tam görev henüz doğrulanmadı.

### Ön koşullar

- Sistem Python 3.12, venv ve pip desteği
- ROS 2 Jazzy, cv_bridge, TF2, ROS mesaj paketleri ve sistem Python'u için OpenCV
- Gazebo Sim 8 ve simülasyonun kullandığı ROS–Gazebo köprüsü ile yerelleştirme paketleri

### Kurulum ve test

Depo kökünde çalıştırın.

```bash
cd integration/r771_final
bash kurulum.sh
```

Betik yerel bir sanal ortam oluşturur ve sistem paketlerine erişim sağlar. [Python bağımlılık listesindeki](requirements.txt) sürümleri kurar, yedi model dosyasının varlığını kontrol eder ve üç test betiğini çalıştırır. Paketlerin ilk kurulumu internet erişimi gerektirebilir. Canlı web testi yerel soket açar. Paylaşılan bir ortama bağlanan .venv sembolik bağlantısı varsa betik durur.

Kurulu ortamda paket yüklemeden testleri tekrarlamak için `bash kurulum.sh --check` kullanın. `R771_SETUP_CHECK_OK` mesajı ön kontrollerin geçtiğini gösterir. Model çıkarımı ve robot hareketi ayrıca simülasyonda sınanır.

### Görevi başlatma

Aynı dizinde çalıştırın.

```bash
bash komut_baslat.sh
```

1. [Türkçe komut panelini](http://127.0.0.1:8773/) açın. [Alarm panelinden](http://127.0.0.1:8774/) konumları izleyebilirsiniz.
2. Hava taramasının bitmesini ve terminalde `SAHRA_WEB_COMMAND_READY` mesajını bekleyin.
3. Final denemesini tekrarlamak için önce **En yakın kazazedeye git** komutunu verin. İlk ziyaret tamamlandığında **Tüm kazazedeleri ara** komutunu gönderin.
4. Görev sonunda `R75_RESULT` satırındaki aday, ziyaret ve doğrulama sayılarını kontrol edin. Yeni oturumun kayıtları `r75_drives/<oturum_kimliği>/` altında oluşur.

## Karar ve doğrulama süreci

| Aşama | Sistemin yaptığı işlem |
|---|---|
| Hava taraması | Görüntülerden adayları belirler ve harita koordinatlarını hesaplar. |
| Hedef seçimi | Kural tabanlı ayrıştırıcı Türkçe komutu işler. ONNX tabanlı VLA modeli güncel görüntülerle eşleşen, rota planlanabilen adaylar arasından hedef seçer. |
| Navigasyon | Harita ve LiDAR kontrolleriyle rotayı izler. Hedefte duruşu doğrular. |
| Sensör değerlendirmesi | Yaklaşma ve duruş sırasında alınan RGB, termal ve derinlik verilerini değerlendirir. |
| Raporlama | Yeterli kanıt varsa hedefi `SIM_VERIFIED` olarak kaydeder. İlk denemede doğrulanamayan aday bir kez daha seçilebilir. |

Manuel hareket sırasında görülen `current_verified` bilgisi tek başına görev raporuna yeni bir ziyaret eklemez. Aynı hedefe yapılan iki deneme de tek bir aday olarak sayılır.

## Final denemesinin sonuçları

Oturum kimliği `c9a6b3ed4ff1`. Önceki oturumlardan ziyaret aktarılmadı.

| Metrik | Sonuç |
|---|---:|
| Aday / ziyaret / doğrulama | 7 / 7 / 7 |
| İlk ziyarette doğrulama | 7/7 |
| Tekrar ziyaret | 0 |
| Duruş sonrası görüntü seti | 42 |
| İlk kabul edilen arama komutundan arama sonuna kadar geçen gerçek süre | 39 dk 41 sn |
| Son duruş | Doğrulandı |

Arama tamamlandıktan sonra operatör oturumu kapattı. Bu nedenle sonuç dosyasında son durum `OPERATOR_STOPPED` olarak görünür.

[Görev sonucu](results/7of7/result.json) · [Adaylar](results/7of7/discovery.json) · [Alarmlar](results/7of7/alerts77.json) · [Harita hizalama](results/7of7/fit.json)

## Yazılım testleri

Aşağıdaki testler komut ayrıştırmayı, web arayüzünü ve yerel bağlantıyı denetler. Gazebo'da tam görev testi ayrı yürütülür.

```bash
.venv/bin/python test_sahra_komut.py
.venv/bin/python test_sahra_web.py
.venv/bin/python test_sahra_web_live.py
```

## Sorun giderme ve sınırlar

- **BUSY_OR_PAUSED** durumunda devam eden adımın bitmesini bekleyin. Görev duraklatılmışsa panelden **Devam Et** seçeneğini kullanın.
- **R70_STOP** varsa önce eski simülasyonun kapandığını doğrulayın. Etkin oturum sırasında durdurma dosyasını kaldırmayın.
- **CLOCK_STALLED** final denemesinde bir kez görüldü. Sistem toparlanıp görevi tamamladı. Hava kamerası zaman damgaları eşleşmediğinde bazı görüntüler de atlanabilir.
- Final denemesinde tekrar ziyaret mekanizması tetiklenmedi. Bu özelliğin ayrı bir senaryoda sınanması gerekir.
- Bu sürüm yalnızca Gazebo simülasyonu içindir.
