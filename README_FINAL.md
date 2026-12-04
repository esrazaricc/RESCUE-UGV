# Rescue-UGV — Arzu YOLO + VLA/Nav2 + Safety Watchdog entegrasyonu

## Paket kapsamı

Bu paket Arzu'nun teslim ettiği `victim_detector.py` dosyasını **değiştirmeden** içerir. Varsayılan `victim_detector_live.py` aynı 0.20 eşik ve 3 ardışık kare ilkeleriyle, bağımsız YOLO çıkarım iş parçacığı ve en yeni kare kullanımıyla canlı uygulamaya uyarlanmıştır. `rescue_final_baslat.sh` Arzu canlı algılayıcısı ile mevcut `rescue_nav2_otonom_arama.py` görevini **ayrı işlemlerde**, `kesif_guvenli_baslat.sh` üzerinden çalıştırır. Alt başlatıcı aynı güvenlik testini sekiz denemeye kadar tekrarlar; testi asla atlamaz. ROS 2 düğümü `/rescue_ugv/victim_detection` topic'ini dinler, `detected=true`, en az 3 kare, `confidence>=0.20`, geçerli `bbox` ve güncel UTC `timestamp` kontrolünden sonra gezinme hedefine iptal isteği gönderir ve keşif işlemini durdurur. Odometride en az 1,5 saniye boyunca ileri/dönüş hızının düşük olduğu gözlenirse duruş doğrulandı olarak raporlar. Güvenlik katmanı veya ROS sensör verileri kaybolursa görev iptal edilir, **otomatik yeniden harekete başlanmaz**.

Arzu'nun `world_location: "uncertain_2d_only"` alanı **3B konum değildir**. `detected=true`, YOLO ile doğrulanmış **insan adayıdır**, kesin kazazede kimliği değildir. Kısmi örtülmede yanlış alarm ve kaçırılan tespit riski vardır. Standart YOLO yerine eğitimli özel model kullanımı ayrıca çalışılmalıdır.

## Gerekli mevcut ortam

- Ubuntu/WSL2, ROS 2 Jazzy, Gazebo Harmonic ve mevcut `~/rescue_ugv` proje dizini
- Sevde'nin dünyasının **yalnızca 1 Gazebo sunucusunda** çalışması
- ROS Gazebo Bridge, Safety Watchdog, Nav2 SLAM, MPPI ve Collision Monitor zaten çalışıyor olmalı
- `~/rescue_ugv/rescue_nav2_otonom_baslat.sh` ve `~/rescue_ugv/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py` mevcut olmalı
- `.venv_flir` içerisinde Ultralytics, OpenCV, NumPy bulunmalı; ayrıca ROS2 `rclpy` ve mesaj paketleri kullanılabilir olmalı
- `rescue_insan_arama.py`, başka bir otonom görev, başka bir `victim_detector.py` veya ikinci bir `rescue_final_baslat.sh` aynı anda çalışmamalı

## Kurulum

İndirilen ZIP'i **proje kök dizinine** açın. Dosya yapısı şöyle olmalı:

```text
~/rescue_ugv/rescue_final_baslat.sh
~/rescue_ugv/rescue_final_integration/final_supervisor.py
~/rescue_ugv/rescue_final_integration/victim_detector.py
~/rescue_ugv/rescue_final_integration/rapor_kontrol.py
~/rescue_ugv/arzu_kanitlar/...
```

Örnek: ZIP Windows Downloads altındaysa ve Windows kullanıcı adı Esra ise:

```bash
cd ~/rescue_ugv
unzip -o '/mnt/c/Users/Esra/Downloads/RescueUGV_Arzu_Entegrasyon.zip'
chmod +x rescue_final_baslat.sh
```

Önce ROS ortamını ve Python bağımlılıklarını kontrol edin:

```bash
cd ~/rescue_ugv
source /opt/ros/jazzy/setup.bash
source .venv_flir/bin/activate
python3 -c 'import rclpy, ultralytics, cv2, numpy; print("PYTHON_BAGIMLILIKLARI_HAZIR")'
ros2 node list | grep -E 'slam_toolbox|collision_monitor|rescue_safety_watchdog_v2|ros_gz_bridge'
```

## Çalıştırma

Mevcut Gazebo, bridge, Watchdog ve Nav2 oturumlarını açık bırakıp sadece tek final oturumu başlatın:

```bash
cd ~/rescue_ugv
bash rescue_final_baslat.sh --max-goals 36 --max-minutes 20
```

Komut ROS ortamını ve varsa `.venv_flir` ortamını otomatik yükler. Önce Watchdog kontrolü, ardından Arzu YOLO başlar; canlı tespit topic'i gelince güvenlik bağlantıları yeniden kontrol edilir ve ancak ondan sonra mevcut VLA/Nav2 keşif görevi başlar. Yeni Gazebo veya yeni Nav2 başlatmaz.

Güvenlik kontrolü başarısızsa hareket başlatılmaz. İlk keşif başlatıcısı ROS DDS keşif gecikmesiyle `kod=2` dönerse, fiziksel hareket başlamamış ve güvenlik bağlantıları yeniden doğrulanmış olmak şartıyla en fazla iki tekrar denenir.

## Sahra'nın canlı kabul testi

1. Sahneyi açıkta kazazede görülebilecek fakat **ilk kamerada görünmeyecek** bir başlangıç konumunda çalıştırın. Böylece aktif Nav2 hedefinin iptal edilip edilmediğini test edebilirsiniz. Kazazede zaten ilk karede görülürse robot hiç hareket etmemelidir; bu ayrı bir başarı davranışıdır ancak Nav2 iptalini test etmez.
2. `bash rescue_final_baslat.sh --max-goals 36 --max-minutes 20` çalıştırın. Konsolda `KESIF_PID`, ardından pozitif tespit olursa `KAZAZEDE_ADAYI`, `NAV2_IPTAL_ISTEGI`, `NAV2_IPTAL_YANITLARI`, `GERCEK_DURUS_ODOMETRI` satırlarını arayın.
3. Ayrı bir terminalde `source /opt/ros/jazzy/setup.bash` çalıştırıp `ros2 topic echo /rescue_ugv/victim_detection --once` ile gelen JSON'u inceleyin. Güvenlik kontrolü fazladan abonelere duyarlı olduğu için `/rescue_ugv/cmd_vel_request` ve `/model/rescue_ugv/cmd_vel` topic'lerine **ayrı izleyici bağlamayın**.
4. Görev sona erdiğinde aşağıdaki raporu kontrol edin:

```bash
cd ~/rescue_ugv
python3 rescue_final_integration/rapor_kontrol.py
```

Entegrasyon kabulü için: aktif görev başlamış olmalı, insan adayı tespit edilmeli, Nav2 iptal isteği kabul edilmeli **veya** `CANCELED` (status=5) görülmeli, odometri duruşu doğrulanmalı, konum sıçraması olmamalıdır. Servisin iptal isteğini kabul etmesi **tek başına** duruşun kanıtı değildir; bu yüzden odometri ayrıca kaydedilir. ROS 2 Action `CancelGoal` sıfır UUID ve sıfır timestamp ile tüm hedeflere iptal gönderir. Bu paket işlemi yalnızca tespit/safety stop durumunda yapar.

Pozitif testten sonra kısmi örtülmede **yanlış pozitif**, yakın mesafede **yanlış negatif** senaryolarını ayrıca deneyin. `victim_01`, `victim_02` gibi Gazebo model adları robot navigasyonu için ground truth olarak kullanılmaz.

## Kayıtlar

- Sonuç: `runs/rescue_vla_nav2/final_integration/<tarih>/final_report.json`
- Arzu YOLO görüntüleri: `test_sonuclari/tespitler/`
- Arzu YOLO JSON kayıtları: `test_sonuclari/detection_log.jsonl`
- Orijinal Arzu test kanıtları ve sınırlamalar raporu: `arzu_kanitlar/`

`odometry_stopped_verified=true` sadece mevcut odometri sensörünün raporladığı düşük hızın doğrulandığı anlamına gelir. Gazebo'da gözlem ve güvenlik loglarıyla beraber değerlendirilmeli; gerçek dünyada güvenlik sertifikasyonu değildir.

## Sınırlar ve güvenlik

Bu paket mevcut VLA ağırlıklarını veya Nav2 algoritmasını değiştirmez; keşif hâlâ projenin eski VLA/Nav2 başlatıcısı tarafından yapılır. Pozitif tespit beklenmedik yere yakın veya moloz kaynaklıysa bu **inceleme gerektiren aday tespittir**. Güvenliği sağlamak için yalnızca Nav2 eylem iptali, görev grubu sonlandırma ve halihazırda etkin Watchdog/Collision Monitor kullanılır; Gazebo'ya doğrudan Twist komutu verilmez. `Ctrl+C` durumunda da aynı güvenli iptal ve odometri raporu kullanılır. Birden fazla bağımsız hareket komutu üreticisi varsa bunları testten önce kapatın.

Paket kodu statik/sözdizimi açısından doğrulanmıştır. Bu geliştirme ortamından kullanıcının ROS2/Gazebo oturumuna erişilemediği için **canlı Sahra kabul testi yapılmamıştır**; canlı iptal/duruş sonucu gerçek `final_report.json` ile doğrulanmalıdır.

Algilayici notu: Orijinal Arzu YOLO11n varsayilan girdi boyutu 640 ile uyumlu calismak icin canli algilayici da imgsz=640 kullanir. 320'ye dusurulmedi; yerde yatan kucuk kazazedeleri kacirma riskini artirmamak amaclanir.
