# Rescue-UGV v4 — Otonom keşif + görsel güvenli yaklaşma

## Ne değişti?

Bu paket, mevcut ve daha önce doğrulanmış `rescue_final_baslat.sh` dosyasını korur. Eski keşif bittikten, üç kare doğrulanmış YOLO tespiti alındıktan, Nav2 iptali onaylandıktan ve odometri duruşu doğrulandıktan sonra otomatik olarak **ikinci aşamayı** başlatır:

- Arzu'nun `victim_detector_live.py` düğümünü tekrar çalıştırır ve insan adayını canlı kamerada yeniden doğrular.
- Gazebo SDF'sindeki **320 × 240, 80° HFOV** RGB kameranın kalibrasyonunu kullanarak YOLO kutusundan yatay görüş açısını yaklaşık hesaplar.
- Gazebo'daki **360° LiDAR** ile görüş koridorunda engel mesafesini kontrol eder.
- `map → rescue_ugv/chassis` TF dönüşümünden robot pozisyonunu alır.
- Nav2 `NavigateToPose` action'ıyla gerektiğinde yalnızca yönünü düzeltir, ardından en fazla **0,55 metre** büyüklüğünde ilerleme hedefleri seçer.
- Her adımdan sonra taze YOLO, LiDAR, ROS clock, odometri ve güvenlik zincirini kontrol eder. Hedef kaybolursa veya Nav2 hata verirse hareketi iptal eder.
- Yeni safhada Safety Watchdog komut köprüsünü ayrı başlatır ve sonunda kapatır. Doğrudan Gazebo'ya hız komutu göndermez.
- Her safhanın sonucunu JSON raporuna yazar.

## Ön koşullar

WSL Ubuntu, ROS 2 Jazzy, Gazebo, `~/rescue_ugv` ana projesi, önceden kurulan v3 final entegrasyonu ve `.venv_flir` içinde `ultralytics`, `opencv-python`, `numpy` bulunmalıdır. `rescue_nav2_otonom_baslat.sh`, `rescue_nav2_otonom_arama.py`, `rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py` ve `scripts/safety_watchdog_v2.py` mevcut olmalıdır.

Bu ZIP **ana projeyi veya Gazebo dünyasını değiştirmez**.

## Kurulum

ZIP dosyasını Windows Downloads klasörüne indirin:

```bash
cd ~/rescue_ugv
unzip -o /mnt/c/Users/Esra/Downloads/RescueUGV_Gorsel_Yaklasma_v4.zip
chmod +x rescue_tam_otonom_baslat.sh
python3 -m py_compile rescue_final_integration/approach_geometry.py rescue_final_integration/victim_approach.py
bash -n rescue_tam_otonom_baslat.sh
python3 -m unittest discover -s tests -p 'test_approach_geometry.py' -v
```

## Başlatma sırası

Her birini ayrı terminalde, yalnızca bir kez çalıştırın. Zaten çalışan servisleri tekrar başlatmayın.

**1. Gazebo (Sevde final sahnesi):**

```bash
cd ~/rescue_ugv
export GZ_SIM_RESOURCE_PATH="$PWD/sevde_delivery:$PWD/sevde_delivery/worlds:${GZ_SIM_RESOURCE_PATH:-}"
QT_QPA_PLATFORM=xcb gz sim -r -v 3 "$PWD/sevde_delivery/worlds/rescue_final_world.sdf"
```

**2. ROS–Gazebo köprüsü:**

```bash
source /opt/ros/jazzy/setup.bash
ros2 run ros_gz_bridge parameter_bridge \
'/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock' \
'/rescue_ugv/camera@sensor_msgs/msg/Image[gz.msgs.Image' \
'/rescue_ugv/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan' \
'/model/rescue_ugv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry' \
'/model/rescue_ugv/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist'
```

**3. Watchdog:**

```bash
cd ~/rescue_ugv
source /opt/ros/jazzy/setup.bash
python3 scripts/safety_watchdog_v2.py --run
```

**4. Nav2 + SLAM (tek launch):**

```bash
cd ~/rescue_ugv
source /opt/ros/jazzy/setup.bash
ros2 launch "$PWD/rescue_nav2_jazzy_integration/launch/rescue_nav2_readonly.launch.py"
```

**5. Otonom keşif + Arzu YOLO + güvenli yaklaşma:**

```bash
cd ~/rescue_ugv
source /opt/ros/jazzy/setup.bash
source .venv_flir/bin/activate
bash rescue_tam_otonom_baslat.sh --max-goals 36 --max-minutes 20
```

## Çalışma fazları

1. VLA + Nav2 ile keşif, canlı YOLO taraması.
2. İnsan adayı (YOLO ≥0,20 ve üç ardışık kare) -> aktif Nav2 hedefini iptal et -> odometriyle duruşu doğrula.
3. YOLO'yu tekrar başlat -> **aynı insan adayının hâlâ görünür olduğunu yeniden doğrula** -> yeni güvenli kontrol köprüsü aç.
4. Camera bbox yatay açısı + LiDAR + TF üzerinden kontrollü dönme ve en çok 0,55 m'lik Nav2 ilerleme hedefleri. En fazla 10 hedef denemesi ve yaklaşık 5,5 m kontrollü ilerleme.
5. İnsan adayı yakından göründüğünde veya engel/görsel takip kaybı oluştuğunda **güvenli dur**.

## Loglar

İlk keşif: `runs/rescue_vla_nav2/final_integration/*/final_report.json`

Yaklaşma: `runs/rescue_vla_nav2/visual_approach/*/approach_report.json`

Ek loglar: `detector.log`, `watchdog_bridge.log`.

## Önemli bilimsel ve güvenlik sınırları

- **Bu sürüm insanın kesin `map (x,y)` koordinatını ölçemez.** Arzu'nun 2B RGB kutusu yalnızca yatay bir görüş yönü verir. `world_location = uncertain_2d_only` gerçeği korunur.
- LiDAR yatay taramayı yapar; yerde yatan bir kazazedeyi sensör yüksekliğinden dolayı kaçırabilir. Bu yüzden LiDAR mesafesi "insana olan kesin mesafe" olarak kabul edilmez.
- YOLO düşük eşikte yanlış pozitif verebilir. Yaklaşma başlamadan insan adayını bir kez daha doğrular; ancak aynı sahneye bakmanın yanlış alarmı kesin elemesi beklenemez.
- `YAKIN_GORSEL_GOZLEM` bir **görsel yakınlık belirtisidir, metre cinsinden doğrulanmış kazazede mesafesi değildir**. Mesafe metriğiyle gerçek yakınlığı kanıtlamak için RGB-D/stereo, sağlam çoklu görüş triangülasyonu veya uygun sensör füzyonu gerekir.
- İnsan adayına fiziksel temas hedeflenmez. Bütün hareketler Nav2, Collision Monitor ve Safety Watchdog üzerinden geçer. Sensör kopması/TF sıçraması/engelde hareket kesilir; sonuç "başarılı" gösterilmez.
- Gazebo `victim_01/02/03` gerçek koordinatları **navigasyon amacıyla okunmaz**; yalnızca bağımsız değerlendirmede kullanılabilir.
- Modül statik Python/Bash ve geometri birim testlerinden geçirilmiştir; sizin çalışan WSL+Gazebo oturumunuzda canlı yürütme yapılmadan "tam doğrulandı" denemez.
