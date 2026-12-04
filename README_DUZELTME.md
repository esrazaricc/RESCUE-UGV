# RescueUGV final entegrasyon — başlatma düzeltmesi v3

Bu paket yalnızca mevcut `~/rescue_ugv` kurulumundaki dört dosyayı günceller. Gazebo, Nav2, SLAM, Safety Watchdog veya VLA modeli değiştirilmez.

## Düzeltilenler

1. `final_supervisor.py`: Safety Watchdog ön kontrolü ayrı bir işlemde sürerken Supervisor artık ROS sensör ve YOLO mesajlarını işlemeye devam eder. Önceki sürümde güvenlik kontrolü başarılı olsa dahi bloklayan `subprocess.run` nedeniyle `node.ready(True)` geçersiz oluyordu.
2. `victim_detector_live.py`: YOLO iş parçacığı kapanırken ROS context kullanılmadan temiz çıkış denemesi. Ctrl+C işleme sırası düzenlendi.
3. İki `.sh` başlatıcısı: `/opt/ros/jazzy/setup.bash` ve Python sanal ortamı etkinleştirilirken `set -u` geçici olarak kapalıdır.

## Kurulum

ZIP'i Windows Downloads klasörüne indirdikten sonra:

```bash
cd ~/rescue_ugv
unzip -o /mnt/c/Users/Esra/Downloads/RescueUGV_Baslatma_Duzeltme_v3.zip
bash -n rescue_final_baslat.sh
bash -n rescue_final_integration/kesif_guvenli_baslat.sh
python3 -m py_compile rescue_final_integration/final_supervisor.py rescue_final_integration/victim_detector_live.py
```

## Çalıştırma

Yalnızca birer adet Gazebo, ROS Bridge, Safety Watchdog, Nav2+SLAM açıkken ve başka otonom görev yokken:

```bash
cd ~/rescue_ugv
bash rescue_final_baslat.sh --max-goals 36 --max-minutes 20
```

Güvenlik kontrolü başarısızsa hareket başlanmaz; bu paket güvenlik kontrollerini atlamaz. Pozitif tespit geldiğinde Nav2 iptal ve odometri duruş doğrulaması denenir. Başarılı tespit ve duruş, WSL ortamında canlı test edilmeden teyit edilmez.
