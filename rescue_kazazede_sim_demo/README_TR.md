# Rescue-UGV: Kazazedeyi şimdi bul

Bu araç, yürümeyi sürdürmeyen Nav2 görevinden bağımsızdır. Robotu hareket ettirmez. Çalışan Gazebo dünyasındaki `victim_dummy_01` modelinin **simülasyon gerçek konumunu** (`gz model`) okur; ayrıca `/rescue_ugv/camera` ROS görüntüsünü alır ve YOLO11n ile `person` sınıfını bağımsız olarak arar.

Gazebo pozuna erişmek **yapay zekâ ile algılama değildir**. Arama-kurtarma prototipinde yalnızca simülasyon doğrulaması/benchmark için kullanın. Gerçek RGB kazazede tespiti ayrı durumla raporlanır; özellikle `victim_dummy_01` insan görünümlü değilse YOLO onu tanıyamayabilir.

## Çalıştır

1. ZIP'i Windows Downloads klasörüne indir. Gazebo dünyası, robot, kamera bridge açık olsun.
2. Ubuntu WSL terminaline yapıştır:

```bash
cd ~/rescue_ugv
source /opt/ros/jazzy/setup.bash
unzip -o /mnt/c/Users/Esra/Downloads/rescue_kazazede_sim_demo.zip -d .
python3 rescue_kazazede_sim_demo/kazazede_bul.py
```

Komut hiçbir şey hareket ettirmez ve sistem parametrelerini değiştirmez. İlk YOLO11n ağırlığı mevcut değilse Ultralytics indirilebilir; internet gerekir. YOLO'nun kurulmadığı sistemde konum bilgisi yine kaydedilir, RGB algılama hata durumuna geçer.

## Sonuç

`~/rescue_ugv/runs/victim_search/<tarih>/rapor.json` kazazedenin simülasyon yerini ve kamera tespiti durumunu kaydeder. `robot_kamera.png` kameranın gördüğü gerçek görüntüdür. Tespit varsa `rgb_insan_adaylari.png` kutulanmış görüntüdür.

`SIMULATION_VICTIM_LOCATED` ≠ `PERSON_CANDIDATE_DETECTED`: biri Gazebo bilgisidir, diğeri görsel model çıktısıdır. Görsel aday da bağımsız doğrulama yapılmadan gerçek insan olarak kesin kabul edilmez.
