RESCUE-UGV / ROS 2 JAZZY / NAV2 MPPI HAZIRLIK

Bu paket yalnizca Nav2'nin saat, TF, SLAM ve navigasyon sunucularini hazirlar.
Nav2'nin /cmd_vel ciktisi bilerek Watchdog'un /rescue_ugv/cmd_vel_request konusuna BAGLANMAMISTIR.
Bu nedenle tek basina robotu hareket ettiremez. Robotun kendine ait mevcut Watchdog'u ayri kalir.

1) Gazebo V5 tek sunucu, ROS bridge kamera/scan/odom/cmd_vel, Watchdog hazir olsun.
2) Terminal:
   cd ~/rescue_ugv
   source /opt/ros/jazzy/setup.bash
   unzip -o /mnt/c/Users/Esra/Downloads/Rescue_Nav2_Jazzy_Hazirlik.zip -d .
   python3 rescue_nav2_jazzy_integration/scripts/rescue_nav2_prepare.py
   ros2 launch "$PWD/rescue_nav2_jazzy_integration/launch/rescue_nav2_readonly.launch.py"
3) Baska terminalde:
   source /opt/ros/jazzy/setup.bash
   ros2 topic list | grep -E '^/(clock|tf|tf_static|map)$'
   ros2 run tf2_ros tf2_echo rescue_ugv/odom rescue_ugv/chassis
   ros2 action list -t | grep -E 'navigate_to_pose|follow_path'

Calisma notlari:
- Frame adlari kullanicinin ROS ciktisindan birebir alindi: rescue_ugv/odom, rescue_ugv/chassis, rescue_ugv/chassis/lidar.
- LiDAR'in chassis'e gore z ofseti SDF grep ciktisindaki 0.20 m kabul edildi.
- Footprint 1.04 x 1.26 m muhafazakar ON TASLAK; tam tekerlek collision sinirlari kullanilarak kesinlestirilmeli.
- MPPI 10 Hz, vx<=0.30 m/s, wz<=0.55 rad/s baslangic ayari, odometry + lidar yaklasik 5 Hz ile dogrulanmali.
- map -> odom'u SLAM Toolbox, odom -> chassis'i bu paketteki TF relayi saglar.
- /clock Gazebo'dan tek yonlu bridge ile yayinlanir. Zaten /clock yayincisi varsa ikinci kez baslatmayin.
- Gazebo dunyasinin ikincisini baslatmayin.
- Yalnizca Nav2 altyapisi dogrulandiktan sonra ayri, guvenlik denetimli bir cmd_vel koprusu kurulabilir.

DUZELTMELER:
- OdomTfRelay callback adi Node.handle ile cakismayacak sekilde degistirildi.
- Inflation radius 0.85 m olarak guvenli footprint degerine uyumlu hale getirildi (gercek footprint sonraki adimda dogrulanmali).
- Launch icinden clock bridge cikarildi; /clock disaridan TEK yayinici olarak saglanmalidir.
- use_composition False Python launch degerine duzeltildi.
