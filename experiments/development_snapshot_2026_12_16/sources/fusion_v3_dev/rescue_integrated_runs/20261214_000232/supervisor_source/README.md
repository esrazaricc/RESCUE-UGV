# RESCUE-VLA · Supervisor navigasyon arayüzü

Bu yerel JSON/CLI arayüzü ROS 2 Jazzy ve çalışan Gazebo `optimized_v1` oturumuyla kullanılır. Supervisor çalışma süreçlerini başlatabilir ve tek satırlık JSON sonucunu okuyabilir. İptal ve durum sorgusu ayrı süreçlerden çalışır. VLA hedefi üretir. Supervisor hareket kararı verir. Tüm Supervisor süreçleri aynı `--state-dir` dizinini kullanmalıdır. Tek planlama veya sürüş işlemi bu dizindeki dosya kilidiyle korunur.

## Girdi ve komutlar

```json
{"task_id":"trial-01","frame":"map","goal":[1.943134,-0.038642,0.0]}
```

`goal` sırasıyla x [m], y [m] ve yaw [rad] değerlerini alır. Örnek koordinatlar önceki bir kayıttan gelir ve yalnızca komut biçimini gösterir. Her yeni testte güncel bir hedef ve `SLAM_MAP.npz` ile `MAP_REPORT.json` içeren aynı oturum snapshot ZIP'i gerekir. Başlatıcı, hedef yaw'ı rota sonundaki varış doğrultusuyla uyumluysa uygular. Uyumsuzluk `REQUESTED_YAW_INCOMPATIBLE_WITH_ROUTE` döndürür.

```bash
source /opt/ros/jazzy/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd ~/RESCUE-UGV-sim/rescue_global_final/supervisor_nav

/usr/bin/python3 supervisor_nav.py plan --request hedef-plan.json --snapshot guncel.zip
/usr/bin/python3 supervisor_nav.py start --execute-sim --request hedef-surus.json --snapshot guncel.zip
/usr/bin/python3 supervisor_nav.py status trial-01
/usr/bin/python3 supervisor_nav.py cancel trial-01
```

Plan ve yürütme için farklı görev kimlikleri kullanın. `start --execute-sim` hareket başlatabilir. `cancel` çalışan göreve iptal isteği kaydeder. Son durumu `status` ile kontrol edin. `STOPPED_ALTERNATIVE_PLANNED` çıktısındaki, `PLAN_ONLY_PASSED` durumundaki `recovery[].goal` adayını ve `stopped_snapshot` ZIP'ini alın. Adayı yeni görev kimliğiyle `start --execute-sim` çağrısına verin. Yeni istek planı canlı haritada tekrar doğrular ve ilk görevden bağımsız bir varış sonucu kaydeder.

Nav2 arızasından veya iptalden sonra arayüz, terminal action sonucu ve 0,5 saniye teyit edilmiş duruşla birlikte uygun duruş bölgesi arar. Bunlar geçerse yeni SLAM haritasından en çok üç farklı durak adayı planlatır. Sonraki hareket için Supervisor yeni `start` kararı verir. Duruş doğrulanamazsa `STOP_OR_NAVIGATION_UNVERIFIED` üretilir. Süreç dışarıdan sonlandırılırsa son JSON son bilinen durum olarak kalır. Bu durumda yeni hareket öncesinde Gazebo/Nav2 durumu ayrıca kontrol edilmelidir.

Watchdog tek motor hattı yayıncısı olarak doğrulanır. Mevcut Collision Monitor bağlantı denetimi, costmap, SLAM, TF, bilinmeyen gövde kontrolü, rota boyunca 1 m açıklık ve 0,25 m duruş bölgesinde 1,30 m açıklık standartları uygulanır. Hareket yalnızca doğrulanmış `FollowPath` üzerinden yürür.

## Varış ve ölçümler

İstek isteğe bağlı `"victim":{"id":"victim-01","xy":[3.0,4.0]}` alabilir. Gövde rotasının kazazede tahminiyle arasında 1,80 m emniyet mesafesi aranır. Gözlem durağının hedefe uzaklığı 2,05–2,30 m olmalıdır. `verify-arrival TASK_ID --evidence BULGU.json`, güvenilen algılama üreticisinden gelen kanıtı durağa varışla ilişkilendirir. Belgede `task_id`, `victim_id`, `frame:"map"`, `confirmed:true` ve `observations` alanları vardır. Her gözlem `stamp_ns` (ROS sim zamanı), `xy` ve `robot_pose:[x,y,yaw]` içerir. Aynı durağa ait iki ayrı zaman damgası, 15 saniyelik pencere, beklenen kimlik ve geometri doğrulanır. Görüntü kanıtı üretimi algılama tarafına aittir.

Rapor 0,1 s aralıklarla gerçekleşen simülasyon pozu, sapma, SLAM açıklığı alt sınırı ve en yakın geçerli LiDAR dönüşünü kaydeder. `min_slam_clearance_lower_m` ve `min_nearest_lidar_return_m` ayrı metriklerdir. LiDAR dönüşü sensör merkezinden ölçülür. `cancel_to_confirmed_stop_s` Supervisor iptal kaydından 0,5 s kararlı duruşun doğrulanmasına kadar olan süreyi içerir. Otomatik Nav2 iptallerinde ölçüm, iptal isteğinin gönderildiği anda başlar.

## Sevde ile ortak sürümü kontrol etme

```bash
/usr/bin/python3 config_fingerprint.py --repo ~/RESCUE-UGV-sim \
  --world /tam/yol/rescue_thermal_world_optimized_v1.sdf
```

Çıktıyı `config_reference.json` ile karşılaştırın. Bu referansta wheel separation 0,7600 m ve TF zinciri `map → rescue_ugv/odom → rescue_ugv/chassis`. SDF, SLAM/Nav2 yapılandırması, odom TF ve güvenlik köprüsü hash'leri birlikte karşılaştırılır. Aktif ROS parametrelerini eşitlemeden önce iki makinedeki dosya farklarını inceleyin.
