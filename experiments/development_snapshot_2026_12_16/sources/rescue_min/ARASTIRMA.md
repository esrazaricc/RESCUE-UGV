# RESCUE'da bilinen koordinata erişim

## Karar

İlk deneyde kazazede kimliğini ve haritayı bilinen girdi kabul et. Sırayla hedef geometrisi, plan, hareket, duruş, derinlik doğrulaması ve en son algıyı ölç. Bu sıralama bir hata olduğunda hangi varsayımın bozulduğunu ayırır. Doğrudan mevcut enkaza tek hedef göndermek, hedef hücresi ve koridor henüz bilinmiyorsa aynı teşhisi sağlamaz.

## 14 Aralık koşusunun kanıtı

Kaynaklar RESCUE_TF_STOP_TESHIS.txt, 20261214_005008 terminal kaydı, Sevde_Simulasyon_Yonetimi_v4 arşivi, eski RESCUE_MAP_AUDIT_KANIT(4) ve rescue_thermal_world_near_verify_fixture_v1.sdf. Son üç kaynak tarihsel referanslardır. Aktif WSL dosyalarının bire bir kopyası oldukları doğrulanmadı.

| Kesinti | İstenen simülasyon zamanı | Mevcut son TF | Fark | Bir önceki LiDAR uyarısındaki damga |
|---|---:|---:|---:|---:|
| 1 | 287,280 | 287,200 | 80 ms | 287,200 |
| 2 | 318,060 | 318,000 | 60 ms | 318,000 |
| 3 | 346,300 | 346,200 | 100 ms | 346,200 |

RPPPathHandler, rescue_ugv/odom ile map arasında robot pozunu dönüştüremedi. Clock testi 73 örnekte 73 ilerleme gördü. Bu sonuç, TF verisinin her kontrol adımında hazır olduğunu garanti etmez. Aynı zamanlardaki LiDAR uyarıları bir korelasyon. Gecikmenin kaynağı sürücü, köprü, SLAM, zaman damgası politikası ya da işlemci çizelgelemesi olabilir. 60–100 ms, sorgulanan damgalar arasındaki farktır. Bu değerlerden doğrudan bekleme süresi hesaplanamaz.

İlk iki duruş bölgesinde engele alt sınır 2,155 ve 1,125 m. Son duruşta 1,283 − 0,25 = 1,033 m. Gerekli 1,10 m'den 6,7 cm eksik. final_idle_verified robotun hareketsizliğini gösteriyor. terminal_stop.verified ise konum açıklığı. Kodu bu iki sonuç için ayrı tutuyoruz.

Kayıtlı hedefin world XY değeri (−8,555, 10,762), son map XY değeri (4,248, 11,975). Bu fark genel bir sabit öteleme olarak kullanılmaz. Son poz (3,899, 0,949) için üç aday aşağıdadır. Eski maps/rescue_map.pgm dosyasında çözünürlük 0,08 m, başlangıç (−2,178, −9,401), boyut 158×256. Aynı koordinat çerçevesini varsayarak yapılan karşılaştırma yalnızca arşivin yeterliliğini sınar.

| Açı | Yaklaşık duruş XY | Arşiv pikseli |
|---|---|---|
| 0° | 4,185 / 9,976 | 205, bilinmeyen |
| +45° | 5,617 / 10,517 | 205, bilinmeyen |
| −45° | 2,790 / 10,606 | 205, bilinmeyen |

Kayıtlı hedef haritanın kuzey sınırının ötesinde. Duruş noktaları sınırın içinde olsa bile çevresi bilinmeyebilir. Eski harita aynı dünya ve kayıtla doğrulanmadan rota kanıtı olarak kullanılmaz. Gerçek denemede go.py kararı canlı /map üzerinden verir.

## Kaynak karşılaştırması

1. [Nav2 örnek istemci](https://github.com/ros-navigation/navigation2/blob/main/nav2_simple_commander/nav2_simple_commander/example_nav_to_pose.py) tek hedef, geri bildirim ve sonuç mantığını gösteriyor. Ana dal ile Jazzy API farklılıkları olabildiği için bu pakette doğrudan [Jazzy NavigateToPose](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_msgs/action/NavigateToPose.action) ve [ComputePathToPose](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_msgs/action/ComputePathToPose.action) arayüzleri kullanılıyor. BasicNavigator'ın AMCL başlangıç varsayımlarını taşımıyoruz.
2. [Nav2 Jazzy davranış ağacı](https://docs.nav2.org/jazzy/getting_started/nav2_behavior_trees/trees/nav_to_pose_recovery/) bir NavigateToPose isteğinin planlama, takip ve kurtarma içerebildiğini gösteriyor. Dış supervisor, frontier ve özel global graf çağrılmıyor. Nav2'nin dahili global planlayıcısı ve kurulu davranış ağacı yerinde kalıyor. Üç aday sınırı üç fiziksel manevra garantisi sağlamaz.
3. [FollowPath.action](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_msgs/action/FollowPath.action) 102 kodunu TF_ERROR olarak tanımlar. [RPP kaynak kodu](https://api.nav2.org/nav2-jazzy/html/nav2__regulated__pure__pursuit__controller_2src_2path__handler_8cpp_source.html) robot pozunu TF tamponu üzerinden dönüştürür. [Benzer Nav2 bildirimi](https://github.com/ros-navigation/navigation2/issues/3101) aynı hata ailesine örnektir, bu kurulumun nedeni için kanıt değildir.
4. [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) restamp_tf ile tarama zamanı veya güncel zaman seçimini açıklar. Eski audit dosyasında restamp_tf false, transform_publish_period 0,02 s, transform_timeout 0,2 s. Aktif değerler doğrulanmalı. Dönüşümü yeni damgayla tekrar yayımlamak ölçümü yenilemez. Bu repo damgaları veya toleransları değiştirmez.
5. [NavFn](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/planners_plugins/configuring_navfn/) ve [Costmap](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/costmap_2d/) belgeleri bilinmeyen alanın temsilini ve planlayıcının o alana girme kararını ayırıyor. Aktif planlayıcının NavFn olduğu varsayılmadı. Bu nedenle yalnızca geçerli planla yetinmeyip /map üzerindeki ilk rotayı da kontrol ediyoruz. İstemci denetimi Nav2'nin sonraki yeniden planlamalarını kapsamaz.
6. [Collision Monitor](https://docs.nav2.org/rolling/tutorials/general_tutorials/using_collision_monitor/using_collision_monitor/) hız zincirindeki son Nav2 kontrolüdür. Yerel köprü ve watchdog daha sonra Gazebo'ya çıkış verir. Inflation maliyetleri, ani engel kontrolü ve duruş alanı birbirinin yerine kullanılamaz. Hiçbir mevcut YAML veya hız sınırı değiştirilmedi. Yeni kontrol /map üzerinde ihtiyatlı bir geometrik yaklaşımdır. Önceki supervisor ile eşdeğer değildir.
7. [Map Server](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/map_server/configuring_map_server/) ve [Nav2 simülasyon örneği](https://github.com/ros-navigation/navigation2/blob/main/nav2_bringup/launch/tb3_simulation_launch.py) sabit harita ile başlamak için referans oldu. TurtleBot dosyalarını doğrudan almak robot geometrisini, sensör isimlerini ve güvenlik zincirini değiştirirdi. Kendi SDF'nizden oda üretilmesinin nedeni bu.
8. [The Marathon 2](https://arxiv.org/abs/2003.00368) Nav2 planlama, denetim ve kurtarma mimarisinin bağlamını veriyor. [Regulated Pure Pursuit for Robot Path Tracking](https://arxiv.org/abs/2305.20026) takip kontrolünü inceliyor. Bu koşudaki TF istisnası tek başına yeni bir yol takip algoritması seçmeyi gerektirmiyor.
9. [ObjectNav Revisited](https://arxiv.org/abs/2006.13171) hedefe yakınlık ile görevin başarı ölçütünün önceden tanımlanmasını ele alıyor. Burada kalan XY mesafesi, son yönelim, duruş ve görünen yüzey derinliği ayrı değerlendirilir. Bu protokol bir ObjectNav benchmark sonucu değildir.

## İki günlük deney defteri

| Sıra | Tek değişiklik | Devam koşulu |
|---|---|---|
| 1. gün A | Statik oda, yalnız plan | PLAN_OK, sent=0 |
| 1. gün B | Aynı oda, hareket açık | sent=1, POSE_DEPTH_CONSISTENT, yaklaşık 2 m kaldı |
| 1. gün C | Parametreleri değiştirmeden iki tekrar | 3/3 başarı veya ilk tekrarlanan hata |
| 2. gün A | Aynı odada SLAM profili | Aynı ölçüt, TF_AGE_MS ve nav2.log karşılaştırması |
| 2. gün B | Enkaz, sabit ve doğrulanmış yakın map hedefi | Önce PLAN_OK, sonra hareket ve mesafe kontrolü |
| 2. gün C | Güncel İHA hedefini kullan | Hedef ve yol biliniyorsa dene, aksi halde harita eksikliği olarak kaydet |

Statik başarısızsa SLAM ayarıyla oynama. İki profil de 102 verirse odom → chassis, zaman kaynağı ve controller loglarını karşılaştır. Yalnız SLAM başarısızsa map → odom yaşını, tarama damgalarını ve aktif parametreleri incele. Ayrı launch dosyalarının başka farkları olabileceği için yalnız SLAM'ı suçlama. Plan yoksa tolerans artırma. Tam harita veya daha yakın, bilinen bir hedef gerekir. Görüntü doğrulanmıyorsa önce görüntü yönüne ve maskeye bak.

## Doğrulama sınırı

Python testlerinde geometri, noktalar arası örnekleme, derinlik kodlamaları, oda üretimi ve taklit edilmiş ROS cevapları kontrol edildi. Arşivdeki yakın test SDF'si ile XML ve PGM üretimi de denendi. Bu son kontrolde mesh yol kontrolü için boş yer tutucu kullanıldı, mesh görüntülenmedi. Canlı Jazzy, DDS, Gazebo, model fiziği ve gerçek WSL launch dosyaları bu ortamda çalıştırılmadı. Geliştirme sırasında ROS çalışması için başarı oranı ölçülmedi.
