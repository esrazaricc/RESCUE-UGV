# RESCUE Min · ROS 2 Jazzy / Gazebo

Mevcut RESCUE projesine eklenen simülasyon deneyi. Tek görev istemcisi `go.py`. `scene.py` ve `room.sh` sadece izole deneyi kurar. Kurulum için colcon gerekmez. Gerçek robotlarda kullanma.

## İlk çalıştırma

Ubuntu 24.04 WSL terminalini kullan. Kurulu Jazzy, Gazebo, ros_gz_bridge, Nav2 (map_server ve lifecycle_manager dahil), tf2_ros, python3-numpy ve mevcut proje gerekli. SDF, OBJ, Nav2 parametreleri ve watchdog kodu yerel projeden okunur. Üstteki model dosyalarını kopyalamaz veya değiştirmez. WSL belleğini paylaşmamak için önce diğer simülasyonunu normal şekilde kapat. ROS alanı 73 ve Gazebo bölümü rescue_min_73 boş olmalı.

```bash
cd ~/rescue_min
/usr/bin/python3 -m unittest -v
bash room.sh static
```

İlk komutlar kaynak projeyi değiştirmez. Son komut bir oda başlatır, harita ile üç adaya sırayla bakar, ilk geçerli rotada PLAN_OK yazar ve odayı kapatır. Hareket hedefi göndermez. Watchdog ve köprü çalışırken sıfır hız mesajları görülebilir. PLAN_OK için başlangıçta kalan mesafe yaklaşık 4 m olmalıdır.

```bash
bash room.sh static --execute-sim
```

Bu komut aynı odayı sıfırdan başlatır ve plan kontrolünün ardından hareketi etkinleştirir. İlk aday (2, 0), hedef merkezi yaklaşık (4, 0). Kamera 0,36 m önde. İdeal merkez derinliği yaklaşık 1,64 m, modelin görünen yüzeyi daha yakın olabilir. Kamera gövdeye paralel, 320×240 ve görüntü ekseni yatay kabul edilir. Bu koşullar orijinal robotun victim_depth_camera tanımından gelir.

Başarılı koşuyu iki kez daha tekrarla. Ardından tek değişken olarak konumlandırma ve harita kaynağını değiştir.

```bash
bash room.sh slam --execute-sim
```

Her çağrı ayrı süreç gruplarında kendi bileşenlerini başlatır ve çıkarken yalnızca o grupları kapatır. Ctrl+C ile iptal iste. İptal onayı alınamazsa sonraki denemeye geçme. Başka bir oturumun hız komutlarını bu alana bağlama.

## Yerel proje sözleşmesi

- Varsayılan kök `~/rescue_ugv`. Farklıysa RESCUE_PROJECT_ROOT değişkenini ayarla.
- Varsayılan kaynak `sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf`. Gerekirse RESCUE_WORLD_FILE değişkeninde mutlak dosya yolu ver. Aynı dizin yapısında kurulu victim mesh dosyası gerekli.
- Kök altında `scripts/safety_watchdog_v2.py` ve `rescue_nav2_jazzy_integration` kullanılır. Bu klasörde scripts/rescue_odom_tf.py, scripts/rescue_nav2_watchdog_bridge.py, launch/rescue_navigation_launch.py, config/rescue_nav2_params_rpp.yaml ve SLAM deneyi için launch/rescue_nav2_low_lidar_rpp.launch.py beklenir.
- Statik odada map_server, map → rescue_ugv/odom sabit özdeş dönüşümü ve mevcut odometri rölesi kullanılır. Yalnızca sıfır başlangıçlı odada geçerlidir. Kayma ve sürüklenmeyi düzeltmez. SLAM deneyi ayrı oturum açar. İki dönüşüm yayıncısını aynı anda başlatma.
- Oda var olan SDF'den robotu, zemini ve victim_01 modelini alır. Enkazı ve İHA'yı kaldırır. Dört duvar ve bunlarla eşleşen PGM ekler. Mesh orijininden gövde merkezine yaklaşık 0,886 m ofset, önceki victim_01 ölçümünden türetilmiştir. Bu bir kalibrasyon sahnesidir.
- Clock için doğrulanan CLOCK QoS kullanılır. Hız zinciri Nav2 → Collision Monitor → rescue_nav2_watchdog_bridge → rescue_safety_watchdog_v2 → Gazebo. İstemci hız komutu yayımlamaz. Orijinal supervisor'ın bütün doğrulamaları taşınmadı.

## Enkazda tek hedef

Önce yönetim betiğin ile normal enkaz simülasyonunu ve çalışır clock köprüsünü başlat. Bu işlemi ham koordinat doğrulaması tamamlanmış, robotun durduğu ve başka görev olmayan yeni bir oturumda yap. Yeni oturumun map koordinatlarını kullan. Odayı başlatan kabuk kendi ortamını değiştirir, çağıran terminalin ROS_DOMAIN_ID değerini değiştirmez.

```bash
source /opt/ros/jazzy/setup.bash
cd ~/rescue_min
read -rp 'Güncel map X Y (metre) > ' X Y
/usr/bin/python3 go.py "$X" "$Y"
```

PLAN_OK ve hedef kaydı doğruysa aynı oturumda aşağıdaki komut hareket gönderir. Kontroller tekrar çalışır.

```bash
/usr/bin/python3 go.py "$X" "$Y" --execute-sim
```

SDF world veya TARGET.json world_xyz doğrudan girilmez. Hedef son geçerli AERIAL_TARGET_MAP çıktısından ya da ölçülmüş world → map dönüşümünden gelmeli. Arşivdeki değerleri yeni dünyaya sabitleme. Komuta x ve y verilmesi yalnızca koordinat sözleşmesidir. Burada yeni bir İHA tespiti yapılmaz.

## Sonuçlar

Her görevde runs altındaki result.json tek satırlık SUMMARY bilgisini içerir. remaining_m robot merkezi ile verilen hedef arasındaki düz mesafe, depth_m ise kameranın optik eksenindeki ölçümdür. sent sadece NavigateToPose sayısıdır. events.jsonl her adayı, Nav2 kodunu ve örneklenen TF yaşını tutar. Oturum başlatılamazsa start.log ve diğer loglara bak. Özetleri yazdırmak için

```bash
/usr/bin/python3 - <<'PY'
from pathlib import Path
import json
for f in sorted(Path('runs').glob('*/result.json')):
    x=json.loads(f.read_text())
    print(f.parent.name,x['result'],'kalan_m',x.get('remaining_m'),'depth_m',x.get('depth_m'),'sent',x.get('sent'))
PY
```

| Sonuç | Anlamı ve sonraki tek kontrol |
|---|---|
| PLAN_OK | Planlama başarılı, henüz hareket yok |
| POSE_DEPTH_CONSISTENT | Nav2 başarılı, duruş, poz ve merkez derinliği tutarlı. Kazazede kimliği kanıtlanmadı |
| NO_VALID_GOAL | CANDIDATE ve PATH satırlarında bilinmeyen alan, kenar, açıklık ya da rotayı kontrol et |
| PREFLIGHT | DIAGNOSTIC satırında bad_topic, tf, plan, nav ve alınan konulara bak |
| START_STOP_REVIEW / STOP_REVIEW | Başlangıç veya son bölgeyi incele. Hareketi otomatik tekrarlama |
| NAV_FAILED_102 / PLAN_FAILED_202 | TF_AGE_MS ve nav2.log içindeki istenen ve mevcut zamanları karşılaştır |
| DEPTH_MISMATCH / DEPTH_MISSING | Poz başarılı olsa bile mesafe doğrulanmadı. Kamera yönünü ve derinlik görüntüsünü incele |
| STARTUP_OR_RUNTIME_INCOMPLETE | start.log, gz.log, nav2.log, gate.log ve watchdog.log içinden ilk hatayı bul |

**Sınırlar.** Hedefe yüzünü dönmüş robot için en fazla üç aday üretilir. Ön kontrol /map verisini ve ComputePathToPose sonucunu kullanır. Asıl NavigateToPose sunucusu kendi davranış ağacında tekrar planlayabilir. Geçerli aday bulunmazsa keşfe geçilmez. Merkezdeki başka cisim de derinlik testini geçebilir. Enkazda kimlik doğrulaması için sonraki aşamada senkron RGB tespiti ile hizalı derinlik gerekir. Bu sürüm araç kontrol güvenliği sertifikası veya uçtan uca başarı kanıtı sunmaz.
