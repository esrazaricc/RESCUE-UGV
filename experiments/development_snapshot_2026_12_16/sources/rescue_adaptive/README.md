# RESCUE ADAPTIVE · Üç etaplı Gazebo deneyi

Bu paket WSL Ubuntu 24.04, ROS 2 Jazzy, Gazebo, NumPy ve mevcut ~/rescue_ugv kurulumunu kullanır. Robot, harita kaynakları, watchdog ve Nav2 dosyaları o projeden okunur. Yalnızca simülasyon içindir. Aynı ROS alanı ve Gazebo bölümünde başka bir deney açık bırakmayın.

## Çalıştırma

    source /opt/ros/jazzy/setup.bash
    cd ~/rescue_adaptive
    /usr/bin/python3 -m unittest -v
    bash run.sh --execute-sim

Sadece plan denemesi için son satır yerine bash run.sh plan kullanın. Bu seçenek sonraki rotaların başlangıcını önceki planlanan duruş kabul eder. Hareketli koşuda her rota güncel pozdan tekrar hesaplanır. İlk uygun plandan sonra GIT yazın. CANLI PANEL adresini tarayıcıda açın ve Sesi aç düğmesine basın. Uyarılar yereldir. ENTER ile Gazebo kapanınca panel de kapanır.

## Deneyin sınırları

Kaynak dünya dosyası değişmez. Her koşuda runs altında test.sdf oluşturulur. Üç kişi de bu kopyada deney konumlarına taşınır. 01 ve 03 beton perde ve döşeme arkasına taşınır. 02 önceki göçük altında kalır. Görünürlük hesabı yalnızca eklenen göçük geometrisini kullanır. Özgün uzak konumlara erişim, tüm alanı keşif veya görüntüden kişi tanıma bu deneyin kapsamı dışındadır.

Statik harita ve hedef kimlikleri SDF kaynaklıdır. Her duruş hedef merkezinden 2 m uzaktadır. Önce statik koridorlar, sonra Nav2 planları denetlenir. Her duruş için bir hareket komutu gönderilir. Düz geçiş uygun değilse sistem bir ara duruş arar. Ara duruşta alarm verilmez. Son bakış noktası için uygun plan yoksa sıradaki kişi denenir. Ara duruş planlanamazsa görev durur. Hareket, zaman, TF veya duruş hatasında görev durur. Sadece sensör kanıtı yetersizse REVIEW kaydıyla sonraki etaba geçilir.

Onay için odometri duruşu, Gazebo konum kontrolü (duruş hatası en çok 20 cm, kişi merkezine 1.8–2.2 m), görüntü alımı süresince en çok 3 cm yer değişimi ve beş eşzamanlı RGB, termal, derinlik örneğinin en az dördünde tutarlı sıcak bölge ve mesafe gerekir. Bu ölçüm simülasyondaki konumu destekler. Tek başına insan kimliği kanıtı sağlamaz.

## Sonuç

Her koşunun result.json dosyası görev durumunu, alerts.jsonl onayları içerir. victim_01, victim_02, victim_03 klasörlerinde plan, hareket günlükleri ve alınabilen görüntüler bulunur. COMPLETE üç onay, PARTIAL eksik görev, HALT durdurulan görev anlamına gelir. Plan testinde PLAN_OK yalnızca planı ifade eder. Çalışma sonunda Windows Downloads dizini varsa KANIT_*_adaptive03.zip kaydedilir.

İlk teşhiste MULTI_SUMMARY satırına, sonra ilgili kişinin motion/result.json veya plan0/result.json kaydına bakın. Başlangıçta hata olursa terminaldeki LOG dizininde start.log dosyasına bakın. Birim testleri gerçek robot hareketi başlatmaz.

## Rota seçimi

routes.py statik haritada başlangıçtan ulaşılabilen alanı belirler. Hedefin 2 m çevresinde 1 derecelik aralıklarla 360 yönü inceler. Açıklığa bakan ±16 derece içindeki uygun duruşlardan en fazla üçünü seçer. Kısa rotalarda doğrudan geçiş reddedilirse tek bir ara duruşla güvenli geçiş arar. Bu durumda iki bölüm de hareketten önce Nav2 ile planlanır. Ara noktadan sonra ikinci bölüm güncel konumdan tekrar planlanır. Ara duruş ve alternatifler otomatik seçilir. Nav2 farklı bir yol üretebilir. Bu sürüm bilinmeyen kişileri bağımsız algılamaz.

ON_KONTROL.png referans geometrinin şemasıdır. Varsa yerel dosya farkları nedeniyle sonuç değişebilir. Doğrulama için kendi koşunuzun scene.json ve result.json dosyalarını kullanın.

## Duruş hassasiyeti deneyi

precision.py yalnızca bu simülasyonun controller_server sürecinde general_goal_checker.xy_goal_tolerance değerini okur. 8 cm üzerinde ise 8 cm yapar. Daha sıkı bir değer varsa korur. Geri okuyarak doğrulamadan harekete izin vermez. Kalıcı YAML dosyalarını değiştirmez. WORLD_POSE kontrolü 20 cm olarak kalır. Bu deney odometri kaymasını düzeltmez. Nav2 daha yakın durmaya çalışırken ilerleme zaman aşımı olasılığı vardır. precision.json eski ve yeni ayarı, result.json gerçek duruş hatasını kaydeder. Gerçek Gazebo sürüşünde sonuç henüz bilinmiyor.

## Sağ uç deneyi

İlk iki hedef PRECISE sürümündeki konumlarını korur. Üçüncü hedef X 13,682 m ve Y −7,650 m konumundadır. Koridor açmak için sadece deney kopyasında a1_extra_part_12, a1_main_part_05, a1_main_part_02, a2_rubble_20 ve a1_main_part_03 taşınır. Ötelemeler scene.json içinde shifts altında yazılıdır. Orijinal SDF korunur.

12 metreden uzun doğrudan geçilemeyen rotalarda corridor.py engel mesafesine göre ağırlıklandırılmış bir grid üzerinde Dijkstra araması yapar ve yolu ara duruşlara böler. Önce Nav2 tüm bölümleri planlar. Sürüşte her bölüm yeniden planlanır. Ara duruşlarda kazazede uyarısı verilmez. VIA_WORLD_POSE konum kontrolünün başarısız olduğunu belirtir. Uzun yol nedeniyle biriken odometri hatası bu kontrolü tetikleyebilir. Ön kontrol için bash run.sh plan kullanılabilir. Sürüş için bash run.sh --execute-sim çalıştırılır. İki komut ayrı Gazebo oturumları başlatır.

## ADAPTIVE deneyi

RIGHT ile aynı test dünyası, aynı 3 hedef ve 20 cm Gazebo duruş sınırı kullanılır. İlk iki hedefin rotası korunur. Yeni risk.py en dar kesitlere göre inceleme sırası çıkarır. Bu sıralama kazazede triyajı değildir. 5 m üzerindeki geometrik bölümlere ek bir duruş arar. 5 m, önceki 4,68 m başarılı ve 6,48 m başarısız bölümler arasından seçilmiş deney parametresidir. İstatistiksel olarak doğrulanmış bir eşik değildir. Yeni duruşta en az 1,525 m ızgara açıklığı ve iki bağlantıda geçerli yol gerekir. Adaylar arasında en uzun alt bölümü kısaltan tercih edilir. Nav2'nin gerçek yolu daha uzun olabilir. Bu değişiklik konum tahminini sıfırlamaz. Ek duruşlar hatayı artırabilir. risk.json ve result.json üzerinden aynı konumlardaki hataları karşılaştırın. Eski 3. ara nokta yeni 4. ara noktadır.

Varışta mevcut 5 karelik kontrol korunur. Ardından shadow.py 15 saniyeye kadar bekleyerek en fazla 16 eşzamanlı görüntü üçlüsünü ve odometriyi yerel kaydeder. Bu ilave bekleme deney süresini etkiler. V6 robotu yönetmez. Ek kayıt hatası V6 KAYIT satırına yazılır. Aynı koşuda Gazebo konum kontrolü devam eder.

## V6 kayıtlarını çevrimdışı denemek

Arzu'nun V6 klasörü ve o paketin Python bağımlılıkları gereklidir. ROS ortamından ayrı, ONNX Runtime kurulu Python ile çalıştırın. V6 yüklendikten sonra aşağıdaki komutta iki yolu kendi konumlarına göre belirtin.

    python replay_v6.py /tam/yol/ARZU_PERCEPTION_RUNTIME_V6 /tam/yol/koşu_klasörü

Her duruş ayrı bir izleyici ile başlar. Çıktı victim_XX/v6_output.jsonl dosyasına yazılır. Script ROS komutu vermez. Harita doğrulamasını True yapmaz. Kalıcı kimlik ve map doğruluğu testi için kesintisiz kayıt gerekir. 12 kare veya 2 saniye sağlanamadığında varış ölçümü yetersiz olabilir. Kayıtlar tek başına bağımsız etiketli veri kümesi oluşturmaz. ONNX uçtan uca deneme bu pakette doğrulanmadı.
