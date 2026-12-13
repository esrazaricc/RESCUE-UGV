RESCUE-VLA — BÜTÜNLEŞİK NAVİGASYON GELİŞTİRME PAKETİ / 13.12.2026
Gazebo simülasyonu içindir. Fiziksel robotta kullanım veya 3/3 ulaşım garantisi yoktur.

KURULUM — mevcut çalışan A7 oturumu ve robot duruşu korunur:
cd ~/fusion_v3_dev
mkdir -p rescue_final
unzip -o /mnt/c/Users/Esra/Downloads/RESCUE_VLA_BUTUNLESIK.zip -d rescue_final
set -o pipefail
bash rescue_final/run_final.sh 2>&1 | tee ~/rescue_final_live.log

Varsayılan önceki rapor: persistent_mission_runs/20261213_064456/MISSION_REPORT.json
A7'nin orijinal STATE.json, MISSION_REPORT.json, snapshot_05/capture/MAP_REPORT.json
ve yeni canlı konum/TF/clock/harita doğrulanmadan hareket yoktur. A6'nın belgelenmiş
son kısa-transit raporundan da --resume-mission PATH ile devam edilebilir.
Yeni simülasyon oturumu gerekiyorsa: aynı başlatma adımları, ardından
bash rescue_final/run_final.sh --fresh
--fresh eski oturumun devamı değildir. Aynı oturum parametresi kullanıcının
beyanıdır; ROS clock+pose denetimi tam kriptografik oturum kimliği değildir.

İÇERİK
- rescue_mission_final.py: A7 kalıcı ROS runtime, global graph öncelikli planlama,
  A7 engellenmiş görev migrasyonu, aynı hedef/konum kanıtı, hareket öncesi gerçek
  ComputePathToPose + FollowPath, mevcut MapGuard / Watchdog / Collision Monitor.
- mission_graph_policy.py: bilinen haritanın tüm erişilebilir bileşeninde arama;
  görünür frontier, tüm aday kazazedeler için bilinen alan yaklaşma noktası,
  güvenli kısa prefix, dünya koordinatında kalıcı uzak duruş hedefi ve transit
  geçmişi. Eski ziyaretler otomatik yasak değildir; yeni rota doğrulanmalıdır.
- rescue_heading_audit.py: yönelime bağlı 8-yönlü offline lattice geometri analizi.
  Bu Nav2 Smac State Lattice eklentisinin kendisi DEĞİLDİR. NavFn/RPP canlı kalır.
- rescue_verify_observer.py: 2.3 m hava hipotezi yakınına ulaşıldığında, robot
  güvenli durduktan sonra mevcut Arzu runtime ile 12 RGB/termal/depth gözlemi.
  Model dosyası ve tracking_config.json mevcut kurulumdan okunur; paket bunları
  içermez. Görüntü toplama başarılı olsa da semantik ilişkilendirme ve 1.8–2 m
  fiziksel varış henüz tamamlanmış sayılmaz. arrived_count=0 korunur.
- test*.py, TEST_FINAL.txt: 141 çevrimdışı test, 22 yeni. 119 önceki test (bazı
  eski sentetik fixture'lar), gerçek A4/A5/A6 arşivleriyle de koşturuldu. Yeni
  A7 migrasyon testleri sentetik rapor şekliyle; gerçek JSON yalnızca WSL'de mevcut.
- FINAL_REAL_REPLAY.json, replay_final.py: A6 sekiz gerçek harita + son duruş
  replay. Son duruş haritası son kısa hareketten ÖNCE kaydedilmiştir. Son duruş
  için 9 uzak hedef, 27 güvenli öneri prefix'i, 22 pozitif frontier örneği.
  Son A7 haritası bu paketi hazırlarken verilmemiştir, bu nedenle test edilmedi.
- A7_GEOMETRY_DIAGNOSTIC.json: eski geometri duyarlılık analizi; fiziksel-only
  profil hareket yetkisi değildir.

KORUNAN GÜVENLİK SINIRLARI
1 m rota açıklığı, 1.30 m gerçek duruş açıklığı, .25 m terminal bölge yarıçapı,
1.8 m hedef standoff, .15 m TF etkisi, .25 m rota sapması, 6 m Nav2 rota,
6.5 m odometri seyahat sınırı ve tüm yaşam döngüsü/graph/idle denetimleri.
Gevşek eski RESCUE_SIM_ROUTE_V63, ESCAPE_V64, BACKUP modları kapalı.
Yeni karar parametreleri: 3.2 m tercih edilen segment, 5.5 m aday prefix üst
sınırı, 4.5 m ray mesafesi (scan.range_max ile sınır), .32 m global örnekleme,
minimum 5 yeni sınır hücresi, 14 hop/site, 64 tamamlanmış site, 100 m graph
hareket bütçesi (son segment sınırı nedeniyle 6.5 m ek tolerans), 20 segment,
6 hedef değişimi/yeniden planlama sınırı. Bunlar deneysel politika, kanıtlanmış
fiziksel güvenlik garantisi değildir. Harita grafiği her snapshot'ta yeniden
hesaplanır; geçmiş edge'ler yalnızca gözlem geçmişidir, sürüş yetkisi değildir.

YORUM
GLOBAL_GRAPH_DIAGNOSTIC: global planlama istatistiği; motor hareket izni değil.
GLOBAL_GRAPH_PROGRESS: doğrulanmış ara hareket ve hedef hafızası güncellemesi.
GROUND_EVIDENCE_CAPTURED_REQUIRES_ASSOCIATION: yakın algı kanıtı, varış değil.
NO_VERIFIED_FORWARD_PREFIX: mevcut bilgi ve güvenlik kısıtlarıyla rota yok.
STOP_SESSION_REQUIRED: yeni hareket başlatma, önce oturumu kontrol et.

BİLİMSEL DAYANAK / UYARLAMA
Yamauchi (1997) frontier: https://doi.org/10.1109/cira.1997.613851
GBPlanner: https://github.com/ntnu-arl/gbplanner_ros
TARE: https://github.com/caochao39/tare_planner
FAR: https://arxiv.org/abs/2110.09460
REP-105: https://www.ros.org/reps/rep-0105.html
Nav2 Smac Planner: https://docs.nav2.org/configuration/packages/configuring-smac-planner.html
GLIDE: https://arxiv.org/abs/2509.14210
SayCan: https://proceedings.mlr.press/v205/ichter23a.html
Bu çalışmaların algoritmik fikirleri kullanıldı; paket doğrudan bu projelerin
uyarlamasını veya tam uygulamasını içermez. Global graph saf bilinen grid
Dijkstra tabanlıdır; gerçek bilgi kazanımı ölçümü, sürekli graph optimizasyonu,
Smac canlı entegrasyonu, hassas yakın yaklaşma ve 3/3 kazazede doğrulaması,
Sahra VLA, Gemstone ve World2 testleri henüz tamamlanmadı.
