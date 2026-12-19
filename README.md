# RESCUE-UGV

## Son Güncelleme — R71.4 (19 Aralık 2026)

Gerçek ONNX VLA, kalıcı görev hafızası ve
canlı hedef uygunluk mekanizması entegre edilmiştir.

| Test | Sonuç |
|---|---|
| Canlı ONNX çıkarımı | 48/48 |
| Aday sıralama kararlılığı | 10/10 |
| Kalıcı aday hafızası | 8 aday |
| Canlı seçime uygun aday | 6 |
| İki görüşlü eşleşme | 5 |
| Hareket yetkisi | Kapalı |

Yarı otonom navigasyon ve operatör onay mekanizması
Sahra tarafından geliştirilecektir.

[R71.4 Teknik Dokümantasyonu](integration/r71/README.md)



## Son Guncelleme - R66 (19 Aralik 2026)

ESRA VLA modeli, ROS 2 ve Gazebo ortamindan gelen
canli kara RGB, termal ve derinlik goruntuleriyle
ONNX tabanli karar uretmektedir.

| Test | Sonuc |
|---|---|
| ONNX Replay | 10/10 |
| Canli VLA cikarimi | 22/22 |
| Cikarim suresi | 10.62 - 29.77 ms |
| Calisma modu | Shadow Mode |
| VLA hareket yetkisi | Kapali |

R66 surumunde otomatik VLA baslatma, sensor koprusu
ve Sevde izleme paneli entegrasyon kodu eklenmistir.

Hava-kara fuzyonu, temporal hafiza ve VLA tabanli
otonom navigasyon gelistirme asamasindadir.

[R66 Teknik Dokumantasyonu](integration/r66/README.md)


### Vision-Language-Action Tabanlı Otonom Arama ve Kurtarma Robotu

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-blue)
![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-green)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900)
![Status](https://img.shields.io/badge/Durum-Geliştirme_Aşamasında-yellow)

## Proje Hakkında

RESCUE-UGV, afet sonrası enkaz ortamlarında otonom keşif,
kazazede tespiti ve konumlandırma gerçekleştirmek amacıyla
geliştirilen yapay zekâ tabanlı bir insansız kara aracı
(Unmanned Ground Vehicle) projesidir.

Proje, Vision-Language-Action (VLA) yaklaşımını robotik
navigasyon, çoklu sensör füzyonu, bilgisayarlı görü ve aktif
algılama yöntemleriyle birleştirmektedir.

Robotun önceden bilinmeyen bir ortamda doğal dilde verilen
görev komutlarına göre hareket etmesi, çevresini haritalaması,
potansiyel kazazedeleri araştırması ve elde ettiği kanıtları
raporlaması hedeflenmektedir.

Sistem ROS 2 Jazzy ve Gazebo Harmonic tabanlı fiziksel
simülasyon ortamında geliştirilmektedir.

## T3 Gemstone Challenge – Edge AI

RESCUE-UGV projesi, Türkiye Teknoloji Takımı Vakfı
(T3 Vakfı) tarafından düzenlenen **T3 Gemstone Challenge – Edge AI**
yarışması kapsamında geliştirilmektedir.

Proje ile yarışmaya başvuru gerçekleştirilmiştir.

Proje kapsamında aşağıdaki bileşenlerin T3 Gemstone O1
geliştirme kartına entegre edilmesi hedeflenmektedir:

- Vision-Language-Action (VLA) tabanlı karar mekanizması
- RGB, termal ve derinlik sensör füzyonu
- Gerçek zamanlı kazazede tespiti
- Semantik aday hafızası
- Aktif algılama ve otonom görev yönetimi
- Edge AI tabanlı yerel model çıkarımı

Temel hedef, afet sonrası enkaz ortamlarında bulut
bağlantısına ihtiyaç duymadan çevresini algılayabilen,
karar üretebilen ve otonom arama gerçekleştirebilen
bir insansız kara aracı geliştirmektir.

Mevcut geliştirme ve doğrulama çalışmaları ROS 2 ve
Gazebo simülasyon ortamında sürdürülmektedir.

T3 Gemstone O1 üzerinde model optimizasyonu, donanım
entegrasyonu ve performans doğrulaması sonraki
geliştirme aşamalarını oluşturmaktadır.

## Projenin Amacı

- Doğal dil koşullu otonom robot kontrolü
- Bilinmeyen enkaz ortamlarının sistematik keşfi
- RGB, termal kamera ve derinlik verilerinin füzyonu
- Yerde yatan ve kısmen örtülmüş kazazedelerin tespiti
- Kazazede adaylarının üç boyutlu konumlandırılması
- Semantik aday hafızasının oluşturulması
- Aktif algılama ve güvenli gözlem noktası seçimi
- Engel farkındalığı ve güvenli otonom navigasyon
- Farklı enkaz senaryolarına genellenebilir arama sistemi

## Sistem Mimarisi

```mermaid
flowchart TD
    A[Doğal Dil Görev Komutu] --> B[VLA Modeli]

    C[RGB Kamera] --> D[Rotation-Aware YOLO]
    E[Termal Kamera] --> F[Termal Aday Tespiti]
    G[Depth Kamera] --> H[Derinlik Analizi]

    D --> I[Multimodal Sensor Fusion]
    F --> I
    H --> I

    I --> J[Semantik Aday Hafızası]
    I --> K[3B Konumlandırma]

    L[360 Derece LiDAR] --> M[SLAM ve Costmap]

    B --> N[Otonom Görev Yöneticisi]
    J -. Geliştirme .-> N
    K -. Geliştirme .-> N
    M --> N

    N --> O[Frontier Exploration]
    N --> P[Panorama Scanner]
    N -. Geliştirme .-> Q[Active View Planning]

    O --> R[Nav2 ve MPPI]
    P --> R
    Q --> R

    R --> S[Collision Monitor]
    S --> T[Safety Watchdog]
    T --> U[RESCUE-UGV]

    K --> V[Kazazede Konum Raporu]
```

## Temel Bileşenler

### 1. Vision-Language-Action (VLA)

Görsel bilgiler, doğal dilde verilen görev komutları ve çevre
durumu kullanılarak hareket kararları üretilmektedir.

Mevcut VLA mimarisi:

- Görsel özellik çıkarımı
- Dil koşullu görev niyeti analizi
- Çevre durumunun değerlendirilmesi
- Hareket aksiyonu tahmini
- Nav2 hedef seçimine yönsel katkı

Mevcut aksiyon uzayı:

| Aksiyon | Açıklama |
|---|---|
| ILERI | İleri yönde keşif tercihi |
| SOLA | Sol yönde keşif tercihi |
| SAGA | Sağ yönde keşif tercihi |
| DUR | Hareketi durdurma ve yeniden değerlendirme |

Örnek görev komutu:

> Enkaz alanında kazazede ara.

VLA modeli doğrudan motor hızlarını kontrol etmemektedir.
Üretilen kararlar navigasyon ve güvenlik katmanları üzerinden
değerlendirilmektedir.

Üst seviye semantik görev muhakemesi geliştirme aşamasındadır.

### 2. Rotation-Aware YOLO

Standart insan tespit modellerinin yerde yatan kazazedeleri
algılamada yaşayabileceği sorunları azaltmak amacıyla çok açılı
görüntü çıkarımı uygulanmaktadır.

Görüntüler aşağıdaki açılarda analiz edilmektedir:

- 0 derece
- 90 derece
- 270 derece

Tespit edilen bounding box koordinatları orijinal görüntü
referansına dönüştürülmekte ve örtüşen tespitler IoU tabanlı
birleştirme yöntemiyle filtrelenmektedir.

YOLO11n modeli ve CUDA hızlandırmalı çıkarım kullanılmaktadır.

### 3. Termal Görüntü İşleme

Termal kamera verileri kullanılarak insan vücut sıcaklığıyla
uyumlu potansiyel kazazede adayları belirlenmektedir.

Uygulanan yöntemler:

- 16-bit termal görüntü işleme
- Sıcaklık eşikleme
- Morfolojik filtreleme
- Connected Component Analysis
- Termal bölge segmentasyonu
- Zamansal aday takibi
- RGB tespitleriyle geometrik eşleştirme

Termal tespitler tek başına kesin kazazede doğrulaması olarak
kabul edilmemektedir.

### 4. RGB-D ve Termal Sensör Füzyonu

RGB, termal ve derinlik kameralarından elde edilen bilgiler
zaman damgaları üzerinden eşleştirilmektedir.

Kazazede adayları aşağıdaki kanıtlarla değerlendirilmektedir:

- RGB insan tespit güven skoru
- Termal sıcaklık dağılımı
- Bounding box örtüşme oranı
- Ardışık karelerde tespit tutarlılığı
- Geçerli derinlik piksel oranı
- Derinlik dağılımının güvenilirliği

Güvenilir olmayan derinlik ölçümleri kesin kazazede mesafesi
olarak kullanılmamaktadır.

### 5. Üç Boyutlu Kazazede Konumlandırması

Kamera iç parametreleri ve derinlik bilgisi kullanılarak
termal adayların üç boyutlu konumları hesaplanmaktadır.

Koordinat dönüşüm zinciri:

```text
Görüntü piksel koordinatları
             |
             v
Kamera iç parametreleri + Derinlik
             |
             v
Kamera referansında 3B koordinat
             |
             v
Robot referans sistemi
             |
             v
TF2 koordinat dönüşümü
             |
             v
SLAM harita referansında 3B konum
```

Konumlandırma mekanizması kontrollü simülasyon senaryosunda
test edilmiştir. Farklı senaryolardaki mutlak konum hatasının
ölçülmesi devam etmektedir.

### 6. Semantic Memory

Robotun hareket sırasında gördüğü termal adayların kamera
görüşünden çıktıktan sonra da saklanabilmesi için konumsal
aday hafızası geliştirilmiştir.

Hafızada saklanan bilgiler:

- Kalıcı aday kimliği
- Gözlem anındaki robot konumu
- Harita referansında aday görüş yönü
- Termal sıcaklık
- Görsel tespit güven skoru
- Derinlik kanıtı
- Gözlem sayısı
- Aday doğrulama durumu

Mevcut sürüm gözlemlerin kaydedilmesini sağlamaktadır.
Hafıza tabanlı aktif navigasyon entegrasyonu devam etmektedir.

### 7. Active Perception ve Panorama Scanner

Robotun yalnızca hareket ettiği yönü değil, çevresindeki
farklı görüş açılarını da inceleyebilmesi amacıyla sistematik
panorama tarama mekanizması geliştirilmektedir.

- 45 derecelik gözlem adımları
- Sekiz farklı kamera görüş yönü
- Senkronize RGB-D ve termal gözlemler
- LiDAR tabanlı dönüş güvenliği
- Görsel kapsama haritası
- Next Best View yaklaşımı
- Kazazede adayına yönelik aktif gözlem

İlk panorama gözlemi doğrulanmış olup tam 360 derece
taramanın bütünleşik testleri devam etmektedir.

### 8. Otonom Navigasyon

ROS 2 Nav2 navigasyon altyapısı kullanılmaktadır.

Navigasyon bileşenleri:

- SLAM Toolbox
- Frontier Exploration
- Nav2 Global Planner
- MPPI Controller
- Global ve Local Costmap
- Velocity Smoother
- Collision Monitor
- Görsel bilgi kazancı tabanlı hedef seçimi
- Rota boyunca engel açıklığı kontrolü

Hedef seçimi sırasında bilinmeyen alan kazancı, görsel
bilgi kazancı, hedef mesafesi, ziyaret geçmişi ve VLA
yön tercihleri değerlendirilmektedir.

### 9. Güvenlik ve Recovery Mekanizmaları

Robotun hareket sırasında güvenliğini sağlamak amacıyla
çok katmanlı bir kontrol mimarisi geliştirilmiştir.

- Tahminli çarpışma kontrolü
- Robot gövde geometrisi tabanlı hareket denetimi
- Sensör güncelliği kontrolü
- ROS 2 bağlantı doğrulaması
- Güvenli hız sınırlaması
- Kontrollü geri çekilme
- Küçük açılı dönüşlerle recovery
- Alternatif rota üretimi
- Güvenli duruşun odometri ile doğrulanması

Bu mekanizmalar deneysel simülasyon güvenlik katmanlarıdır.
Gerçek donanım üzerinde güvenlik doğrulaması yapılmamıştır.

## Kullanılan Teknolojiler

| Teknoloji | Kullanım Alanı |
|---|---|
| Python | Yapay zekâ ve görev kontrolü |
| ROS 2 Jazzy | Robotik yazılım altyapısı |
| Gazebo Harmonic | Fiziksel simülasyon |
| PyTorch | Derin öğrenme ve VLA |
| Ultralytics YOLO | İnsan tespiti |
| OpenCV | Görüntü işleme |
| NumPy | Sayısal hesaplama |
| NVIDIA CUDA | GPU hızlandırma |
| Nav2 | Otonom navigasyon |
| MPPI | Yerel hareket kontrolü |
| SLAM Toolbox | Haritalama |
| TF2 | Koordinat dönüşümleri |
| URDF / SDF | Robot ve ortam modelleme |
| Linux / WSL2 | Geliştirme ortamı |

## Simülasyon Ortamı

Sistem, afet sonrası enkaz ortamlarını temsil eden Gazebo
dünyalarında geliştirilmektedir.

Simülasyon bileşenleri:

- Enkaz yığınları
- Yıkılmış yapı modelleri
- Dar geçiş alanları
- Fiziksel engeller
- Yerde yatan kazazede modelleri
- Termal özellikleri tanımlanmış nesneler
- İnsansız kara aracı
- RGB, Depth, termal kamera ve 360 derece LiDAR

Kazazedelerin gerçek dünya koordinatlarının arama
algoritmasına verilmemesi temel tasarım ilkelerindendir.

## Deneysel Sonuçlar

### Kontrollü Kazazede Algılama Testi

| Performans Metriği | Sonuç |
|---|---:|
| YOLO tespit güven skoru | %81,08 |
| Termal-RGB bounding box IoU | %88 |
| Ölçülen medyan sıcaklık | 35,25 °C |
| Sensör zaman farkı | 0 ms |
| Zamansal doğrulama | 8/8 kare |
| Geçerli derinlik piksel oranı | %99,6 |
| Termal maskeli medyan derinlik | 2,43 m |

### Otonom Navigasyon Testi

| Performans Metriği | Sonuç |
|---|---:|
| Kat edilen toplam yol | 20,898 m |
| Başarıyla tamamlanan hedefler | 10/12 |
| Hedef tamamlama oranı | %83,33 |
| Kontrollü geri çekilme | 25,6 cm |
| Güvenli duruş doğrulaması | Başarılı |

Bu sonuçlar belirli simülasyon deneylerinden elde edilmiştir.
Genel model doğruluğu veya tüm senaryolardaki görev başarı
oranı olarak değerlendirilmemelidir.

Tam enkaz ortamında uçtan uca otonom kazazede bulma henüz
başarıyla doğrulanmamıştır.

## Proje Dizin Yapısı

```text
RESCUE-UGV/
├── rescue_final_integration/
│   ├── victim_detector_live.py
│   ├── rotation_detector.py
│   ├── victim_fusion_gate.py
│   ├── victim_depth_evidence.py
│   ├── thermal_detector.py
│   ├── thermal_fusion.py
│   ├── thermal_localizer.py
│   ├── thermal_priority.py
│   ├── thermal_view_planner.py
│   ├── semantic_memory.py
│   ├── panorama_scanner.py
│   ├── active_observer.py
│   ├── micro_recovery.py
│   ├── backup_recovery.py
│   ├── victim_approach.py
│   └── final_supervisor.py
├── rescue_nav2_jazzy_integration/
│   ├── config/
│   └── launch/
├── sevde_delivery/
│   ├── models/
│   └── worlds/
├── scripts/
│   └── safety_watchdog_v2.py
├── assets/
├── config/
├── models/
├── worlds/
├── tests/
├── rescue_nav2_otonom_arama.py
├── rescue_gorev_dongusu.py
├── rescue_final_baslat.sh
├── rescue_tam_otonom_baslat.sh
└── README.md
```

## Geliştirme Ortamı

- Ubuntu 24.04
- Windows Subsystem for Linux 2
- ROS 2 Jazzy
- Gazebo Harmonic
- NVIDIA GeForce RTX 3050
- Python sanal ortamı
- CUDA destekli PyTorch

## Kurulum ve Çalıştırma

Proje ROS 2, Gazebo, Python bağımlılıkları, simülasyon
modelleri ve eğitilmiş model ağırlıkları gerektirmektedir.

Mevcut kaynak kod deposunda büyük eğitim veri setleri,
model ağırlıkları, sanal ortamlar ve deney kayıtları
boyut nedeniyle paylaşılmamaktadır.

Bu nedenle yalnızca depoyu klonlamak, sistemin tamamını
çalıştırmak için yeterli değildir.

Bağımlılıkların standartlaştırılması ve yeniden üretilebilir
kurulum dokümantasyonunun hazırlanması devam etmektedir.

## Geliştirme Yol Haritası

- [x] Gazebo enkaz simülasyon ortamı
- [x] ROS 2 sensör entegrasyonu
- [x] SLAM tabanlı haritalama
- [x] VLA hareket karar mekanizması
- [x] Rotation-Aware YOLO
- [x] Termal kamera entegrasyonu
- [x] RGB-D ve termal sensör füzyonu
- [x] Kontrollü 3B konumlandırma testi
- [x] Safety Watchdog
- [x] Recovery mekanizmaları
- [x] Semantic Memory ilk sürümü
- [x] Panorama Scanner ilk sürümü
- [ ] Tam 360 derece panorama doğrulaması
- [ ] Hafıza tabanlı aktif kazazede araştırması
- [ ] Üst seviye semantik VLA görev yönetimi
- [ ] Uçtan uca otonom kazazede bulma
- [ ] Farklı enkaz ortamlarında genelleme testleri
- [ ] Gerçek robot platformuna entegrasyon

## Araştırma Alanları

- Embodied Artificial Intelligence
- Vision-Language-Action Models
- Autonomous Robotics
- Active Perception
- Multimodal Sensor Fusion
- Semantic Mapping
- Search and Rescue Robotics
- Next Best View Planning
- Safe Autonomous Navigation

## Proje Durumu

Bu proje ekip çalışması kapsamında geliştirilen,
araştırma ve geliştirme aşamasındaki deneysel bir
otonom robotik sistemdir.

Mevcut geliştirme süreci simülasyon ortamında devam etmektedir.

---

## V5.3 — Aerial-Ground Fusion and Autonomous Navigation

**Status:** Active research and development.

RESCUE-UGV is an autonomous robotic search and rescue research
platform integrating aerial reconnaissance, ground robot
navigation, multimodal perception and safety-aware decision making.

### Implemented Features

- Native Gazebo aerial RGB-D camera integration.
- RGB-D and ground odometry synchronization.
- Aerial-ground coordinate fusion.
- Dual-map safety-aware route planning.
- Adaptive autonomous segment selection.
- Automatic bounded replanning.
- Precision terminal navigation.
- Stationary post-stop verification.
- Dynamic costmap monitoring.
- Watchdog and Collision Monitor integration.
- Fail-closed safety policies.
- Rejection of stale and inconsistent sensor measurements.

### Experimental Results

| Metric | Result |
|---|---:|
| V5.3 offline regression tests | 42/42 passed |
| Regression test execution time | 0.166 s |
| Earlier live navigation net displacement | 5.37 m |
| Earlier staging position error | 17.71 cm |
| Global stop clearance | 1.211 m |
| Local stop clearance | 1.247 m |
| RGB-Depth timestamp difference | 0 ms |

Live navigation metrics were obtained during earlier V4-V5.2
experiments. Unified V5.3 live validation is pending.

### Safety Constraints

| Parameter | Value |
|---|---:|
| Maximum localization disagreement | 0.15 m |
| Minimum global/local stop clearance | 1.15 m |
| Minimum aerial stop clearance | 1.27 m |
| Stage acceptance radius | 0.20 m |
| Maximum navigation segments | 20 |
| Maximum bounded replans | 2 |

### Regression Testing

Run from aerial_ground_fusion/v53:

    python -m unittest -v test_v4 test_v5 test_v51 test_v53

### Technology Stack

ROS 2 Jazzy, Gazebo Harmonic, Nav2, SLAM Toolbox,
Python, NumPy, OpenCV, RGB-D cameras, LiDAR,
thermal imaging and sensor fusion.

### Development Roadmap

- [x] Aerial-ground localization
- [x] Multi-segment autonomous navigation
- [x] Dynamic safety monitoring
- [x] Bounded automatic replanning
- [x] Adaptive safe goal selection
- [x] Precision terminal navigation
- [x] Stationary verification policy
- [x] 42 offline regression tests
- [ ] Unified V5.3 live mission validation
- [ ] Automated simulation session management
- [ ] RGB-thermal-depth victim confirmation
- [ ] Reliable 3D victim localization
- [ ] Full VLA mission integration
- [ ] Autonomous victim approach

### Limitations

The current navigation system uses a precomputed aerial map
for the configured simulation environment.

Stage-region arrival does not constitute victim detection
or successful rescue.

This project is a simulation research prototype and has not
been validated as a physical rescue robot controller.

### System Architecture

```mermaid
flowchart TD
    A[Aerial RGB-D Camera] --> C[Aerial-Ground Fusion]
    B[Ground Odometry] --> C
    C --> D[Global Route Planning]
    E[LiDAR and SLAM] --> F[Nav2 Costmaps]
    D --> G[Dual-Map Safety Validation]
    F --> G
    G --> H[Adaptive Segment Selection]
    H --> I[Nav2 Controller]
    I --> J[Watchdog and Collision Monitor]
    J --> K[Ground Robot]
    K --> L[Stationary Sensor Verification]
    L --> M[Stage Verification]
```


## RESCUE-VLA research update (2026-12-08)

[Architecture, code and recorded evaluation results](vla_research/2026-12-08/README.md). Simulation-only research: V3 completed two guarded rotations; the rescue task remains incomplete. V4 recovery changes have offline tests only. The temporal policy awaits expert trajectories.


## Edge AI and Temporal VLA research (2026-12-08)

[Gemstone O1, temporal model, expert trajectories and geometry audit](vla_research/2026-12-08-edge-temporal/README.md). On-board RGB and multimodal inference verified; large-world safe route and trained temporal action policy remain open.
