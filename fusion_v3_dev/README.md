# RESCUE-VLA

**Çok Modlu Görsel-Dil-Eylem Tabanlı Otonom Arama Kurtarma Sistemi**

> Geliştirme durumu: Araştırma prototipi. Algılama ve öğrenilebilir karar mimarisi geliştirme testlerinde doğrulanmıştır. VLA eğitimi, güvenli hareket ve uçtan uca görev doğrulaması devam etmektedir.

## Proje hakkında

RESCUE-VLA, afet ve enkaz ortamlarında kazazede adaylarının havadan belirlenmesi, kara robotuyla incelenmesi, üç boyutlu konumlarının tahmin edilmesi ve güvenli biçimde raporlanması amacıyla geliştirilen bir robotik yapay zekâ sistemidir. RGB, termal ve derinlik görüntülerini, LiDAR verilerini, Türkçe görev komutlarını ve mekânsal hedef hafızasını bir Vision-Language-Action (VLA) mimarisiyle birleştirmeyi hedefler.

T3 Gemstone O1 hedef platformu gözetilerek kompakt, öğrenilebilir ve ölçülebilir bir Edge AI mimarisi tasarlanmaktadır.

## Sistem mimarisi

```mermaid
flowchart TD
    A[Hava RGB / termal / derinlik] --> C[Hava YOLO ve aday çıkarımı]
    B[Kara RGB / termal / derinlik] --> D[Kara YOLO ve Fusion V3]
    C --> E[Hava-kara hedef ilişkilendirme]
    D --> E
    E --> F[Mekânsal hafıza]
    A --> G[Görsel kodlayıcılar]
    B --> G
    H[Türkçe görev komutu] --> I[Dil kodlayıcısı]
    F --> J[Multimodal Cross-Attention]
    G --> J
    I --> J
    J --> K[GRU zamansal hafıza]
    L[Robot durum bilgisi] --> K
    K --> M[Eylem ve hedef skorları]
    M -.-> N[Bağımsız güvenlik denetimi]
    O[LiDAR ve derinlik] --> N
    N -.-> P[Nav2 ve robot hareketi]
```

Kesikli bağlantılar henüz uçtan uca doğrulanmamış hedef entegrasyonlarıdır. Kalıcı hedef kimliği prototipi ayrıca geliştirilmiştir; zamansal policy ağına tam entegrasyonu beklemektedir.

## Algılama ve sensör füzyonu

- Kara YOLO V2 ve V3 modelleri ile RGB tabanlı kazazede aday tespiti.
- Hava YOLO modeli ve termal bölge çıkarımı ile geniş alan gözlemi.
- RGB, termal ve derinlik kanıtlarının birleştirilmesi.
- Derinlik projeksiyonu, 3B gözlem yüzeyi tahmini ve voxel takibi.
- Hava ve kara adaylarının geçici mekânsal ilişkilendirilmesi.
- RGB desteği olmayan termal adayların araştırılabilir hipotez olarak korunması.

### Algılama modellerinin raporlanan sonuçları

| Metrik | Kara V2 | Kara V3 | Hava 640 | Hava (sabit kazazedeler hariç) |
|---|---:|---:|---:|---:|
| Precision | %69,3 | %76,8 | %68,0 | %54,3 |
| Recall | %16,7 | %77,2 | %88,9 | %81,8 |
| F1 | %26,9 | %77,0 | %77,0 | %65,3 |
| mAP50 | %33,8 | %80,8 | %87,6 | %69,8 |
| mAP50–95 | %20,1 | %62,0 | %75,6 | %49,0 |

Bu değerler algılama ekibinin teslim raporlarından alınmıştır. Kara modellerinde farklı confidence/NMS eşikleri kullanılmıştır; ortak eşiklerde bağımsız değerlendirme gereklidir. İnsan biçimli cansız nesnelerde yanlış pozitiflerin azaltılması üzerinde çalışılmaktadır.

Kendi sabit geliştirme sahnemizde V2 ve V3 füzyonu aday üretmiş; üç hava termal adayının tamamı RGB kutularıyla eşleşmiştir (IoU: %96,98, %95,37, %89,22). Bu tek benzersiz görsel örnek genel doğruluk ölçümü değildir.

## Öğrenilebilir VLA mimarisi

| Bileşen | Parametre | Açıklama |
|---|---:|---|
| Vision Encoder | 40.464 | Altı bağımsız RGB/termal/derinlik kodlayıcısı, 252 görsel token |
| Language Encoder | 51.648 | UTF-8 Türkçe görev kodlayıcısı, 160 bayt sınırı |
| Spatial Memory Encoder | 6.080 | 27 özellik, 16 aday yuvası |
| Multimodal Cross-Attention | 72.896 | 4 attention head, 64 boyutlu temsil |
| Action ve Target Head | 12.871 | 5 eylem, 16 hedef ve NO_TARGET |
| Temporal ve Robot State | 59.648 | GRU, 64 boyutlu gizli durum, robot durum kodlama |
| **Toplam** | **243.607** | **951,59 KiB FP32 parametre belleği** |

Model boyutuna YOLO ağırlıkları ve çalışma belleği dahil değildir. VLA ağırlıkları henüz uzman davranışlarıyla eğitilmemiştir.

| Eylem | Açıklama |
|---|---|
| EXPLORE | Enkaz alanını keşfet |
| VERIFY | Kazazede adayını doğrula |
| APPROACH | Hedefe güvenli mesafeye kadar yaklaş |
| REPORT | Kazazede bilgilerini raporla |
| STOP | Hareketi durdur |

`NO_TARGET` hedef seçilmediğini ifade eder; STOP veya bilinmeyen eğitim etiketi değildir. Eksik etiketler eğitim sırasında ayrı tutulur. Model yüksek seviyeli görev skorları üretir, doğrudan tekerlek hızlarını kontrol etmez.

## Performans ölçümleri

Ubuntu 24.04 / WSL2 geliştirme bilgisayarında, CPU için dört iş parçacığı ve NVIDIA RTX 3050 Laptop GPU ile elde edilen medyan hesaplama süreleri:

| Modül | CPU | RTX 3050 |
|---|---:|---:|
| Vision Encoder | 8,410 ms | 4,122 ms |
| Language Encoder | 0,293 ms | 0,757 ms |
| Spatial Memory | 0,072 ms | 0,590 ms |
| Cross-Attention | 0,964 ms | 1,293 ms |
| Bütünleşik kodlayıcı | 8,266 ms | 4,984 ms |
| Policy V1 | 8,295 ms | 6,184 ms |
| Temporal Policy V1 | Raporlanmadı | 17,185 ms |

Bu ölçümler YOLO çıkarımı, veri aktarımı, tokenizasyon, mekânsal ön işleme ve navigasyonu kapsamaz. Gemstone üzerinde ölçülmüş tam sistem gecikmeleri değildir.

## Geliştirme doğrulaması

| Deney | Sonuç |
|---|---:|
| Kara multimodal veri işleme | 120/120 |
| Hava gözlemi | 8/8 |
| Güvenlik gölge değerlendirmesi | 120/120 |
| Zaman eşleştirilmiş multimodal kayıt | 6/8 |
| Benzersiz birleşik görsel girdi | 1 |
| Uzman eylem etiketi | 0 |
| Veri eşleştirme birim testi | 4/4 |
| Arzu füzyon birim testi | 5/5 |
| Cross-Attention yazılım testi | 11/11 |
| Policy V1 yazılım testi | 15/15 |
| Temporal Policy V1 yazılım testi | 17/17 |
| Kalıcı hedef hafızası sentetik testi | 12/12 |

Eşleşen altı kayıtta simülasyon zaman damgası farkı 0 ms olarak raporlanmıştır. Bu fiziksel donanım senkronizasyonu kanıtı değildir. Sabit sahnede 1.255 benzersiz voxel içeren hedef temsili ve üç hedef kimliği korunmuştur. Hareketli robotta geometrik kayıt ve kimlik doğruluğu henüz doğrulanmamıştır.

Yazılım testleri tensör uyumluluğu, maskeleme, sayısal kararlılık, nedensellik ve gradyan akışını kontrol eder. Öğrenilmiş karar doğruluğunu veya görev başarısını ölçmez.

## Bağımsız güvenlik

Safety Shadow V1; LiDAR, derinlik, sensör güncelliği ve ön koridordaki engel kanıtlarını değerlendirir. Sabit geliştirme koşusunda 120/120 değerlendirmede engel nedeniyle STOP önermiştir. Modül salt okunurdur; motor komutu yayımlamaz ve hareket yetkisi vermez. Watchdog, Collision Monitor ve Nav2 ile güvenli görev yürütme entegrasyonu ayrıca doğrulanmalıdır.

## Dosya yapısı

| Dosya / grup | Görev |
|---|---|
| `fusion_v3.py`, `fusion_v3_regression.py`, `replay_v3.py` | Sensör füzyonu ve offline regresyon |
| `live_multimodal_v1.py`, `live_multimodal_v2.py` | Canlı kara algılama |
| `localization_v1_replay.py`, `localization_v2_replay.py`, `voxel_tracker_v2.py` | 3B konumlandırma ve voxel takibi |
| `aerial_candidates_v1.py`, `aerial_preflight_v1.py` | Hava aday çıkarımı ve sensör kontrolleri |
| `air_ground_memory_v1.py`, `arzu_fusion_replay_v1.py` | Hava-kara ilişkilendirme ve YOLO füzyonu |
| `live_tf_preflight.py` | TF ve sensör kontrolleri |
| `depth_guard_probe_v1.py`, `depth_guard_overlap_v2.py`, `safety_shadow_v1.py` | Güvenlik gözlem prototipleri |
| `vla_capture_join_v1.py`, `vla_dataset_v1.py` | Zaman eşleştirme ve veri yükleme |
| `vla_vision_v1.py`, `vla_language_v1.py` | Görsel ve dil kodlayıcıları |
| `vla_spatial_memory_v1.py`, `vla_cross_attention_v1.py` | Mekânsal hafıza ve multimodal attention |
| `vla_policy_v1.py`, `vla_temporal_policy_v1.py` | Eylem/hedef tahmini ve zamansal hafıza |
| `vla_target_memory_v1.py` | Kalıcı hedef kimliği prototipi |
| `*.json` | Geliştirme raporları ve boş uzman etiketleme şablonu |

## Kurulum ve tekrar üretilebilirlik

Geliştirme ortamı: Python, PyTorch, NumPy, OpenCV, Pillow, ONNX Runtime, ROS 2 Jazzy, Gazebo Harmonic, Nav2, SLAM Toolbox ve TF2.

Bu klasör bir geliştirme anlık görüntüsüdür; tek başına tam simülasyon kurulumu değildir. Canlı testler mevcut dünya dosyaları, sensör köprüleri, kamera kalibrasyonları ve TF yapılandırmasını gerektirir. Offline çıkarım testleri ilgili kayıt arşivlerini, model ağırlıklarını ve Arzu'nun `edge_pipeline.py` yardımcı kodunu gerektirir. Bunlar paylaşım izni ve bağımlılık denetimi tamamlanmadan bu anlık görüntüye eklenmemektedir.

`fusion_v3_dev` klasöründe çalıştırılabilen örnek birim testleri:

```bash
python -u vla_capture_join_v1.py --self-test
python -u arzu_fusion_replay_v1.py --self-test
python -u vla_target_memory_v1.py --self-test
```

İlgili ham kayıt klasörü ve replay raporu yerel olarak mevcutsa örnek model testi:

```bash
python -u vla_temporal_policy_v1.py \
  --capture vla_capture_20261209_234816 \
  --replay ARZU_FUSION_REPLAY_V1.json \
  --device cpu --threads 4 --out VLA_TEMPORAL_CPU.json
```

## Geliştirme yol haritası

- [x] Kara ve hava algılama prototipleri
- [x] Sabit sahnede multimodal füzyon, 3B yüzey tahmini ve hedef ilişkilendirme
- [x] Eşzamanlı veri toplama ve veri kalitesi denetimi
- [x] Öğrenilebilir VLA ve zamansal policy mimarisi
- [x] Kalıcı hedef kimliği ve güvenlik gölge prototipleri
- [ ] Kalıcı hedef hafızasının policy modeline bağlanması
- [ ] İlk ortamda güvenli hareket ve otonom kazazede bulma
- [ ] İkinci bağımsız ortamda aynı görevlerin doğrulanması
- [ ] Başarılı uzman eylem ve hedef etiketlerinin toplanması
- [ ] VLA eğitimi, kural tabanlı referans ile karşılaştırma ve ablasyon deneyleri
- [ ] Bütünleşik ONNX dışa aktarma ve Gemstone performans doğrulaması

Öncelikli başarı ölçütü, robotun iki farklı enkaz ortamında güvenli şekilde keşif yapması, kazazedeyi bulması ve doğrulayıp konumunu raporlamasıdır. Mevcut prototip bu uçtan uca başarıyı henüz kanıtlamamıştır.
