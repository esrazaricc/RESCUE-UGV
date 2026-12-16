# RESCUE-UGV / VLA — Development status / Geliştirme durumu

**Snapshot / Arşiv tarihi:** 2026-12-16

## Türkçe

RESCUE-UGV, enkaz ortamlarında hava ve kara sensörlerinden gelen bilgileri birleştiren, Türkçe görev komutlarını değerlendiren ve güvenlik denetimli otonom keşfi araştıran bir robotik araştırma projesidir. T3 Gemstone Challenge kapsamında ARM64 üzerinde çıkarım deneyleri de gerçekleştirilmiştir.

### Mimari

```mermaid
flowchart TD
    A[Hava RGB / Thermal / Depth] --> P[Algılama ve füzyon]
    B[Kara RGB / Thermal / Depth] --> P
    P --> M[Mekânsal ve zamansal bellek]
    L[Türkçe görev komutu] --> V[VLA karar önerisi]
    M --> V
    V -. araştırma entegrasyonu .-> S[Bağımsız Supervisor]
    E[SLAM / frontier / deterministik planlama] --> S
    C[LiDAR / TF / STOP / Watchdog] --> S
    S --> N[Nav2 / Gazebo]
    N -. sensör geri beslemesi .-> P
```

Kesikli bağlantılar araştırma hedeflerini gösterir; sürekli kapalı çevrim VLA kontrolü doğrulanmış değildir.

### Kaynak haritası

| Alan | Depodaki konum | Kapsam |
|---|---|---|
| Algılama ve adaptif füzyon | [Kaynak arşivi](../experiments/development_snapshot_2026_12_16/sources/) | Arzu, RGB/termal/derinlik, adaptif pilotlar |
| VLA ve bellek | [Fusion V3](../fusion_v3_dev/), [Masked V2](../experiments/vla_masked_v2/) | Eğitim, ONNX, dil, maskeleme, temporal/spatial bellek |
| Gemstone | [Deney raporları](../experiments/development_snapshot_2026_12_16/evidence/gemstone/) | ARM64, benchmark, replay ve canlı anlık veri |
| Navigasyon ve güvenlik | [Global navigasyon](../rescue_global_final/), [R193](../experiments/r19_3/) | Rota, frontier, alternatif plan, STOP ve Supervisor |
| Simülasyon | [Dünyalar](../sevde_delivery/worlds/), [Başlatıcılar](../Sevde_Simulasyon_Yonetimi_v4/) | Gazebo, ROS 2 Jazzy, Nav2 |
| Sürüm arşivi | [Manifest](../experiments/development_snapshot_2026_12_16/manifest.tsv) | Seçili kaynak sürümleri, kanıtlar ve hariç tutulan dosyalar |

### Deneylerin durumu

- R109: tek canlı anlık sensör aktarımında altı modalite akışı ve 0 ms zaman damgası farkı gözlendi.
- R109.2: üç hava kazazede adayı, 24 geçerli bellek özelliği ve beş VLA çağrısında ortalama 119,54 ms model çıkarımı. Algılama/füzyon yaklaşık 7,972 s; bu değerler sürekli görev gecikmesi değildir.
- R113.1: yerel deterministik otonom keşifte 1,371 m odometri ilerlemesi, doğrulanmış duruş ve alternatif plan. Tam görev başarısı değildir.
- R193: planlama ve sabit konumda kayıt doğrulama deneyi; hareket yetkisi verilmedi.
- Adaptif füzyon, güven skoru istatistiksel kalibrasyonu, bağımsız hareketli konumlandırma ve tam üç kazazedeli kapalı çevrim görev için ek doğrulama gereklidir.
- Sevde'nin 100 STOP kaydının tamamı bu arşivde doğrulanmış değildir.

### Yeniden üretilebilirlik ve güvenlik

Bu arşiv tek bir test edilmiş dağıtım değildir. Kaynak sürümleri korunur; model ağırlıkları, ham veri setleri, aktif görev kilitleri ve bazı bağımlılıklar dahil değildir. Kullanım öncesi ilgili sürümün README, bağımlılık ve simülasyon kontrolleri incelenmelidir. STOP kilidi silinerek, güvenlik eşikleri düşürülerek veya doğrulanmamış konumlar kullanılarak hareket başlatılmamalıdır. Bu sonuçlar gerçek dünya dağıtım güvenliği kanıtı değildir.

## English

RESCUE-UGV investigates aerial/ground multimodal perception, Turkish-language vision-language-action (VLA) proposals, and safety-supervised autonomous exploration in simulated disaster environments. ARM64 inference experiments were conducted as part of T3 Gemstone Challenge.

The repository preserves historical research versions, perception and fusion pilots, camera/coordinate calibration, VLA training and memory, deterministic exploration, alternative navigation planning, and independent STOP supervision. The source map above links to the relevant modules and the versioned manifest.

### Evidence and limitations

- R109: six sensor streams in a live snapshot with zero observed timestamp skew.
- R109.2: three aerial victim candidates, 24 valid memory features, mean model-only latency of 119.54 ms across five calls; perception/fusion took approximately 7.972 s. These are not closed-loop mission timings.
- R113.1: 1.371 m of odometry travel during local deterministic exploration, followed by a verified stop and an alternative plan. This is not mission completion.
- R193: plan-only and stationary registration evidence, with no motion authorization.
- Learned adaptive fusion integration, statistical confidence calibration, independent moving registration and continuous three-victim closed-loop mission completion require further validation. The full 100-record STOP dataset is not verified in this snapshot.

This is a research archive, not a unified, deployment-ready runtime. Model weights, raw datasets, live interlocks and some dependencies are excluded. Review module-specific instructions, license/attribution and dependencies before reuse. Do not bypass safety interlocks. No real-world deployment safety claim is made.
