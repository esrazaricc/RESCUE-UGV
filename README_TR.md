# Rescue-UGV Görev Düzeltmesi V2

Önceki otomatik görev, robotu mevcut yönünün arkasındaki 2 metre uzakta bir hedefe yönlendirdi. Rapordaki `TIMEOUT_CANCEL_REQUESTED` başarı değildir ve iptalin kesinleştiğini de kanıtlamaz. Bu güncelleme tek başına tamamlanmış arama-kurtarma sistemi değildir.

- Hedefleri mevcut robot yönüne göre 0,50–1,00 m aralığında ve en fazla ±0,35 radyan çevresinde arar.
- Hareket başlamadan önce Nav2 lifecycle düğümlerini, Watchdog hareket zincirini ve mevcut aksiyonun boşta olduğunu kontrol eder.
- Harita çevresi bilinmeyen ve işaretli engelleri test eder; rota uzunluğu aşırı uzunsa reddeder.
- Hareketi izler; süre veya ilerleme sınırı aşılırsa iptal ister, aksiyon sonucunu bekler ve onaysız iptali başarılı göstermez.
- Raporla terminal sonuçlarını eşler; `SUCCEEDED` sonucunda son hedef hatasını da kontrol eder.
- Robotun daha hızlı gideceğini veya engel geçişinin güvenli olduğunu garanti etmez. Gazebo ve LiDAR koruması aktif tutulmalıdır.

## Kullanım

ZIP dosyasını Windows İndirilenler klasörüne kopyalayın ve WSL içinde:

```bash
cd ~/rescue_ugv
cp rescue_ugv_hizli_paket/rescue_mission.py rescue_ugv_hizli_paket/rescue_mission.py.pre_v2
unzip -o /mnt/c/Users/Esra/Downloads/rescue_ugv_gorev_duzeltme_v2.zip -d .
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python3 rescue_ugv_hizli_paket/rescue_mission.py
```

Bu komut yalnızca rota planlar ve rapor kaydeder. Uygun rota bulunursa, mevcut Nav2 hedefinin bitmiş ve robotun durmuş olduğundan emin olarak `python3 rescue_ugv_hizli_paket/rescue_mission.py --navigate` komutuyla kısa hareket testi yapılabilir.

Raporlar `runs/rescue_demo/mission_v2_*.json` altındadır.

<!-- RESCUE-DEVELOPMENT-20261216-BEGIN -->
## Geliştirme arşivi — 16 Aralık 2026

Sürümlenmiş araştırma arşivi; multimodal algılama, adaptif füzyon pilotları, kalibrasyon, Türkçe VLA eğitimi ve belleği, ARM64 Gemstone deneyleri, otonom keşif ve bağımsız güvenlik denetimini kapsar. [Güncel mimari ve deney durumu](docs/DEVELOPMENT_STATUS_2026-12-16.md), [kaynak manifesti](experiments/development_snapshot_2026_12_16/manifest.tsv) ve [R193 deneyi](experiments/r19_3/README.md) üzerinden incelenebilir.

Tam kapalı çevrim otonom görev henüz doğrulanmamıştır. Tarihsel kaynak sürümleri tek bir dağıtıma hazır çalışma ortamı değildir.
<!-- RESCUE-DEVELOPMENT-20261216-END -->
