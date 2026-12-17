# RESCUE-UGV — R48 simulation milestone (2026-12-18)

Hibrit VLA tabanlı hava-kara arama-kurtarma prototipi. Gazebo Harmonic / ROS 2 Jazzy / WSL2. RGB, termal ve derinlik görüntüleri ile aday doğrulama; kamera zamanındaki TF dönüşümü; ONNX VLA hedef seçimi; Nav2/AMCL ile güvenli gözlem noktasına yaklaşma; karadan doğrulama ve raporlama.

## Canlı deney özeti

Kullanıcının paylaştığı R48 konsolunda üç farklı hedef kimliği için APPROACH → VERIFY → REPORT tamamlandı:

| Sıra | Hedef | Raporlanan x, y (m) |
|---:|---|---|
| 1 | V003 | -8.414, -4.100 |
| 2 | V002 | -5.643, 11.394 |
| 3 | V001 | -1.807, 7.003 |

Üç raporun ardından ek EXPLORE aşamasında `AERIAL_FAILED` ve HOLD görüldü. Normal görev sonlandırma henüz tamamlanmış değil. Bu özet kullanıcı tarafından paylaşılan konsol çıktısına dayanır; bağımsız gerçek konum eşleştirmesi, yol uzunluğu, yanlış pozitif oranı ve tüm VLA kararlarının ham log denetimi bu arşivde yoktur. Dört kazazedeli senaryo henüz doğrulanmadı.

## Mimari ve sınırlar

- VLA gerçek ONNX çıkarımıyla VERIFY ve hedef seçimi sağlar; EXPLORE/APPROACH/VERIFY/REPORT yürütme politikası deterministiktir. Dil komutu mevcut canlı entegrasyonda sabittir.
- Arzu V10 algılama ve görev yöneticisi; R47 kesin zamanlı TF ve heartbeat düzeltmeleri; R48 seed tabanlı açık görüşlü senaryo oluşturucu.
- R48 statik doluluk haritasını aynı SDF geometrisinden üretir (kazazede gövdeleri dahil). SLAM ile bilinmeyen harita keşfi değildir. `EVALUATION_ONLY.json` gerçek konumları değerlendirme için tutar; görev seçimi bu dosyayı okumaz.
- Nav2 simülasyon test adaptörü kullanılır; tam Sahra Supervisor entegrasyonu veya fiziksel robot güvenlik sertifikasyonu değildir.
- Son 3 rapor WSL çalıştırmasına aittir. Gemstone O1 üzerinde önceki çıkarım testleri ayrı deneylerdir; R48'in tamamı kartta doğrulanmadı. Gazebo sensörleri fiziksel giriş birimi değildir.

## Kaynak ve mevcut yerel çalışma ortamı

`source/` orijinal R48 paketinin 13 dosyasını değiştirmeden içerir. Kendi başına kurulabilir dağıtım değildir; önceki yerel bağımlılıklar gerekir: ROS 2 Jazzy, Gazebo Harmonic, `~/rescue_ugv/.venv_flir`, `~/R27_VLA` (VLA runtime, ONNX ağırlıkları, harita yardımcıları, AMCL ayarı), `~/R30_blt2p4ip/test.sdf` ve varlıkları, `~/rescue_ugv` Nav2 ve Watchdog kaynakları, Downloads içinde `ARZU_V10_20261217*.zip`. Hazırlama betiği ilgili model, dünya ve güvenlik kaynakları için SHA256 doğrulaması yapar. Lisansları ve dağıtım izni doğrulanmadan üçüncü taraf ağırlıkları/varlıkları bu güncellemeye dahil edilmez.

Mevcut WSL ortamında, önceki Gazebo oturumu normal şekilde kapatıldıktan sonra:

```bash
cd source
export R48_FIXTURE="$HOME/R48_SCENE_$(date +%s)"
~/rescue_ugv/.venv_flir/bin/python scenario.py --seed 17 --count 3 --out "$R48_FIXTURE"
bash launch_r46.sh --execute-sim-test-adapter
```

Yalnız simülasyon. Gerçek donanımda çalıştırmayın. Alternatif 4 hedef deneyi için yeni oturumda `--seed 29 --count 4`; sonuç garantisi yoktur.

## Doğrulama

Bu kaynak kopyasında 11 saf Python politika testi, Python AST ayrıştırması ve Bash sözdizimi kontrolü başarılı. ROS/Gazebo canlı deney bu arşiv hazırlanırken yeniden çalıştırılmadı. Ham loglar, ağırlıklar, sanal ortamlar ve SSH/erişim bilgileri dahil değildir. Resmi challenge-01 fork kurulumu ve jüri değerlendirme betikleri ayrıca tamamlanmalıdır.
