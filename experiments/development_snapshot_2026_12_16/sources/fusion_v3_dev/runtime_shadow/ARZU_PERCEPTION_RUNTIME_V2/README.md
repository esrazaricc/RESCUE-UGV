# RESCUE Perception Runtime V2

V1 entegrasyon adayı korunmuştur ve varsayılan (`validation`) profilin çıktısı V1 ile aynıdır (regresyonla kontrol edildi). V2'de dört ekleme var:

1. **Ayrı `compatibility` profili.** Eski davranışı korur, yeni eşik optimizasyonu değildir.
2. **Kara termal hipotez kanalı.** RGB kutusundan bağımsız çalışır ve `THERMAL_DEPTH_HYPOTHESIS` kaydı üretir.
3. **Esra'nın ham replay verisi üzerinde testler.** İki profil ayrı ayrı test edildi; hava adayları mevcut hava koduyla karşılaştırıldı.
4. **Gemstone uyumluluğu.** ARM64 / Python 3.10 / ORT 1.20.1 için `requirements_gemstone.txt` eklendi. SciPy zorunlu değil.

Modül ROS'tan bağımsızdır ve salt-okuma çalışır; CPU üzerinde ONNX Runtime ile çalışır. Hareket komutu üretmez, world–map dönüşümü yapmaz. `position_world_m` ve `position_map_m` her zaman `null`, `motion_authorized` ve `registration_validated` her zaman `false` döner. Model ağırlıkları değişmedi (SHA-256 doğrulanır) ve yeniden eğitim yapılmadı.

## Kurulum
- PC (test edilen ortam: Python 3.12.3, x86_64): `pip install -r requirements.txt`
- Gemstone (ARM64, Python 3.10): `requirements_gemstone.txt` ve `reports/GEMSTONE_UYUMLULUK.md`. PC'deki `requirements.txt` sürümleri Python 3.10 kurulu karta **kurulamaz**.

## Kullanım
```python
from perception_runtime import PerceptionRuntime, to_json
rt = PerceptionRuntime("config.json")
out = rt.infer(source="ground", stamp_ns=stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
               sensor_stamps_ns={"rgb": t_rgb, "thermal": t_th, "depth": t_d},
               profile="validation")      # varsayılan; eski davranış için profile="compatibility"
print(to_json(out))
```
Girdi sözleşmesi V1 ile aynıdır:
- `rgb`: uint8, RGB sırası.
- `thermal`: uint16, centikelvin.
- `depth`: float32, metre.
- Boyutlar: kara 240×320, hava 640×640.
- Eksik modalite `None` olarak verilir.

Replay NPZ dosyaları için `load_npz_triplet(path)` kullanılır (anahtarlar `rgb`, `thermal`, `depth`).

## 1. Profiller
| | `validation` (varsayılan, değişmedi) | `compatibility` |
|---|---|---|
| Kara RGB | conf 0,50, NMS 0,30 | conf 0,50, NMS 0,45 |
| Kara termal kabul | 298,29–312,25 K bant oranı ≥ 0,20 | 300–318 K, ≥ 12 sıcak piksel ve ≥ %3 sıcak alan (fusion_v3) |
| Kara derinlik kanıtı | V1 (`depth_valid`, `localization_ready`) | fusion_v3 statüleri ve metrikleri: `NO_WARM_SUPPORT`, `INSUFFICIENT_DEPTH`, `LOCAL_DEPTH_DISCONTINUITY`, `RGB_THERMAL_DEPTH_CANDIDATE` |
| Hava | V1 | validation ile aynı |

Compatibility profilinde iki ayrı çıktı vardır:
- **RGB+termal kabulü:** `status` / `thermal_support` alanları. Sonuç `RGB_THERMAL_CANDIDATE` veya `RGB_ONLY_CANDIDATE` olur.
- **Derinlik ve konumlandırma kanıtı:** `evidence.depth_evidence.status` ve metrikleri, ayrıca `depth_valid` ve `localization_ready`.

Derinlik filtresi adayı **silmez** ve RGB+termal statüsünü değiştirmez. `INSUFFICIENT_DEPTH` veya `LOCAL_DEPTH_DISCONTINUITY` durumunda aday korunur, fakat `localization_ready=false` olur. Yalnızca `RGB_THERMAL_DEPTH_CANDIDATE` durumunda `localization_ready=true` olur; bu da yerel kanıttır, doğrulanmış konum değildir. Tüm eşikler `config.json` → `profiles.compatibility` içindedir ve fusion_v3.py'den birebir kopyalanmıştır.

## 2. Kara termal hipotez kanalı (iki profilde aynı)
Çıktıda `candidates` listesinden **ayrı** bir `thermal_hypotheses` listesi bulunur. Eski RGB+termal listesine karışmadığı için compatibility regresyonu değişmez. Kural (`config.json` → `ground.thermal_hypothesis`):
- 300–318 K sıcak pikseller ve 8-bağlı bölgeler.
- Bölgede 0,1 < derinlik < 30 m olan geçerli piksel sayısı **≥ 12** ve oranı **≥ %50** ise → `THERMAL_DEPTH_HYPOTHESIS`.
- Aksi halde → `THERMAL_REGION_INSUFFICIENT_DEPTH`. Bu kayıt yalnızca teşhis içindir; `depth_median_m=null` olur ve 3B hedef üretilmez.
- RGB kutusu kullanılmaz; %3 sıcak alan koşulu yoktur.
- Her kayıtta `rgb_support`, `semantic_confirmed`, `localization_ready`, `localization_validated`, `registration_validated` ve `motion_authorized` alanları **false**; `position_world_m` ve `position_map_m` alanları `null` olur. Bu kayıtlar teyitli kazazede değildir ve hareket ya da konum doğrulama izni vermez.
- Üst düzey alanlar `thermal_hypothesis_status` (`ok` / `depth_unavailable` / `thermal_unavailable` / `not_applicable_aerial`) ve `thermal_hypothesis_count`'tur (yalnızca `THERMAL_DEPTH_HYPOTHESIS` sayılır).
- Bu eşikler kara için bağımsız olarak doğrulanmadı. Replay üzerinde ayar yapılmadı.

## Testler ve araçlar
```
python -m pytest -q tests          # 59 test (V1'in 31 testi değiştirilmeden + 28 V2 testi); ek veri gerekmez
python tools/regression.py --arzu-v4 <Arzu_V4_Teslim> --arzu-v3 <Arzu_V3_Hava_Teslim> --v1 <perception_runtime_v1>
python tools/replay_v2.py  --data <ARZU_V2_TAM_REPLAY klasörü>
python tools/benchmark.py  --arzu-v4 <Arzu_V4_Teslim> --n 100
python tools/gemstone_check.py      # kartta: yalnızca numpy + Pillow + onnxruntime ile davranış denetimi
python tools/compare_reports.py reports/REPLAY_V2.json <başka ortamın replay raporu>
python tools/make_examples.py <Arzu_V4_Teslim> <ARZU_V2_TAM_REPLAY klasörü>
```
SciPy kurulu değilse `npcompat.py` (yalnızca NumPy) kullanılır. Hangi arka ucun kullanıldığı çıktıdaki `array_backend` alanında görünür.

Sonuçlar:
- `reports/PERFORMANS_RAPORU.md`: özet ve hava algoritma farkları.
- `reports/REGRESSION.json`, `reports/REPLAY_V2.json`, `reports/BENCHMARK.json`.
- `reports/GEMSTONE_UYUMLULUK.md`.

Esra'nın ham replay verisi pakete **konmadı**; özel ham veri, paylaşım izni olmadan yüklenmez. Yalnızca ondan üretilen çıktı ve raporlar pakette yer alır.

## Dosyalar
- `perception_runtime.py`: ortak arayüz.
- `npcompat.py`: SciPy'siz eşdeğer işlemler.
- `edge_pipeline.py`: Arzu V4 teslimindeki dosyanın değiştirilmemiş kopyası.
- `config.json`, `requirements.txt`, `requirements_gemstone.txt`.
- `models/`: iki ONNX modeli, değişmedi.
- `tests/`: `test_runtime.py` (V1, değişmedi) ve `test_v2.py`.
- `tools/`: `reference/fusion_v3_esra.py` (Esra fusion_v3, ac6fbc0'da e53bcb4 ile aynı) yalnızca karşılaştırma içindir.
- `examples/`, `reports/`.
