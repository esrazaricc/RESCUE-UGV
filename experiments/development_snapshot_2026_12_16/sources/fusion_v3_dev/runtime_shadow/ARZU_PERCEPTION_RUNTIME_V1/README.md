# RESCUE Perception Runtime V1

V4 kara modeli (`v4_kara_320.onnx`) ve mevcut 640×640 hava modelini (`hava_yolo11n_640.onnx`) tek bir arayüzde birleştiren çıkarım modülü. ROS'tan bağımsızdır ve salt-okuma çalışır; CPU üzerinde ONNX Runtime ile çalışır. Hareket komutu üretmez, world–map koordinat dönüşümü yapmaz. `position_world_m` ve `position_map_m` her zaman `null`, `motion_authorized` ve `registration_validated` her zaman `false` döner.

## Kurulum
```
python3 -m venv .venv && . .venv/bin/activate
pip install numpy==2.5.5 pillow==13.0.0 onnxruntime==1.32.0 scipy==1.18.1   # runtime
pip install -r requirements.txt                                            # testler dahil
```
İki model `models/` klasöründedir: `v4_kara_320.onnx` (Arzu_V4_Teslim) ve `hava_yolo11n_640.onnx` (Arzu_V3_Hava_Teslim). Bunlar teslimlerdeki dosyaların değiştirilmemiş kopyalarıdır. Yükleme sırasında SHA-256 doğrulanır; hash farklıysa modül çalışmaz. `config.json` içindeki yollar config dosyasına göreli yazılmıştır.

## Kullanım
```python
from perception_runtime import PerceptionRuntime, to_json
rt = PerceptionRuntime("config.json")            # oturumlar bir kez açılır, warm-up yapılır
out = rt.infer(source="ground", stamp_ns=stamp_ns,
               rgb=rgb, thermal=thermal, depth=depth,
               sensor_stamps_ns={"rgb": t_rgb, "thermal": t_th, "depth": t_d})
print(to_json(out))                              # NaN/Inf yazılmaz
```
| Girdi | Tip | Kara | Hava |
|---|---|---|---|
| `rgb` | uint8, RGB sırası | 240×320×3 | 640×640×3 |
| `thermal` | uint16, centikelvin | 240×320 | 640×640 |
| `depth` | float32, metre; ≤0 / NaN / Inf geçersiz | 240×320 | 640×640 |

Eksik modalite `None` olarak verilir. Veri setindeki PNG'ler için adapter fonksiyonları: `load_rgb_png`, `load_thermal_png_centikelvin`, `load_depth_png_mm_as_m` (mm → m, 0 → NaN).

**Girdi doğrulama** çıkarımdan önce yapılır. Yanlış tip, dtype, şekil veya birim için kodlu `InputError` döner. Kodlar: `rgb_dtype`, `rgb_shape`, `thermal_unit`, `depth_unit`, `stamp_missing`, `bad_stamp`… Aşağıdaki durumlar hata sayılmaz, yalnızca `sensor_status` alanında görünür:
- Eksik sensör: `missing`
- Tamamen geçersiz derinlik: `invalid`
- Zaman uyumsuzluğu (`|stamp - stamp_ns| > max_sensor_skew_ns`, varsayılan 0): `stamp_mismatch`. Uyumsuz modalite füzyona girmez; diğer modalitelerin adayları ayrı statüyle raporlanır.

## Aday mantığı
- **Kara:** Her V4 RGB tespiti bir aday olur ve hiçbir aday silinmez. Termal destek, kutudaki 298,29–312,25 K piksel oranının ≥ 0,20 olmasıdır. Derinlik iki ayrı alanda raporlanır: `valid_depth_fraction`/`depth_valid` ve 3B konumlandırmaya uygunluk (`localization_ready`). Sıralama: `RGB_THERMAL_CANDIDATE` (öncelik 1) → `RGB_CANDIDATE_THERMAL_UNAVAILABLE` (2) → `RGB_ONLY_CANDIDATE` (3).
- **Hava:** Termal adaylar (>300 K, 9 px gruplama, ≥6 px) ile RGB kutuları Macar algoritmasıyla, 15 px merkez kapısında birebir eşleştirilir. Eşleşmeyenler korunur. Durumlar: `RGB_THERMAL_MATCHED`, `THERMAL_ONLY_CANDIDATE` (confidence `null`), `RGB_ONLY_CANDIDATE`.
- `candidate_id` yalnızca kare içi sıradır, kalıcı kimlik değildir.
- Eşiklerin tamamı ve kaynakları `config.json` içindedir. Test seti eşik seçiminde kullanılmadı.

## Testler, regresyon, benchmark
```
python -m pytest -q tests                          # 31 test; modeller ve tests/data pakette, ek veri gerekmez
# Aşağıdakiler veri setini ister: --arzu-v4 = açılmış Arzu_V4_Teslim klasörü, --arzu-v3 = açılmış Arzu_V3_Hava_Teslim klasörü
python tools/regression.py  --arzu-v4 <Arzu_V4_Teslim> --arzu-v3 <Arzu_V3_Hava_Teslim>
python tools/benchmark.py   --arzu-v4 <Arzu_V4_Teslim> --n 100
python tools/make_examples.py <Arzu_V4_Teslim>
```
`regression.py`, Arzu V4 teslimindeki `tools/` kodunu ve `tools/reference/fusion_v3_esra.py` dosyasını (Esra, origin `e53bcb4`) yalnızca karşılaştırma için kullanır. Sonuçlar ve sınırlar: `reports/PERFORMANS_RAPORU.md`, `reports/REGRESSION.json`, `reports/BENCHMARK.json`.

## Dosyalar
- `perception_runtime.py`: ortak arayüz.
- `edge_pipeline.py`: Arzu V4 teslimindeki dosyanın **değiştirilmemiş** kopyası (sha256 `3b7f2506…c6ac`).
- `config.json`, `requirements.txt`
- `models/`: iki ONNX modeli.
- `tests/`: testler; `tests/data/` içinde test_yeni setlerinden birer kara ve hava karesi (RGB, termal, derinlik).
- `examples/`
- `tools/`
- `reports/`
