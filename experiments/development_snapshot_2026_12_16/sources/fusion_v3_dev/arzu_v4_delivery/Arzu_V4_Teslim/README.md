# Arzu V4 — Güvenilir multimodal kazazede algılama

V2, V3 ve hava modeli ile eski veri setleri ve raporlar **değiştirilmedi**. Bu sürüm ayrı bir klasördür. V2 ve V3 model,
veri seti ve rapor dosyalarının teslim öncesi ve sonrası SHA-256 karşılaştırması
`logs/v3_sha_kontrol.txt` ve `logs/v2_sha_kontrol.txt` dosyalarındadır: 5147 dosyanın tamamı aynı.

Tüm sonuçlar: **`reports/RAPOR_V4.md`**. Ham sayılar: `reports/sonuclar_v4.json`.

**Süreler bu PC'nin CPU'sunda (ONNX Runtime, 2 thread) ölçülmüştür. Gemstone kartında ölçüm yapılmamıştır; bu süreler
Gemstone ölçümü değildir.**

## İstenenler ve yapılanlar

| İstek | Yapılan | Rapor bölümü |
|---|---|---|
| Rulo halı, manken, insan biçimli enkazda yanlış pozitifleri azalt | Yeni kara modeli V4: rulo halı, manken, insan biçimli enkaz ve sıcak cansız nesneler eğitime negatif olarak girdi. Yeni testte bu nesnelerin eğitimde görülmeyen varyantları var: mavi halı, koyu manken, ikinci tip enkaz. | 2, 3 |
| Tozlu kıyafetli ve yalnız uzuvları görünen kazazedelerde başarı | Tozlu kıyafetli kazazedeler ve yalnız baş/kol/bacak/üst gövdesi görünen kazazedeler eğitimde. Carlos ve carlos_toz yalnızca testte. | 2, 3 |
| V2 ve V3'ü aynı confidence/NMS eşiklerinde karşılaştır | V2, V3 ve V4; 0.55/0.30, 0.50/0.45 ve 0.65/0.45 eşiklerinde, eski ve yeni testte. Ayrı tabloda doğrulama setinde seçilmiş eşikler. Test setinde eşik optimizasyonu yok. | 2, 3 |
| RGB-termal-derinlik birleşiminin FP azaltımını ölç | Kara: Yalnız RGB, RGB+T, RGB+T+D. Hava: katı ve yumuşak füzyon. Her biri için P, R, F1, TP, FP, TN, FN, FP azalma oranı ve füzyonla kaybedilen gerçek kazazede; yumuşak füzyonda gerçek kazazedelerin sıra konumu. | 4.1, 4.2 |
| Hava modelinde termal adayları silmeden önceliklendirmeyi koru | Yumuşak füzyon korundu: RGB desteği olmayan termal aday silinmez, öncelik 2'de kalır. | 4.2 |
| Birebir eşleştirme | `tools/aerial_verify.py`: `pair_one_to_one` (Macar algoritması) ve `fuse_one_to_one`. `AerialVerifier.fuse` artık birebir eşleştirme kullanıyor. | 4.3 |
| 640 başarısını koruyarak düşük maliyetli alternatifler | Termal aday çevresinde RGB kırpma (ayrıca her 5 ve her 10 karede bir tam kare taraması), 480/416/320 giriş, ONNX INT8 (FP32 model korundu; kalibrasyon yalnız eğitim görüntüleriyle). Her biri için doğruluk, boyut, RAM, medyan/P95 süre ve toplam kare maliyeti; kriteri sağlayanlar ve sağlamayanlar. | 5 |
| Yeni eğitim ve yeni bağımsız test; eski testi değiştirme; ayrımı dünya ve sahne düzeyinde de kontrol et | 240 yeni sahne. Eski test V3 projesinden yalnızca okunur. Denetim görüntü, dünya ve sahne düzeyinde yapıldı: `reports/veri_denetimi_v4.json`, sonuç GEÇTİ. | 1 |

## Klasörler

- `models/`
  - `v4_kara_320.{pt,onnx,json}`: yeni kara modeli. Eşikler doğrulama setinde seçildi ve kartta yazılı.
  - `hava_alternatifler/`: 480/416/320/160 ve 640 INT8 ONNX dosyaları, ayrıca `alternatifler.json`.
  - Mevcut hava modeli ve V3 bu pakette yok; değiştirilmeden V3 teslimindedir.
- `dataset_kara_v4/`
  - `train`, `val`: yeni örnekler.
  - `test_yeni`: yeni bağımsız test. `val` ve `test_yeni` klasörlerinde termal (16-bit, ×0.01 K) ve derinlik (16-bit mm) görüntüleri de var.
- `dataset_hava_v4/`
  - `val` ve `test_yeni`: termal ve derinlik dahil.
  - `train`: yeni toplamanın hava eğitim kareleri. Hava modeli yeniden eğitilmediği için kullanılmadı.
- `dataset_v4_egitim/`: bu pakette yok, boyutu yüzünden. V3 teslimindeki `dataset_v3_egitim` ile `dataset_kara_v4/train,val` birleşimidir ve `build_dataset.py` ile yeniden üretilir.
- `sim/worlds/yeni_test_dunyaD_sahra_esra_B2.sdf`: yeni test dünyası. Sahra-Esra paketindeki B2 şehir yıkıntısı dünyası, hiçbir eğitimde ve eski testte kullanılmadı.
- `data/raw/<koşu>/`: sahne planları (`scenes.jsonl`) ve görüntü kayıtları (`meta.jsonl`).
- `tools/`
  - `collect.py`: V4 senaryoları. Yakın grup, kazazedesiz sahne, sıcak cansız nesneler, kara termal ve derinlik kaydı.
  - `build_dataset.py`, `verify_dataset.py`.
  - `evaluate_v4.py`, `aerial_alt.py`, `make_aerial_alts.py`, `report_v4.py`, `v4_data.py`.

## Yeniden üretim (WSL Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic)

```
cd tools
python make_unseen_worlds.py                       # yeni test dünyası D
python humans.py                                   # kıyafet varyantları (sim/human_variants)
# Gazebo ilgili dünyayla açıkken, 50 sahnelik parçalar halinde (--max-new 50):
python collect.py --light normal   --scenes 100 --seed 1101
python collect.py --light karanlik --scenes 50  --seed 1202
python collect.py --light normal --world-tag dunyaD_sahra_esra_B2 --all-test --scenes 90 --seed 1404
python build_dataset.py && python verify_dataset.py
python train.py --name v4_kara_320 --data dataset_v4_egitim/data.yaml --imgsz 320 \
       --init <V3>/models/v3_kara_320.pt --epochs 40 --batch 32
python make_aerial_alts.py
python evaluate_v4.py && python report_v4.py
```

Ortam değişkenleri: `RESCUE_WORKSPACE`, `RESCUE_V2_PROJECT`, `RESCUE_V3_PROJECT` (V3 teslim klasörü, yalnızca okunur).

## Sınırlar

- Simülasyonda kazazede etiketleri termal insan bandından üretilir. Bu yüzden termal doğrulama simülasyonda iyimser sonuç verir (bkz. rapor bölüm 6).
- Eski kara testinde termal ve derinlik, eski hava testinde derinlik kaydı yoktur. Bu füzyon satırları yalnızca yeni testtedir.
- Yeni kara testinde düşük ışıklı görüntü sayısı azdır (27).
