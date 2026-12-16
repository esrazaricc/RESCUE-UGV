# Arzu V3 (dayanıklı kara kazazede modeli) ve hava kamerası kazazede modeli

İki görev:
1. **V3:** V2'yi referans alıp istenen senaryolarda bağımsız bir test seti kurmak; gerekli olduğu için V3'ü eğitmek;
   V2 ile V3'ü aynı test setinde Precision, Recall, F1, mAP50, mAP50-95 ve çıkarım süresiyle karşılaştırmak.
2. **Hava modeli:** Sevde'nin dünyasındaki 30 m yükseklikteki 640x640 hava kamerası için üstten kazazede modeli.
   Model, termal adaylarla birleştirilir; RGB tespiti olmayan termal aday **elenmez**.

V2'nin üzerine yazılmadı. V2 dosyaları yalnız okundu ve özetleri eğitimden önce ve sonra aynı:
`victim_yolo11n_320.pt` ve `.onnx`, `logs/v2_sha_once.txt`, `sha256sum -c` sonucu OK.
Mimari her iki görevde en hafif YOLO sürümü olan YOLO11n. ONNX dosyaları opset 12, NMS'siz, statik giriş.
Kart hattı Gemstone'dakiyle aynı: letterbox 114, ham [1,5,N], açgözlü NMS.

Ayrıntılı tablolar: **`reports/KARSILASTIRMA.md`**. Ham sonuçlar: `reports/sonuclar.json`.

## Özet sonuçlar

### Kara: V2 ve V3, aynı bağımsız test setinde

Test seti 1024 görüntüden oluşuyor: 641 insanlı, 383 insansız, toplam 743 insan kutusu.
Eşleşme ölçütü IoU ≥ 0.5; köşeli parantezler %95 güven aralığı.

| Model | conf/NMS | Precision | Recall | F1 | mAP50 | mAP50-95 | CPU 2 thread (medyan) | Gemstone (tahmini) |
|---|---|---|---|---|---|---|---|---|
| V2 | 0.55/0.30 (teslimdeki) | 0.693 [0.62-0.76] | 0.167 [0.14-0.20] | 0.269 | 0.338 | 0.201 | 14.0 ms | ~306 ms |
| V3 | 0.50/0.45 (V3 val'inde seçildi) | 0.768 [0.74-0.80] | 0.772 [0.74-0.80] | 0.770 | 0.808 | 0.620 | 12.9 ms | ~281 ms |

İki model de aynı mimaride (YOLO11n, 320), bu yüzden süreleri aynı düzeyde.
Gemstone süresi kartta ölçülmedi. Önceki teslimde ölçülen oran (kart 364.4 ms / PC 16.7 ms) bu PC'deki süreyle çarpılarak tahmin edildi.

V3, test senaryolarının hepsinde V2'den yüksek recall ve mAP alıyor:

| Senaryo (hedef kişinin özelliği) | V2 recall | V3 recall | V3 F1 | V3 mAP50 |
|---|---|---|---|---|
| Yalnız baş görünüyor | 0.115 | 0.654 | 0.723 | 0.679 |
| Yalnız bacaklar görünüyor | 0.231 | 0.692 | 0.675 | 0.691 |
| Yalnız kol/yan taraf görünüyor | 0.257 | 0.629 | 0.710 | 0.688 |
| Oturan, yalnız üst gövde ve baş görünüyor | 0.046 | 0.862 | 0.888 | 0.925 |
| carlos (eğitimde hiç görülmedi) | 0.330 | 0.866 | 0.884 | 0.931 |
| Toz kaplı gri kıyafet (eğitimde hiç görülmedi; düşük kontrast) | 0.040 | 0.542 | 0.569 | 0.584 |
| Yüzüstü / yan yatan | 0.118–0.230 | 0.679–0.726 | 0.69–0.76 | 0.74–0.81 |
| Karanlık / loş | 0.062 / 0.213 | 0.778 / 0.705 | 0.754 / 0.741 | 0.814 / 0.805 |
| Gölgeli | 0.178 | 0.800 | 0.814 | 0.885 |
| Düşük kontrast (kutu kontrastı < 0.10) | 0.068 | 0.693 | 0.753 | 0.783 |
| Görülmemiş dünya B (Esra v6) / C (Senaryo A) | 0.239 / 0.128 | 0.789 / 0.770 | 0.765 / 0.774 | 0.809 / 0.831 |

Yanlış alarmlarda tablo ters dönüyor. İnsansız 383 görüntüde yanlış alarm olan görüntü oranı:

| Model | Tüm insansız görüntüler | Rulo halı (test-özel) | Ten renkli manken (test-özel) |
|---|---|---|---|
| V2 | 0.010 | 0.035 | 0.022 |
| V3 | 0.157 | 0.793 | 0.152 |

V3'ün yanlış alarmlarının çoğu, eğitimde hiç görmediği rulo halıdan geliyor. Eğitimde bulunan gri manken, çuval ve kütükte bu oran yalnız 0.02.

V3'ün bilinen zayıf noktaları:
- yalnız bir uzvu görünen kişiler (recall 0.63–0.69);
- toz kaplı, zeminle aynı tonda kıyafet (0.54);
- eğitimde görmediği insan biçimli nesneler (özellikle rulo halı).

### Hava modeli (YOLO11n 640, COCO'dan ince ayar)

Test kümesi 289 kare; görülmemiş iki dünyanın kareleri de içinde. Eşik val kümesinde seçildi: conf 0.10, NMS 0.30.

| Küme | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Tümü | 0.680 | 0.889 | 0.770 | 0.876 | 0.756 |
| Dünyanın sabit 3 kazazedesi hariç | 0.543 | 0.818 | 0.653 | 0.698 | 0.490 |
| Sevde'nin dünyası (sabit hariç) | 0.710 | 0.772 | 0.740 | 0.738 | 0.512 |
| Görülmemiş dünya B / C | 0.401 / 0.481 | 0.881 / 0.863 | 0.551 / 0.618 | 0.697 / 0.699 | 0.519 / 0.465 |

Çıkarım süresi CPU 2 thread'de 49.6 ms; Gemstone tahmini ~1.1 s. Giriş 640 olduğu için 320 modelin ~3.9 katı.
Bu kamera 1 Hz yayın yapıyor. Kazazede üstten ~30 piksel göründüğünden giriş çözünürlüğü küçültülmedi.

- **Precision neden düşük:** val kümesi yalnız Sevde'nin dünyasından geliyor ve orada F1 0.97. Testte ise eğitimde görülmemiş dünyalar ve nesneler var: ten renkli manken %78, rulo halı %89 oranında insan sanılıyor. Testi kullanarak eşik yeniden ayarlanmadı.
- **Sıcak tuzaklar:** 318–322 K'lik sıcak cisimleri RGB modeli neredeyse hiç insan sanmıyor (239 tuzağın 3'ü).
- **Recall'ün düştüğü durumlar:** gömme blokla kısmen örtülen kişiler (0.65), toz kıyafet (0.58) ve düşük kontrast (0.63).

### Termal aday + RGB doğrulama birleştirmesi (`tools/aerial_verify.py`)

Termal adaylar şöyle belirlendi: hava termal görüntüsünde 300 K'den sıcak, en az 6 pikselden oluşan sıcak bölgeler. Örtücüyle bölünmüş parçalar ~0.5 m içindeyse tek aday sayıldı.
Test karelerinde 1149 insan adayı çıktı (447'si dünyanın sabit 3 kazazedesi) ve 244 sıcak tuzak adayı.

| Politika | Korunan insan | Kaybedilen insan | Geçen tuzak |
|---|---|---|---|
| A: RGB tespiti olmayan adayı ele | 1095 (%95.3) | **54** | 3 |
| B: eleme, önceliklendir (teslim edilen) | 1149 (%100) | **0** | 244 (241'i öncelik 2'de) |

Sabit 3 kazazede çıkarılınca A politikası eklenen kişilerin %7.7'sini kaybediyor (702 kişiden 54).
Kayıplar en çok örtülü kişilerde:
- mevcut enkazın kısmen altında kalanlarda RGB doğrulaması 0.84;
- yalnız başı görünenlerde 0.83;
- yalnız bacakları görünenlerde 0.87.

Bu yüzden teslim edilen birleştirme termal adayı **asla silmiyor**. Adaylar şu önceliklere ayrılıyor:

| Öncelik | Anlamı |
|---|---|
| 1 | Termal + RGB (görsel olarak doğrulandı) |
| 2 | Yalnız termal (örtülü olabilir; yakından bakılmalı) |
| 3 | Termal adayı olmayan RGB tespiti |

B politikasında tuzakların 241/244'ü öncelik 2'de kalıyor; insanların 1095/1149'u öncelik 1'de.

```python
from aerial_verify import AerialVerifier
v = AerialVerifier()     # models/hava_yolo11n_640.onnx + eşikler models/hava_yolo11n_640.json
v.fuse(rgb_bgr_640x640, [{"id": "aday1", "world_xy": [9.5, -11.6]}, {"id": "aday2", "pixel": [120, 480]}])
```

Komut satırından: `python tools/aerial_verify.py kare.png 9.5,-11.6 -11.8,-10.2`

## Test seti senaryoları ve nasıl üretildiği

Veriler Sevde'nin güncel dünyasından üretildi: masaüstündeki `rescue_thermal_world_aerial_exact_normals_lidar1440_45m.sdf`.
Dünya dosyası değiştirilmedi; ek nesneler simülasyon çalışırken eklendi.
Etiketler termal kameradan çıkarıldı (insan bandı 298.29–312.25 K) ve **yalnız görünen insan pikselleri** kutulandı.

| İstenen | Uygulama |
|---|---|
| Yalnız baş, kol veya bacağın görünmesi | Gömme beton blok gövdenin çoğunu örtüyor; dışarıda kalan kısım "yalnız baş", "yalnız bacak", "yalnız kol/yan taraf" ya da oturan kişide "üst gövde ve baş". Kamera görünen tarafa bakıyor. Ayrıca eğik levha ve mevcut enkazın kısmen altında kalma durumları var. |
| Farklı insan modelleri, kıyafetler, yatış pozisyonları | Modeller marcus, oturan kadın ve carlos (yalnız test). Kıyafetler orijinal, kırmızı, yeşil (yalnız eğitim/val) ve toz grisi (yalnız test); yalnız kıyafet dokusu yeniden renklendirildi (`tools/humans.py`). Pozlar sırtüstü, yüzüstü, sol yan, sağ yan ve oturan; zemine oturma yüksekliği mesh'ten hesaplandı. |
| Farklı kamera açıları ve mesafeler | Mesafeler 1.5–3, 3–5 ve 5–8 m. Bakış açısı gövde eksenine göre 0–90°; yön ±28° oynatılarak kişi kadrajın kenarına da düşüyor. |
| Karanlık, gölgeli, düşük kontrast | Loş ve karanlık dünya kopyalarında yalnız 5 ışık değeri değişti (`sim/worlds/degisiklikler.json`). Gölge için kişinin güneş tarafına 2.2 m'lik duvar parçası kondu. Her kutunun parlaklık kontrastı ölçüldü. Toz kıyafet beton tonunda. |
| İnsana benzeyen enkaz ve cansız nesneler | Gri manken, çuval ve kütük her bölümde; ten renkli manken ve rulo halı yalnız testte. Bunların termal izi yok; kameranın bunlara baktığı insansız görüntüler çekildi. Ayrıca sıcak tuzaklar (318–322 K, insan bandının üstü) kullanıldı. |
| Eğitimde kullanılmamış enkaz dünyaları | `tools/make_unseen_worlds.py`, Sevde'nin dünyasının sensör kabuğunu (robot sensörleri, hava kamerası, zemin, ışık, sınır duvarları) korudu; enkazın ve 3 kazazedenin hepsini çıkardı; yerine başka bir dünyanın enkaz düzenini koydu. **B** Esra'nın `rescue_disaster_world_v6.sdf` dünyası: farklı enkaz varlıkları. **C** Sevde'nin Senaryo A dünyası (`rescue_demo_A.sdf`): aynı A1/A2 varlık ailesi, farklı düzen. İkisi de yalnız testte. |

Toplam 640 sahne toplandı:
- Sevde'nin dünyasından 500: normal ışıkta 300, loş 100, karanlık 100;
- görülmemiş dünyalardan 140: B ve C'den 70'er.

Hiçbir sahne atlanmadı. Veri seti büyüklükleri:

| Veri seti | Train | Val | Test |
|---|---|---|---|
| Kara (`dataset_kara`) | 734 | 167 | 1024 |
| Hava (`dataset_hava`) | 274 | 77 | 289 |

V3'ün eğitim seti, V2'nin `dataset_v2` train/val verisi ile `dataset_kara` train/val verisinin birleşimi; toplam 1352 train ve 333 val görüntüsü.

**Sınır:** kıyafet çeşitliliği ekipteki 3 dokulu insan modelinin renk varyantlarıyla sınırlı; yeni kıyafet modeli üretilmedi.

## Eğitim ve test verisinin karışmaması

Ayrım için uygulanan kurallar:
- **Hücre bölmesi:** harita 5 m'lik hücrelere bölündü ve her hücre tek bir bölüme (train, val ya da test) ait (`SPLIT_SEED` sabit). Bir sahnedeki her insan, blok, nesne ve tuzak, sahnenin kendi bölümüne ait hücrelerde.
- **Yalnız test öğeleri:** carlos, toz kıyafet, ten renkli manken, rulo halı ve görülmemiş iki dünya.
- **Kamera yakınlığı:** bir test kamerasına 1 m ve 45°'den yakın train/val kamerası atıldı.
- **Tekilleştirme:** piksel SHA-256 ve 80x60 boyutta neredeyse-aynı karşılaştırması (ortalama mutlak fark ≤ 3) yapıldı; V2'nin bütün verisi de karşılaştırmaya dahil.
- **Görülmemiş dünyaların ayrımı:** yalnız test kümesinde yer aldıkları denetlendi.

Bağımsız denetim betiği `tools/verify_dataset.py` her şeyi sıfırdan hesaplıyor. Sonuç: **GEÇTİ** (`reports/ayrim_denetimi.json`). Test ile V3 eğitimi arasındaki en küçük görüntü farkı 3.006.
Eşikler yalnız val kümesinde seçildi; test kümesi hiçbir seçimde kullanılmadı.

## Paket içeriği

```
models/   v3_kara_320.pt/.onnx/.json   hava_yolo11n_640.pt/.onnx/.json (kartta seçilen eşikler)   yolo11n_coco.pt (hava başlangıç)
runs/     eğitim eğrileri (results.csv, args.yaml)
dataset_kara/     train / val / test (320x240, YOLO etiketleri) + manifest.json (her görüntünün senaryo bilgisi)
dataset_hava/     train / val / test (640x640) + manifest.json
data/raw/         sahne planları (scenes.jsonl), ham meta, hava termal ham görüntüleri (aday üretimi için), boş sahne haritaları
sim/worlds/       Sevde dünyasının kopyası, loş/karanlık kopyaları, görülmemiş dünyalar B ve C + değişiklik kayıtları
sim/human_geom.json  poz geometrisi
reports/          KARSILASTIRMA.md, sonuclar.json, veri_seti_ozeti.json, ayrim_denetimi.json
logs/             eğitim, değerlendirme, denetim kayıtları, V2 sha kontrolü
tools/            kodlar (aşağıda)
```

Kodlar:

| Dosya | Görevi |
|---|---|
| `collect.py` | Veri toplama: yer ve hava kamerası, senaryolar, ayrım |
| `scene.py` | Sahne nesneleri |
| `humans.py` | Kıyafet varyantları ve poz geometrisi |
| `rig.py`, `aerial.py` | Kameralar |
| `labels.py` | Termal etiketleme |
| `make_light_worlds.py` | Loş/karanlık dünya kopyaları |
| `make_unseen_worlds.py` | Görülmemiş dünyalar |
| `build_dataset.py` | Veri setlerini kurar |
| `verify_dataset.py` | Ayrım denetimi (test kodu) |
| `train.py` | Eğitim ve ONNX dışa aktarımı |
| `evaluate.py` | Değerlendirme (test kodu) |
| `report.py` | Markdown raporu |
| `aerial_verify.py` | Hava RGB doğrulama ve birleştirme |
| `edge_pipeline.py` | Gemstone hattı |
| `abs_paths.py` | Mutlak yol denetimi |

## Yeniden üretim

Python ortamı: ultralytics 8.4.230, onnxruntime, opencv. Simülasyon: ROS 2 Jazzy + Gazebo Harmonic.
Ortam değişkenleri:
- `RESCUE_WORKSPACE`: RESCUE-UGV deposu ile `pazartesi_teslim` klasörlerinin bulunduğu çalışma klasörü;
- `RESCUE_V2_PROJECT`: V2 projesi (`dataset_v2` ve `models/new_v2` burada).

```bash
cd tools
python humans.py                      # kıyafet varyantları (sim/human_variants, ~93 MB, pakette yok) + poz geometrisi
python make_light_worlds.py; python make_unseen_worlds.py
# Gazebo'yu ilgili dünyayla açıp (cd sim/worlds; gz sim -s -r <dünya>.sdf) sırasıyla:
python collect.py --light normal   --scenes 300 --seed 101 --max-new 50   # 50 sahnede bir Gazebo'yu yeniden başlatın
python collect.py --light los      --scenes 100 --seed 202 --max-new 50   # ..._los.sdf
python collect.py --light karanlik --scenes 100 --seed 303 --max-new 50   # ..._karanlik.sdf
python collect.py --light normal --world-tag dunyaB_esra_v6  --all-test --scenes 70 --seed 404 --max-new 50
python collect.py --light normal --world-tag dunyaC_senaryoA --all-test --scenes 70 --seed 505 --max-new 50
python build_dataset.py && python verify_dataset.py
python train.py --name v3_kara_320 --data dataset_v3_egitim/data.yaml --imgsz 320 --init <V2>/models/new_v2/victim_yolo11n_320.pt --epochs 60 --batch 32
python train.py --name hava_yolo11n_640 --data dataset_hava/data.yaml --imgsz 640 --init ../models/yolo11n_coco.pt --epochs 100 --batch 16 --flipud 0.5
python evaluate.py && python report.py
```

Dünya dosyaları hakkında:
- **Sevde'nin dünyası ve loş/karanlık kopyaları:** göreli `../assets` ve `../models` yollarını kullanır; `sim/assets` ve `sim/models` klasörleri RESCUE-UGV deposundaki `sevde_delivery/assets` ve `sevde_delivery/models` klasörlerine bağlanmalıdır (`ln -s`).
- **Görülmemiş dünyalar:** `sim/worlds/gorulmemis_*.sdf` dosyalarındaki mesh yolları, Gazebo gereği bu makinedeki mutlak yollardır. Başka bir makinede bu dosyaları `python make_unseen_worlds.py` ile yeniden üretin; kaynak özetleri `gorulmemis_dunyalar.json`'da.
- **`tools/make_unseen_worlds.py`:** Esra'nın dünyasındaki `/home/esra/...` mesh yollarını çeviren bir satır içerir. `abs_paths.py check` bu satırı mutlak yol olarak raporlar; satır kasıtlıdır.

`collect.py` kaldığı sahneden devam eder. Gazebo uzun çalışınca yavaşladığı için toplama 50 sahnelik parçalar hâlinde yapıldı.

Pakette olmayanlar:
- `dataset_v3_egitim/`: `build_dataset.py` bunu `dataset_kara` train/val'den ve V2'nin `dataset_v2` train/val'inden yeniden kurar.
- Ham görüntülerin `dataset_*` klasörleriyle aynı olan kopyaları.
