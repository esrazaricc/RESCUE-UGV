# Perception Runtime V2: test ve karşılaştırma raporu

Tarih: 11.12.2026. Ham sonuçlar şu dosyalarda:
- `REGRESSION.json`: veri seti regresyonu.
- `REPLAY_V2.json`: Esra'nın replay verisi.
- `BENCHMARK.json`: PC gecikme ölçümü.
- `GEMSTONE_*`: uyumluluk.

Kapsam kuralları:
- **Tüm süreler yerel PC CPU'sunda (i7-12700H, WSL2) ölçüldü. Gemstone kartında test yapılmadı; bu değerler kart performansı değildir.**
- Model ağırlıkları değişmedi ve yeniden eğitim yapılmadı.
- Test verisi veya replay verisi üzerinden eşik ayarı yapılmadı.
- World–map dönüşümü ve hareket kontrolü modülün dışında kaldı.

## 1. Profiller: veri seti regresyonu (`REGRESSION_MATCH`)
Kara verisi: `dataset_kara_v4/test_yeni`, 456 görüntü, 330 kutu. TP/FP/FN:

| Kontrol | Beklenen | Runtime V2 | Sonuç |
|---|---|---|---|
| compatibility, RGB (0,50/0,45) | 219/82/111 | 219/82/111 (F1 0,6941) | eşleşti |
| compatibility, RGB+termal kabul (`RGB_THERMAL_CANDIDATE`) | 219/59/111 | 219/59/111 (F1 0,7204) | eşleşti |
| compatibility, derinlik kanıtı ↔ `fusion_v3.evidence_v3` (301 kutu) | aynı statü ve metrikler | 0 fark (213 `RGB_THERMAL_DEPTH_CANDIDATE`, 65 `LOCAL_DEPTH_DISCONTINUITY`, 23 `NO_WARM_SUPPORT`) | eşleşti |
| validation, RGB (0,50/0,30) | 215/78/115 | 215/78/115 | eşleşti |
| validation, RGB+termal | 213/53/117 | 213/53/117 | eşleşti |
| validation, RGB+termal+derinlik | 208/53/122 | 208/53/122 | eşleşti |
| validation ↔ V1 paketi (589 kara+hava karesi) | aynı çıktı | 0 fark (V2 ek alanları hariç) | eşleşti |
| hava ↔ mevcut kod (133 kare, 1275 aday) | aynı | 0 fark; iki profil aynı | eşleşti |
| hava metriklerinin yeniden üretimi | 196/773/44 · 193/11/47 · 192/11/48 · 240/903/0 | aynı | eşleşti |
| NumPy yedeği ↔ SciPy (1045 çalıştırma) | aynı çıktı | 0 fark | eşleşti |

Compatibility profilinde, V1'de runtime dışında uygulanan Esra kuralı artık runtime'ın içindedir. Derinlik sonucu adayı silmez. `LOCAL_DEPTH_DISCONTINUITY` (65) ve `INSUFFICIENT_DEPTH` durumundaki adaylar korunur ve yalnızca `localization_ready=false` olur.

## 2. Esra'nın ham replay verisi (`REPLAY_V2.json`)
Veri bütünlüğü:
- Damgalar ve RGB SHA-256 değerleri doğrulandı.
- Kara 20 ve hava 5 kare, her grupta **tek bir benzersiz üçlünün** tekrarıdır. Bu kareler bağımsız doğruluk örneği değildir.
- Her profilde 20 karenin çıktısı birbiriyle aynıdır (damga ve gecikme hariç).

### 2a. Durağan kara kaydı (duruştan yaklaşık 292 sn sonra)
| | validation | compatibility | Eski sistem (STATIONARY_CAPTURE.json) |
|---|---|---|---|
| RGB adayı | 0 | 0 | 0 (`NO_RGB_CANDIDATE`) |
| Termal kabul edilen kutu | 0 | 0 | 0 |
| `THERMAL_DEPTH_HYPOTHESIS` | 1 | 1 (aynı) | – |

Diğer ölçümler:
- **Hipotez bölgesi:** bbox_uv [241, 121, 260, 124]; 48 sıcak pikselin 48'i geçerli derinlikli (oran 1,0); medyan derinlik 9,88 m. Kayıtta `semantic_confirmed`, `localization_ready`, `registration_validated` ve `motion_authorized` alanları false. Bu kayıt `candidates` listesinde değildir.
- **Ham en yüksek RGB skoru (eşik/NMS öncesi):** 0,041758. Esra'nın offline değeri olan 0,0418 yeniden üretildi.
- Compatibility RGB ve termal sonuçları eski sistemle 20/20 karede aynı.
- Validation çıktısı, Esra'nın V1 shadow replay çıktısıyla (`RUNTIME_SHADOW_REPORT.json`) kara 20/20 ve hava 5/5 karede aynı.

### 2b. Hareket anı (yalnızca RGB PNG; ham termal ve derinlik yok, üretilmedi)
- `rgb_1206600000000.png`, REPORT.json'daki RGB SHA-256 ile aynı.
- İki profilde de 1 aday çıktı: güven 0,5393, kutu [235,45; 119,90; 257,58; 125,31].
- Kutu, REPORT.json `rgb_boxes` ile tolerans içinde aynı.
- Termal ve derinlik verilmediği için statü `RGB_CANDIDATE_THERMAL_UNAVAILABLE`, `localization_ready=false`.
- Eski fusion_v3 sonucu (42 sıcak piksel, `LOCAL_DEPTH_DISCONTINUITY`) yalnızca referans olarak raporlandı; ham veri olmadığı için yeniden hesaplanamaz.
- `rgb_1197300000000.png`: aday yok; REPORT.json ile aynı.

### 2c. İHA kaydı: mevcut hava koduyla karşılaştırma
Referanslar:
- `aerial_candidates_v2.py` → `AERIAL_CANDIDATES_V1.json`
- `rescue_aerial_live_replay.py` → `AERIAL_RGB_REPLAY.json`

Kontroller:
- Kaynak hash, model hash ve eşikler (0,10 / 0,30 / 15 px) doğrulandı.

| | Mevcut kod | Runtime (iki profil aynı) |
|---|---|---|
| RGB kutusu | 3 | 3 (en büyük fark 0,0043 px, güven farkı 3e-5; JSON yuvarlaması) |
| Termal aday | 3 | 3 |
| Eşleşen (15 px merkez, Hungarian) | 3 | 3 (`RGB_THERMAL_MATCHED`) |
| Eski IoU ≥ 0,30 eşleşmesi | 3 | – (yalnızca bilgi) |

| Aday | Termal bbox IoU | Mevcut: sıcak px / bileşen | Runtime: termal px | Merkez uzaklığı, mevcut → runtime |
|---|---|---|---|---|
| A01 | 1,00 | 250 / 1 | 250 | 1,08 → 1,87 px |
| A02 | 1,00 | 182 / 1 | 182 | 0,97 → 0,81 px |
| A03 | 0,89 | 42 / 4 | 40 | 1,09 → 3,34 px |

5/5 karede eşleşme sonucu aynı. Rakamlardaki farklar aşağıdaki algoritmik farklardan gelir.

### 2d. Algoritmik farklar (runtime hava tarafı ↔ mevcut hava kodu)
| Konu | Mevcut kod (`aerial_candidates_v2` + `live_replay`) | Runtime (V1 hava tanımı, değiştirilmedi) |
|---|---|---|
| Sıcak piksel | 300–318 K (30000–31800 cK, sınırlar dahil) | > 300 K; insan bandı oranı (298,29–312,25 K) ≥ 0,5 ayrı destek ölçütü |
| Bölge oluşturma | 8-bağlı ham bileşenler | 9×9 elips dilatasyonla gruplama, sonra 8-bağlı; ≥ 6 sıcak piksel |
| Parça birleştirme | World 3B'de ≤ 0,75 m boşluk ve ≤ 2,5 m köşegenle birleştirme (TF gerektirir) | Görüntü düzleminde 9 px gruplama; world/TF kullanılmaz |
| Derinlik ölçütü | Bölgede 0,1 < d < 60 m, ≥ 12 geçerli piksel ve ≥ %50 geçerli oran; yoksa aday yok | Aday silinmez; `aerial_depth_ok` (alan 0,03–1,5 m², halkaya göre yükseklik −0,2…1,3 m) → `depth_valid` |
| Eşleştirme merkezi | Termal **bbox merkezi** | Termal **piksel ağırlık merkezi** |
| Eşleştirme | Hungarian, merkez < 15 px | Aynı (Hungarian, < 15 px) |
| Eşleşmeyenler | Termal adaylar `rgb_support=false`, RGB'ler `rgb_only_boxes` | `THERMAL_ONLY_CANDIDATE` (conf null) ve `RGB_ONLY_CANDIDATE` |
| Çıktı koordinatı | `visible_surface_world_m`, `extent_world_m`, sabit çapa ile `provisional_map_xy_m` | Yok (`position_world_m`/`position_map_m` = null; kapsam dışı) |

A03'teki fark: mevcut kod 4 küçük bileşeni (13 + 18 + 9 + 2 px) 3B yakınlıkla birleştirip 42 piksel sayar. Runtime 9 px dilatasyonla 40 piksel sayar; 2 piksellik parça gruba girmez. Merkezin bbox yerine ağırlık merkezi olması nedeniyle uzaklık 1,09'dan 3,34 px'e çıkar, ancak 15 px kapının içinde kalır. Bu replayde eşleşme sonucunu değiştirmez.

## 3. Gecikme ve bellek (yalnızca PC; `BENCHMARK.json`)
Ölçüm koşulları: ORT 1.32.0, CPUExecutionProvider, 2 intra-op thread. Her kaynakta test_yeni'den 100 kare kullanıldı; ilk 5 kare warm-up olarak hariç tutuldu. Tüm değerler ms.

| | total P50 | total P95 | infer P50 | fusion P50 (hipotez kanalı dahil) |
|---|---|---|---|---|
| Kara, validation | 11,57 | 12,98 | 10,05 | 0,66 |
| Kara, compatibility | 11,44 | 12,31 | 9,83 | 0,73 |
| Hava | 63,46 | 67,44 | 38,73 | 18,30 |

- Runtime başlatma süresi 290 ms. RSS: başlatmadan önce 74,7 MB, model yüklemesinden sonra 235,7 MB, çalışma sırasındaki en yüksek değer (önceden belleğe okunan kareler hariç) yaklaşık 252 MB.
- V1 raporundaki değerler (kara 17,6 ms, hava 99,1 ms) başka bir oturumda ölçülmüştü. Aynı makinede oturumlar arası fark büyük olduğu için bu iki ölçüm doğrudan karşılaştırılmamalıdır.
- Python 3.10 + ORT 1.20.1 + SciPy'siz ortam yalnızca davranış testi için kuruldu; gecikmesi raporlanmadı.

## 4. Gemstone
`GEMSTONE_UYUMLULUK.md` dosyasına bakın. Özet:
- PC requirements.txt sürümleri Python 3.10'a kurulamaz; karta `requirements_gemstone.txt` kullanılmalı.
- SciPy zorunlu değil.
- Python 3.10.12 + ORT 1.20.1 + Pillow 10.4.0 (x86_64) ortamında davranış PC ile birebir aynı çıktı.
- **ARM64 kartta test yapılmadı.**

## 5. Sınırlar
- Replay tek sahnenin tekrarıdır ve bağımsız etiket yoktur. Kara hipotez kanalının eşikleri kara için bağımsız olarak doğrulanmadı.
- Hareket anının ham termal ve derinlik verisi yok; o an için yalnızca RGB yeniden üretildi.
- Veri seti etiketleri termal banttan türetildiği için termal füzyon lehine yanlılık olabilir.
- `registration_validated`, `localization_validated` ve `motion_authorized` her zaman false.
