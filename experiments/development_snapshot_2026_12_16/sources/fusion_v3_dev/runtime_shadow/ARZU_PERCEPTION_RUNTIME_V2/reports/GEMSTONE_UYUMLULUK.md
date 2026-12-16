# Gemstone uyumluluğu (V2, madde 4)

**Kapsam:** Bu belge yalnızca ARM64 ve Python 3.10 bağımlılık uyumluluğunu inceler. Kart üzerinde test yapılmadı. Buradaki ölçüm ve testlerin hiçbiri Gemstone sonucu değildir; kartın gerçek performans testi bir sonraki uzaktan erişim oturumunda yapılacak.

Hedef ortam (Esra):
- ARM64 / aarch64, Python 3.10.12.
- ONNX Runtime 1.20.1, CPUExecutionProvider.
- Pillow 10.4.0.
- NumPy kurulu (sürümü doğrulanmadı), SciPy durumu bilinmiyor.
- Yaklaşık 3,7 GiB RAM.

## 1. PC requirements.txt karta doğrudan kurulamaz
PyPI `Requires-Python` bilgisine göre (sürüm bazlı JSON kaydı, 2026-12-11):

| Paket (PC sürümü) | Requires-Python | cp310 aarch64 wheel |
|---|---|---|
| numpy 2.5.5 | ≥ 3.12 | yok |
| pillow 13.0.0 | ≥ 3.11 | yok |
| onnxruntime 1.32.0 | ≥ 3.11 | yok |
| scipy 1.18.1 | ≥ 3.12 | yok |

Bu nedenle karta ayrı bir dosya hazırlandı: `requirements_gemstone.txt`. Kartta kurulu olan paketlerin değiştirilmemesi önerilir.

## 2. Kart için sürümler (cp310 manylinux aarch64 wheel'i PyPI'da mevcut)
| Paket | Sürüm | Not |
|---|---|---|
| onnxruntime | 1.20.1 | Kartta kurulu. `Requires-Dist: numpy>=1.21.6` |
| pillow | 10.4.0 | Kartta kurulu. Kod `Image.Resampling` kullanır (≥ 9.1). |
| numpy | ≥ 1.21.6, < 2.3 | Alt sınır ORT 1.20.1'den gelir; NumPy 2.3 ve sonrası Python ≥ 3.11 ister. 1.21.6, 1.24.4, 1.26.4 ve 2.2.6 için aarch64 wheel var. |
| scipy | **gerekmez** | Kurulmak istenirse aarch64 wheel'i olan sürümler: 1.15.3 (numpy ≥ 1.23.5) veya 1.10.1 (numpy < 1.27). |

Kontrol yöntemi: PyPI JSON API (`/pypi/<paket>/<sürüm>/json`) üzerinden dosya listesi ve Requires-Python bilgisi okundu. ORT 1.20.1 ve Pillow 10.4.0 aarch64 wheel'leri ayrıca `pip download --platform manylinux_2_28_aarch64 --python-version 3.10` ile indirilebildi. ARM64 üzerinde kurulum ve çalıştırma **denenmedi**.

## 3. SciPy zorunluluğu kaldırıldı
Runtime SciPy'den yalnızca dört işlev kullanıyordu. Bunların yalnızca NumPy ile yazılmış karşılıkları `npcompat.py` dosyasındadır:

| SciPy | npcompat | Kullanım |
|---|---|---|
| `ndimage.label` (3×3, 8-bağlı) | `label8` (BFS, satır öncelikli etiket sırası) | hava termal adayları, kara hipotez bölgeleri |
| `ndimage.find_objects` | `find_objects` | aynı |
| `ndimage.binary_dilation` | `binary_dilation` (kaydırmalı OR, kenar dışı 0) | hava 9 px gruplama, derinlik halkası |
| `optimize.linear_sum_assignment` | `linear_sum_assignment` (Kuhn-Munkres) | hava birebir eşleştirme (Hungarian) |

SciPy kuruluysa SciPy, değilse npcompat kullanılır. Hangisinin kullanıldığı çıktıdaki `array_backend` alanında yazar. Algoritma, eşik ve eşleştirme kuralı değişmedi.

**Algoritmik davranışın değişmediği şu şekilde test edildi:**
- **SciPy ile birebir karşılaştırma** (`tests/test_v2.py`):
  - Rastgele maskelerde etiketler, nesne pencereleri ve dilatasyon aynı.
  - Kapı dışı (1e6) girdiler içeren 300 rastgele dikdörtgen maliyet matrisinde atama birebir aynı.
- **Uçtan uca karşılaştırma:** `tools/regression.py`, 1045 kare çalıştırmasında (456 kara karesi × 2 profil + 133 hava karesi) `BACKEND="numpy"` çıktısının SciPy çıktısıyla aynı olduğunu doğruladı. Gecikme dışındaki tüm alanlar karşılaştırıldı.

## 4. Yerelde Python 3.10 + ORT 1.20.1 denemesi (x86_64; ARM64 değil)
Kartın yazılım sürümleri x86_64 WSL2 üzerinde, uv ile indirilen CPython 3.10.12 kullanılarak kuruldu. SciPy ve cv2 **kurulmadı**.

| Ortam | pytest | gemstone_check | Replay (PC raporuyla) |
|---|---|---|---|
| Py 3.10.12, ORT 1.20.1, Pillow 10.4.0, NumPy 1.21.6, SciPy yok | 55 geçti, 4 atlandı (SciPy/cv2 karşılaştırma testleri) | OK: 9 durum, kutu/güven farkı 0 | gecikme ve sürüm alanları dışında **fark yok** (sayısal fark 0) |
| Py 3.10.12, ORT 1.20.1, Pillow 10.4.0, NumPy 2.2.6, SciPy yok | 55 geçti, 4 atlandı (aynı nedenle) | OK: 9 durum, kutu/güven farkı 0 | gecikme ve sürüm alanları dışında **fark yok** (sayısal fark 0) |

Kanıt dosyaları: `reports/GEMSTONE_CHECK_py310_ort1201_*_x86.json`, `reports/REPLAY_V2_py310_ort1201_*.json`. Bu ortamın CPU'su PC'dir; buradaki gecikme değerleri kart performansı **değildir**.

## 5. Kartta yapılacak kontrol (sonraki uzaktan erişim oturumu)
```
python3 -c "import platform,numpy,PIL,onnxruntime;print(platform.machine(),numpy.__version__,PIL.__version__,onnxruntime.__version__)"
python3 -c "import scipy" || echo "scipy yok: npcompat kullanılacak"
python3 tools/gemstone_check.py --out reports/GEMSTONE_CHECK_kart.json             # davranış, PC referansıyla
python3 tools/gemstone_check.py --latency 50 --out reports/GEMSTONE_CHECK_kart.json  # kart gecikmesi (isteğe bağlı)
```
`gemstone_check.py` yalnızca numpy, Pillow ve onnxruntime ister; pytest, SciPy, cv2 ve psutil gerekmez. Çıktı `reports/GEMSTONE_REFERENCE.json` (PC, ORT 1.32.0) ile karşılaştırılır. Statüler, kanıtlar ve hipotezler birebir aynı olmalıdır. Kutu ve güven için 0,1 px / 0,001 tolerans vardır ve en büyük fark raporlanır.

## 6. Açık noktalar ve riskler
- ARM64 üzerinde ORT 1.20.1 çekirdekleri x86'dan farklıdır; kutu ve güvende çok küçük sayısal farklar olabilir. Tolerans aşılırsa `gemstone_check` bunu raporlar. Yalnızca kartta doğrulanabilir.
- Karttaki NumPy sürümü bilinmiyor. 1.21.6'dan düşükse ORT 1.20.1'in kendi gereksinimi zaten karşılanmıyordur.
- SciPy'siz yolda `label8` saf Python BFS'tir. Hava fuzyon süresi kartta ölçülmelidir: sıcak piksel sayısı arttıkça süre uzar. PC'de ve SciPy'siz ortamda ölçülen değerler kart sonucu değildir.
- RAM: PC'de model yüklemesinden sonra RSS ≈ 236 MB (iki ORT oturumu). Kartta ölçülmedi.
