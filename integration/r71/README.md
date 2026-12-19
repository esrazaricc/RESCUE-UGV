# RESCUE-UGV R71.4

## Live VLA and Persistent Mission Memory

Tarih: 19 Aralik 2026
Durum: Experimental / Gazebo Simulation

## Tamamlanan bilesenler

- Gercek ONNX VLA cikarimi
- RGB, termal ve depth tabanli algilama
- Dort goruslu offline aday fuzyonu
- Kalici aday hafizasi
- VLA karar denetimi
- Hedef uygunluk filtresi
- Iki goruslu canli VLA entegrasyonu
- Aday siralamasi kararlilik testi
- Sevde panel API altyapisi

## Test sonuclari

| Test | Sonuc |
|---|---|
| Offline aday sayisi | 8 |
| VLA destekli aday | 8 |
| Canli secime uygun aday | 6 |
| Inceleme bekleyen aday | 2 |
| Canli ONNX VERIFY | 48/48 |
| Kabul edilen VERIFY | 10 |
| Siralama kararlilik testi | 10/10 |
| Iki goruslu eslesme | 5 |
| Cozulemeyen canli eslesme | 0 |
| Filtrelenen aday gozlemi | 480 |
| Hareket yetkisi | Kapali |
| Dogrulanan kazazede | 0 |

## Ana dosyalar

- r71_memory.py: Kalici aday hafizasi
- r71_audit.py: Karar denetimi
- r71_fusion.py: Hedef uygunluk katmani
- r71_live.py: Canli ONNX VLA entegrasyonu
- vla_runtime.py: ONNX model calistiricisi
- r70_live.py: Gazebo sensor altyapisi
- drive70.py: Deneysel navigasyon altyapisi
- controller.py: Hareket kontrol altyapisi
- sevde_api.py: Salt okunur panel API
- r71_memory.json: Aday hafizasi
- r71_fusion.json: Hedef uygunluk verisi

## Sahra - Yari Otonom Mekanizma

Sahra'nin gelistirme kapsaminda:

1. Operator hedef secimi ve onayi
2. World-map koordinat donusumu
3. Lokalizasyon dogrulamasi
4. Nav2 rota planlama
5. Guvenli hareket kontrolu
6. Engel ve acil durdurma mekanizmasi
7. Hedefe ulasma ve yeniden gozlem
8. Sevde paneline gorev durumu aktarimi

VLA VERIFY karari dogrudan hareket emri degildir.

Operator onayi, lokalizasyon, rota guvenligi
ve hareket izinleri ayri dogrulanmalidir.

## Ortam

- Ubuntu 24.04
- ROS 2 Jazzy
- Gazebo Harmonic
- Python 3.12
- ONNX Runtime
- NumPy
- OpenCV

## Calistirma

Bu dizinden, gerekli Python ve ROS 2
bagimliliklari kurulduktan sonra:

    python3 r71_live.py

Izleme paneli:

    http://127.0.0.1:8767/

Sevde API:

    http://127.0.0.1:8770/api/v1/vla

Sevde API ayri baslatilir.
Es zamanli entegrasyon henuz dogrulanmamistir.

## Bilinen sinirlamalar

- Sistem yalnizca simulasyonda test edilmistir.
- Model son canli testte sadece VERIFY uretmistir.
- Temporal VLA karar mekanizmasi dogrulanmamistir.
- Dort gorusun canli entegrasyonu tamamlanmamistir.
- T007 ve T008 yeniden gozlem gerektirir.
- World-map kaydi dogrulanmamistir.
- Yari otonom navigasyon gelistirme asamasindadir.
- Fiziksel hareket yetkisi kapali tutulmalidir.
- Temiz kurulum ve tasinabilirlik testi beklemektedir.

