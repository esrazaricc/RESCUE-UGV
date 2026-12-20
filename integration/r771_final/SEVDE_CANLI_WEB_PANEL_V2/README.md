# SEVDE CANLI WEB PANEL V2

## Amac

Mevcut RESCUE-UGV web paneline canli VLA karar,
kazazede takibi ve gorev telemetrisi eklenmistir.

Panel salt okunur izleme arayuzudur.
Motor komutu veya navigasyon hedefi gondermez.

## Baslatma

ROS2 Jazzy ve mevcut panel Python bagimliliklari
kurulu olmalidir.

Panel klasorunde:

    bash baslat.sh

Tarayici:

    http://127.0.0.1:8765

ROS_DOMAIN_ID calisan sistemle ayni olmalidir.
Varsayilan baslatma ayarlari Sevde V5 ortamiyla uyumludur.
Ekip kendi sistemine gore ayarlamalidir.

## Gorev komutu logu

R48 gorev yoneticisinin --log ile kullandigi
JSONL dosyasinin gercek yolunu belirtin:

    export RESCUE_VLA_COMMAND_LOG=/gercek/yol/mission.jsonl
    bash baslat.sh

Panel logu sadece okur.

Son log komutu, gercek yurutme kaniti degildir.
Log yasi gosterilir; oturum eslesmesi dogrulanmaz.

## ROS2 veri kaynaklari

- /rescue/r46/model
- /rescue/vla/victims
- /rescue/vla/mission_status
- /rescue/vla/aerial_status
- /rescue/vla/decision_ack
- /rescue/vla/events
- /rescue/vla/reports
- /plan

Mevcut kamera, odometri, lidar, TF ve Nav2
baglantilari korunmustur.

VLA topic adresleri RESCUE_VLA_<KEY>_TOPIC
ortam degiskenleriyle ayarlanabilir.
Rota topic'i RESCUE_PLAN_TOPIC ile ayarlanabilir.

R48 guvenlik kontrolundeki abone sayisini
bozmamak icin /rescue/vla/decision konusuna
varsayilan olarak abone olunmaz.

## Gosterilen bilgiler

- Kara ve hava RGB, termal ve derinlik
- Ham VLA karari
- ONNX cikarim suresi
- Kazazede adaylari
- Secilen hedef ve gecici map koordinatlari
- Maskelenmis model logitleri
- Robot konumu ve izlenen yol
- Uyumlu frame varsa planlanan rota
- Ziyaret, dogrulama ve raporlama bilgileri
- Zaman damgali karar gecmisi
- Gorev durumu ve son log komutu

Model logitleri olasilik yuzdesi degildir.
Termal ve derinlik goruntuleri normalize edilir.

## Gerceklestirilen testler

19.12.2026:

- VLA adaptor testleri: 11/11 PASS.
  Son iki adaptor guncellemesinden once yapilmistir.
- Gazebo canli kamera testi: 6/6 goruntu.
- Canli robot odometrisi: goruldu.
- Tarayici arayuzu: acildi.
- Son Python soz dizimi ve HTML ID kontrolleri.

## Bilinen sinirlar ve ekip kabul testi

Gercek VLA ONNX modeli yerel bilgisayarda
bulunmadigindan canli model testi yapilmamistir.

Ekip kendi VLA sisteminde su kontrolleri yapmalidir:

1. Gercek model karari, sure ve hedef skorlari.
2. Gorev durumu ile gercek uygulanan aksiyon uyumu.
3. JSONL gorev komutu baglantisi.
4. Ziyaret olaylarinin oturum kimligi uyumu.
5. Aktif Nav2 rota gosterimi.
6. Son guncellemelerden sonra tarayici testi.
7. Guvenlik topic abone sayilarinin korunmasi.

Gorev aksiyonu Supervisor state alanindan
yorumlanir; bagimsiz fiziksel yurutme kaniti degildir.

Ziyaret sayaci panelin mevcut oturumunda tutulur.
Panel yeniden baslatilirsa gecmis ziyaretler yuklenmez.

Rota ve odometri farkli koordinat sistemindeyse
planlanan rota ust uste cizilmez.

Veri guncelligi yerel mesaj alim zamanina dayanir.
Karar gecmisi sinirli sayida kayit tutar.

V1 kaynaklari degistirilmemistir.
