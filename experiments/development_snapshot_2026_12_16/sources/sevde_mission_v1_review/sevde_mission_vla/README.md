# SAHRA: VLA üst düzey görev karar mekanizması

## Kapsam
Beş sınıflı VLA önerilerini değerlendiren ve üç ek deterministik karar üreten offline/mock FSM. Model mimarisi, ağırlıklar, eğitim ve ONNX export değiştirilmemiştir.

| ID | Karar |
|---|---|
| 0 | EXPLORE |
| 1 | VERIFY |
| 2 | APPROACH |
| 3 | REPORT |
| 4 | STOP |
| 5 | CHANGE_VIEWPOINT |
| 6 | REPLAN |
| 7 | NEXT_VICTIM |

HOLD dokuzuncu karar değildir; onay bekleme çıktısıdır. Bütün çıktılar hareket yetkisi vermez ve Supervisor onayı gerektirir.

## Kullanım
Python 3.12, pytest. Paket üst dizininden `python3 -m pytest sevde_mission_vla/tests/ -q`.
`MissionFSM("mission_001", stop_store_path="stop.sqlite")` ile kalıcı STOP deposu kullanılabilir. Girdi sözlüğü `evaluate(data)` ile değerlendirilir; çıktı `to_dict()` ile alınır. Örnekler examples/ dizinindedir.

## Yapı
- policy/: sözleşme, doğrulama ve FSM
- memory/: rota toparlanma ve SQLite STOP deposu
- integration/: mock Supervisor (plan, start, cancel, status, verify_arrival, observe, acknowledge_replan)
- tests/: birim ve ardışık senaryolar
- examples/: sekiz sentetik JSON örneği
- docs/: geçiş kuralları ve entegrasyon notları
- reports/: ham test çıktısı ve kaynak denetimi

## Güvenlik ve sınırlar
STOP önceliklidir; otomatik kilit açma yoktur. REPLAN güvenli duruş ve iptal onayı gerektirir. NEXT_VICTIM başarılı rapor geçmişi ve hedef onayı gerektirir. CHANGE_VIEWPOINT tekrarında onay beklenir. Mock start hareket başlatmaz, verify_arrival gerçek varış kanıtı üretmez.

Gerçek ONNX ve Supervisor sözleşmeleri beklenmektedir. ROS2/Nav2 bağlantısı ve gerçek robot testi yapılmamıştır. Kanıt bayraklarının doğruluğu dış sistemlere bağlıdır. İki saniyelik kanıt yaş sınırı ve kimlik sıralamalı aday seçimi geçici mock tercihleridir. Engel bayrağı çözülmemiş tehlike olarak STOP üretir. Hedefsiz rota toparlanması desteklenmez. Görüş değişiminde gerçek yeni gözlem kimliği ve retry sınırı henüz doğrulanmaz. Geçiş onayları mock verileridir; olay kaynağı doğrulanmaz. STOP dışındaki hafıza süreç belleğindedir; otomatik yeniden başlatma kurtarması yoktur. STOP kalıcılığı aynı görev kimliği ve sağlam aynı SQLite dosyasına bağlıdır; silinme, görev kimliği değişimi ve eşzamanlı karar yarışları kapsam dışıdır. Gerçek güvenlik otoritesi Supervisor olmalıdır. Testler yalnızca kapsanan senaryoları doğrular.

V9 veri toplama, STOP veri seti ve model eğitimi bu teslimin dışındadır.
