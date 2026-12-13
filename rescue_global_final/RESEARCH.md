# Enkaz ortamında keşif ve yönelimli geçilebilirlik

## Kaynaklar ve tasarıma etkisi

| Yaklaşım | Çalışmada kullanılan fikir ve sınırı | Kaynak |
|---|---|---|
| TARE, Cao ve diğerleri (RSS 2021) | Uzak keşif noktasıyla kısa yerel doğrulama ufkunu ayırma. Bu modül TARE'nin 3B hiyerarşik tur optimizasyonunu uygulamaz. | [Makale](https://roboticsproceedings.org/rss17/p018.html) · [Açık kaynak](https://github.com/caochao39/tare_planner) |
| GBPlanner, Dang ve diğerleri | Tünel benzeri dallanan ortamlarda çıkmazdan sonra erişilebilir alternatif arama. Yeni karar çağrısı güncel bağlı bileşeni arar. GBPlanner'daki örneklemeli 3B global grafiğin yerine yönelimli 2B OccupancyGrid kullanılır. | [Makale ve proje](https://www.autonomousrobotslab.com/gbplanner.html) · [Açık kaynak](https://github.com/ntnu-arl/gbplanner_ros) |
| Active SLAM, Placed ve diğerleri (2023) | Ölçüm alınabilecek pozları beklenen harita faydasına göre karşılaştırma. Burada fayda görünür bilinmeyen alan vekil metriğidir. Robot ve harita ortak entropisi veya loop-closure optimizasyonu hesaplanmaz. | [Derleme](https://indelman.github.io/ANPL-Website/Publications/Placed23tro.pdf) |
| Frontier Exploration, Yamauchi (1997) | Bilinen boş alan ve bilinmeyen alanın sınırındaki yeni ölçüm fırsatları. Modül robot ayak izi için güvenli duruşlardan sınırı görmeyi amaçlar. | [IEEE](https://ieeexplore.ieee.org/document/613851) |
| D* Lite, Koenig ve Likhachev (2002) | Harita değiştikçe yeniden planlama. Bu sürüm her snapshot'ta Dijkstra'yı baştan çalıştırır. Artımlı arama, büyük haritalardaki yeniden hesaplama maliyeti ölçüldükten sonra değerlendirilebilir. | [AAAI kaydı](https://ocs.aaai.org/Library/AAAI/2002/aaai02-072.php) · [Makale](https://www.cs.cmu.edu/~maxim/files/DLite_aaai02_abs.htm) |
| State Lattice, Pivtoraiko, Knepper ve Kelly (2009) | Konum ve yönelimin ayrı durum değişkenleri olması ve hareketlerin süpürülen geometriyle sınanması. Gerçek sürücüye özgü eğrilik, ivme ve zamanlama parametreleri modellenecekse kontrol girdisi kısıtlarına göre hareket primitifleri gerekir. | [Makale](https://doi.org/10.1002/rob.20285) · [Nav2 eklentileri](https://docs.nav2.org/rolling/configuration_and_development/navigation_plugins/) |
| FAR Planner, Yang ve diğerleri (2022) | Yeni gözlemler gelince görünürlüğü ve engel varsayımlarını güncelleme. Modül harita ve yerel hafıza izini günceller, fakat FAR'ın dinamik poligon grafiğini taşımaz. | [Makale](https://arxiv.org/abs/2110.09460) |

## Algoritma

1. **Katmanları eşle.** Proje içindeki `rescue_global_exploration.build` senkron hava depth verisinden zemin kanıtı çıkarır. Zemin kanıtı SLAM hücrelerine projekte edilir. Kara haritası bilinmeyen ve dolu hücreleri geçilebilir saymaz. Ayrı bir güvenilir hava engeli katmanı verildiğinde dolu hücre olarak işlenir.
2. **Yönelimli erişilebilirliği hesapla.** Mevcut kafes aramasını kullanarak her hücre için 45° aralıklı sekiz yönelim oluştur. Gövde boyutları ile dolgu, dikdörtgen ayak izini tanımlar. İleri ve geri doğrusal hareketler süpürülen dikdörtgenle kontrol edilir. Geri hareket maliyeti mesafenin 1.25 katı, 45° yerinde dönüş cezası 0.20 maliyet birimidir. Dönüş için çevreleyen disk gerekir. Başlangıç pozu hücre merkezi/yönelimle çakışmıyorsa disk ve yeniden merkezleme mesafesi de kontrol edilir. Dijkstra bir başlangıçtan bütün erişilebilir durumların maliyetini hesaplar.
3. **Görünür yeni alanı ölç.** En çok 4.5 m uzaklığa 360 ışın gönder, her ışının ilk bilinmeyen hücresinde veya engelde dur. Aynı hücreyi bir kez say. Robotun başlangıçtan zaten görebildiği hücreleri çıkar. `weighted_gain = çözünürlük² × (yeni_hücre + 0.25 × hava_zemin_destekli_yeni_hücre)`. Alternatiflerin sırası `weighted_gain / (1 + 0.25 × rota_maliyeti)` ile belirlenir. Skor eşit koşullarda daha kısa erişilebilir yolu tercih eder. Skor parametreleri deneysel varsayılanlardır.
4. **Alternatif üret.** Yenilik adayı doğrudan bilinmeyen hücreye çekilmez. Arama erişilen güvenli duruşlara odaklanır. 0.35 m civarı örnekleme, en çok 400 görüş değerlendirmesi ve 0.55 m öneri ayrımı varsayılandır. Başarısız hedefin yerel izi aynıysa aday geçici olarak bastırılır. Rota önceki geçitlerden ters yönde dönebilir. Hiç yenilik getiren erişilir nokta kalmazsa tanı `NO_NOVEL_REACHABLE_VIEW` olur.
5. **Kazazede hipotezlerini sırala.** Duruşun erişilebilirliğini, bütün kazazedeler için emniyet mesafesini ve adayın nominal konumuna bilinen boş hücrelerden görüşü kontrol et. Belirsizlik yarıçapını gözlem aralığına ve rota emniyet mesafesine uygula. Erişilebilir hipotezleri güven ağırlığı bölü `1 + rota_maliyeti` ile sırala. Yakın gözlemi fiziksel varış ya da semantik eşleşme olarak kaydetme.

Bilgi kazanımı raster ve sensör modeli yaklaşık olduğu için kazanım sayısı fiziksel ölçüm garantisi değildir. Robotun dönmesi için çevreleyen diskin tamamı boş olmalıdır. Bu tercih bazı fiziksel olarak mümkün manevraları reddedebilir. Yükseklik profili, eğim, gevşek zemin ve sarkan engellerin geçilebilirliği için 3B kanıt ve ayrı arazi modeli gerekir. Kazazede rayı nominal konuma gider ve kimlik doğrulamaz.

## Yeniden üretilebilir karşılaştırma

`OPENBLAS_NUM_THREADS=1 python test_exploration.py`. Sentetik haritalar kod içinde üretilir. Koridor karşılaştırmasında robot 0.92 × 0.42 m, geçit 0.70 m, çözünürlük 0.10 m. Uzak salon karşılaştırmasında iki yaklaşımın çıktı bütçesi ve çıktı anlamı ayrı olduğundan sayıların büyüklüğü başarı ölçüsü olarak karşılaştırılmaz.

| Senaryo | Karşılaştırma | Bu modülün ölçülen sonucu |
|---|---|---|
| Dar geçit | Aynı gövdeyi çevreleyen sabit yarıçaplı disk uzak odaya erişemedi | Yönelimli grafik uzak odaya erişti, ilk öneride 33 yeni hücre ve koridordan geri rota |
| İlerleme başarısızlığı | Belleksiz aynı duruş ve harita yine aynı hedefi seçti | Bellek işaretinden sonra ilk alternatif 1.00 m uzakta seçildi |
| İki kazazede | Öklid mesafesi duvar ardındaki `near_obstructed` adayını öne aldı | Erişilebilir duruşa sahip `reachable` ilk sıraya çıktı |
| Uzak salon frontier'ı | Mevcut `mission_graph_policy.graph_plans` 40 doğrulanmış kısa hedef önerisi döndürdü | 6 keşif hedefi ve bunların her biri için bağımsız MapGuard/duruş bölgesi kontrolünden geçen kısa rota parçası |

Sentetik şema testi canlı görevde kullanılan dosya adları, koordinat dönüşümü, kayıt kontrolü ve güven skoru içermeyen hava hedefiyle çalışır. Çıktılar simülasyon içindeki hareket, kapsama artışı veya kazazedeye fiziksel ulaşma metriği değildir.
