# R17.5 • A003 görüşler arası yüzey karşılaştırması

bash baslat.sh R174_piUEZxQx içinden her sabit kameranın ilk eşzamanlı RGB, termal ve derinlik üçlüsünü işler. ROS, Gazebo veya kart bağlantısı gerektirmez. NumPy ile kayıtlı kutu geometrisi, ardından Pillow ve ONNX Runtime CPU ile aynı altı karede yeni çıkarım yapılır. bash baslat.sh --geometry sadece ilk bölümü çalıştırır. R175_*.zip Downloads veya HOME altında oluşur. Kaydedilen süreler tek kare ölçümüdür. Model ve kameralar gerçek zamanlı çalıştırılmıyor.

Kaynak kutuları recorded.json, örnek analiz reference.json. Çıktıda recorded.json eski kutulara, inference.json yeni çıkarıma dayanır. 160 piksel kırpmada tek destekli kutu olan her konumdan bir gözlem kullanılır. 96 piksel ve tam kareler review alanında kalır. Bu seçim R17.4 sonrası keşif amaçlı yapılmıştır. Tespit oranı bağımsız test başarısı değildir.

Arşivdeki aynı pozlu sanal kameralar için 320×240, 80 derece yatay görüş, merkez (159,5, 119,5), eksenel derinlik ve sensör ofseti (0,36, 0, 0,12) m kullanılır. Gazebo kamera pozlarıyla 300–318 K sıcak pikseller dünya eksenlerine taşınır. surface_xyz_m görünen noktaların bileşen bazlı medyanıdır. median_xyz_gap_m iki medyanın Öklid uzaklığıdır. nearest_median_m çift yönlü en yakın komşu uzaklıklarının medyanını verir. Küçük farklar aynı yüzeyle uyumludur. Ortak poz hatası, kısmi örtülme ve benzer sıcak nesneler yanlış eşleşmeye neden olabilir. 4 m altı sayımlar yalnızca betimseldir. Üçü de aynı simülasyon sahnesinde alınmıştır.

Bu deney gövde merkezi, hedef kimliği veya geçerli map dönüşümü sağlamaz. Derinlik çelişkisi korunur. Kamera pozları simülatörden alınmıştır. Canlı navigasyon, hareket veya STOP kilidi işlemi yoktur.
