# R15.2 | Gazebo hava kamerası

Gazebo ve hava köprüleri çalışırken WSL Ubuntu'da `bash baslat.sh` komutunu çalıştır. Simülatörü açmaz. ROS 2 Jazzy, /clock, /aerial/rgb, /aerial/thermal, /aerial/depth, eşzamanlı camera_info ve world TF gerekir. Yerel ROS domain varsayılanı 0. R9.5 ile aynı Python ortamlarını arar. NumPy, Pillow, ONNX Runtime ve karşılaştırma için SciPy gerekir.

Yaklaşık 70 saniye içinde en fazla 6 eşzamanlı kare üçlüsü kaydeder. Kaydı tamamladıktan sonra V6.2 hava modellerini çalıştırır. Aynı görüntüler bir defa sayılır. Aday sayısı, bağımsız bakış açısı ve doğrulanmış insan sayısı farklıdır. Tek kamera bakışı ve görünmeyen kişiler için başarı garantisi yoktur. Robot hareketi, Nav2, STOP dosyaları ve sentetik radar bu testin dışındadır.

Windows Downloads içindeki R152_ arşivinde inventory.json adayları ve comparison.json karşılaştırmayı içerir. Dünya dosyası ancak adaylar yazıldıktan sonra ayrı işlemde okunur. Karşılaştırma ~/rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf içindeki OBJ görsel merkezlerini kullanır. Açık oturumla aynı olduğu otomatik doğrulanamaz. Simülatörde elle taşınan modeller diske kaydedilmemişse kıyaslama geçersizdir. 60 cm yalnız çevrimdışı puanlama eşiğidir. Kayıt sorunu olursa console.log ve varsa streams.json dosyalarını incele.

Gazebo kapalıyken `bash baslat.sh --replay` R9.6 arşivindeki tek RGB, termal ve derinlik üçlüsünü yeniden işler. Canlı mod otomatik olarak bu moda geçmez.
