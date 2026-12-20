# R77.1 — Gazebo kamera eşleme ve alarm güncellemesi

Mevcut R72 çalışma dizini ve R77 bağımlılıkları gerekir. Bu klasördeki iki Python dosyasını ve alarm77.html dosyasını aynı çalışma dizinine kopyalayın. Önceki alarm sayfasında yerel değişiklik varsa önce yedekleyin.

Gazebo arayüzüyle yeni görev için R72 ortamında `python r771.py --gazebo` çalıştırın. Önceki bir görevden devam etmek için `--resume KAYIT_KIMLIGI` ekleyin. Kayıtlar ve model ağırlıkları bu güncellemeye dahil değildir.

İlk taramadan sonra kamera eşlemesi zaman aşımına uğrarsa diğer uygun görüşler denenir. SIM_VERIFIED yalnızca simülasyon ölçütlerini ifade eder. Çevrimdışı kontroller geçti. Bu sürümün Gazebo testi henüz yapılmadı.

