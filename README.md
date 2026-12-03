# PPE Safety Monitor — Windows teslim paketi

Bu bitirme projesi, tek izleme alanında kimlik bilgisi toplamadan KKD durumunu kamera veya kayıtlı video üzerinden değerlendirir.

## GitHub kaynak kopyası

[Windows demo ZIP'ini indir](https://github.com/mnalsaleh/ppe-safety-monitor/releases/download/windows-demo-2026-11-30/PPE_Safety_Monitor_Windows_2026-11-30.zip)

Bu dal 30 Kasım 2026 Windows demosunun kaynaklarını içerir. Kamerayla hazır kullanım için üç modelin de bulunduğu `PPE_Safety_Monitor_Windows_2026-11-30.zip` dosyasını kullan. GitHub kaynak kopyasını kullanıyorsan aynı ZIP'ten şu dosyaları belirtilen göreli konumlara kopyala:

- `models/koruyucu_gozluk_v6.pt`
- `outputs/core_final_runs/core_v10_final_candidate_20261031_160809_311374/weights/best.pt`
- `outputs/eldiven_v3_veri/pilot_el_siniflandirma_20261130_01/egitim/weights/best.pt`

ZIP'in SHA-256 özeti: `2eb5f86f7bb88a52984e44d3e3a688a796f51d72070624ec91534c9a03740b64`. `DOSYA_OZETLERI.sha256` ve `PAKET_DOGRULAMA.json` özgün ZIP'e aittir. [Önceki baret ve yelek demosunun kılavuzu](DEMO_BASLANGIC.md) geçmiş sürümü açıklar.

Kamera önizlemesi baret, reflektif yelek, koruyucu gözlük ve eldiveni gösterir. Kamera yerine kayıtlı video da kullanılabilir. İzleme alanı, kamera penceresindeki yeşil çerçevedir.

## Kurulum

ZIP'in tamamını yazılabilir bir klasöre çıkar. Paket klasöründe PowerShell aç. Kurulum için **64 bit Python 3.12** ve paket depolarına erişim gerekir. Proje iki Python ortamı oluşturur. Ana ortam YOLO ve eldiven sınıflandırıcıyı, MediaPipe ortamı el bölgesi tespitini çalıştırır.

    .\Kurulum.cmd
    .\Baslat.cmd --check-only

Komutlar sırayla çalıştırılmalıdır. Model kontrolü ana model sınıflarını, gözlük modelini ve eldiven bileşeninin hazır olduğunu terminalde gösterir.

Kurulum Python'u bulamazsa 64 bit Python 3.12 çalıştırılabilir dosyasının tam yolunu ilk parametre olarak ver.

    .\Kurulum.cmd "C:\Python312\python.exe"

Yerel wheel dosyaların varsa bulundukları klasörü ikinci parametre olarak ver. Bu kurulum yolu paket indekslerine bağlanmadan çalışır.

    .\Kurulum.cmd "C:\Python312\python.exe" "C:\wheels"

## Kamera

    .\Baslat.cmd

Fareyle izleme alanını çiz ve **Enter**'a bas. **C** ile tüm kareyi seçebilirsin. **Esc** veya **Q** ile çık. Baret, yelek ve gözlük için **Aday eşleşti** durumu ilgili karedeki tespit eşleşmesini gösterir. Eldiven satırı izleme alanındaki görünür ellere aittir. El görünmediğinde **Belirsiz** gösterilir. **E** tuşu o karenin eldiven durumunu terminale yazar.

## Süreli uyarı ve SQLite geçmişi

    .\Baslat.cmd --alert-after 2
    .\Baslat.cmd --history

İzleme alanındaki tek kişinin ilgili vücut bölgesi görünürken **V** ile görünürlüğü onayla. İki saniye süren olası baret, yelek veya koruyucu gözlük eksikliği yerel olay geçmişine kaydedilir. **V** ile onayı durdurabilirsin. Veritabanı paket içindeki outputs\ppe_events.sqlite3 dosyasıdır. Eldiven, pilot önizleme durumudur.

## Kayıtlı video ve otomatik testler

    .\Baslat.cmd --video "C:\videolar\ornek.avi" --headless
    .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests

Cihaz otomatik seçilir. CPU üzerinden denemek için başlatma komutuna --device cpu ekle. Kurulumdan sonraki kamera, video ve geçmiş işlemleri yerelde yürür. Paket, eğitilmiş ağırlıkları, uygulama kaynaklarını, bağımlılık sürümlerini ve otomatik testleri içerir. DOSYA_OZETLERI.sha256 dosyası paket içeriğini doğrulamak için kullanılabilir.
