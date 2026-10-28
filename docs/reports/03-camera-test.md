# Kamera Bağlantılarının Doğrulanması

## 1. Amaç

Laptop kamerasından ve Windows üzerinden bağlanan telefon
kamerasından OpenCV ile görüntü alınabildiğini doğrulamak.

## 2. Yöntem

scripts/check_camera.py betiği kullanılmıştır. Kamera kaynağı
--camera parametresiyle seçilmiştir.

Her kamera ayrı çalıştırılmış, canlı görüntü gözle kontrol
edilmiş ve test sonunda kamera bağlantısı kapatılmıştır.

## 3. Kullanılan Komutlar

- python scripts/check_camera.py --camera 0
- python scripts/check_camera.py --camera 1

## 4. Gözlenen Sonuçlar

| Özellik | Laptop kamerası | Telefon kamerası |
|---|---|---|
| Kamera numarası | 0 | 1 |
| OpenCV arka ucu | MSMF | MSMF |
| Alınan görüntü boyutu | 640 × 480 | 1280 × 720 |
| Canlı görüntünün gösterilmesi | Başarılı | Başarılı |
| Test sonunda bağlantının kapatılması | Başarılı | Başarılı |

Kamera numaraları mevcut oturumda doğrulanmıştır.
Cihaz bağlantılarının değişmesi numaraları etkileyebilir.

## 5. Sonuç ve Sınırlamalar

Her iki görüntü kaynağına da OpenCV üzerinden erişilmiştir.
Kamera seçimi parametreyle yapılabilmektedir.

Belirtilen çözünürlükler testte alınan görüntü boyutlarıdır;
cihazların desteklediği maksimum çözünürlükler değildir.

Telefon kamerası bu testte daha yüksek çözünürlük sağlamıştır.
Bunun KKD tespit başarısına etkisi henüz ölçülmemiştir.

FPS, gecikme, uzun süreli bağlantı kararlılığı ve bağlantı
kopması senaryoları bu test kapsamında değerlendirilmemiştir.
Nesne tespiti henüz uygulanmamıştır.

## 6. Görsel Kanıtlar

### Laptop Kamerası

![Laptop kamerasından alınan görüntü](../screenshots/03-laptop-camera.png)

Şekil 1. Kamera 0 üzerinden laptop kamerasından görüntü alınması.

### Telefon Kamerası

![Windows üzerinden bağlı telefon kamerasından alınan görüntü](../screenshots/04-phone-camera.png)

Şekil 2. Kamera 1 üzerinden telefon kamerasından görüntü alınması.