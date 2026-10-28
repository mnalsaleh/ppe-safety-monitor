# Geliştirme Ortamı Kurulum ve Doğrulama Raporu

## 1. Amaç

Bu aşamada projeye özel Python ortamı oluşturulmuş,
görüntü işleme ve nesne tespiti kütüphaneleri kurulmuş
ve GPU üzerinde temel hesaplama doğrulanmıştır.

## 2. Ortam Tercihleri

Proje bağımlılıklarını diğer projelerden ayırmak için
.venv adlı sanal ortam oluşturulmuştur.

Önceki nesne tespiti çalışmasıyla devamlılık sağlamak
amacıyla Python 3.12 kullanılmıştır.

PyTorch ve TorchVision, GPU desteği için resmî CUDA 13.0
paket kaynağından kurulmuştur:

https://download.pytorch.org/whl/cu130

Ultralytics, nesne tespiti geliştirme altyapısı olarak
kurulmuştur. OpenCV görüntü işleme ve kamera erişimi
için kullanılacaktır.

## 3. Doğrulanan Ortam Bilgileri

| Bileşen | Sürüm veya özellik |
|---|---|
| İşletim sistemi | Windows |
| Python | 3.12.10 |
| pip | 26.2.2 |
| PyTorch | 2.14.1+cu130 |
| TorchVision | 0.29.1+cu130 |
| Ultralytics | 8.4.191 |
| OpenCV | 5.0.0 |
| NumPy | 2.5.4 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| GPU belleği | 4096 MiB |
| NVIDIA sürücüsü | 610.74 |

## 4. Doğrulama Sonuçları

| Kontrol | Gözlenen sonuç |
|---|---|
| Python yürütülebilir dosyası | Projenin .venv klasöründe |
| PyTorch CUDA erişimi | True |
| GPU üzerinde matris çarpımı | Tamamlandı |
| Hesaplama cihazı | cuda:0 |
| Sonuç matrisinin boyutu | 1024 × 1024 |
| Sonuç elemanlarının sonlu olması | True |
| Paket bağımlılık kontrolü | No broken requirements found |
| Ultralytics ve OpenCV içe aktarımı | Başarılı |

GPU denemesinde rastgele oluşturulan bir matrisin
kendisiyle çarpımı yapılmış ve işlem tamamlanana kadar
CUDA senkronizasyonu beklenmiştir.

Bu kontrol temel GPU çalışmasını doğrular; model doğruluğu
veya ayrıntılı sayısal doğruluk değerlendirmesi değildir.

## 5. Sürüm Kaydı ve Yeniden Kurulum

Kurulu paketlerin sürümleri pip freeze ile
requirements-lock.txt dosyasına kaydedilmiştir.

Bu dosya mevcut ortamın paket sürümü dökümüdür.
Tek başına paket kaynaklarını ve işletim sistemi
gereksinimlerini açıklayan tam bir kurulum tanımı değildir.

Yeniden kurulumda CUDA destekli PyTorch ve TorchVision
önce belirtilen resmî kaynaktan kurulmalı, ardından
sürüm dosyasındaki diğer bağımlılıklar yüklenmelidir.

Sanal ortam .gitignore kurallarıyla Git dışında
tutulmuştur. Sürüm dosyası ise depoya eklenecektir.

## 6. Sonuç ve Sınırlamalar

Python ve GPU tabanlı geliştirme altyapısı temel
kontrollerden geçmiştir.

Henüz kamera testi, model çıkarımı, KKD veri seti incelemesi
ve model eğitimi yapılmamıştır. Bu aşamanın sonuçları
uygulamanın tespit başarısını göstermemektedir.

## 7. Teknik Kaynaklar

- Python venv belgeleri:
  https://docs.python.org/3.12/library/venv.html
- PyTorch kurulum belgeleri:
  https://pytorch.org/get-started/locally/
- Ultralytics belgeleri:
  https://docs.ultralytics.com/

## 8. Test Kanıtı

![PyTorch GPU erişimi ve matris çarpımı testi](../screenshots/02-gpu-test.png)

Şekil 1. RTX 3050 üzerinde CUDA erişiminin ve GPU üzerinde
1024 × 1024 matris çarpımının doğrulanması.