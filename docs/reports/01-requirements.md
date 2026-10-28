# Proje Gereksinimleri

## 1. Belge Durumu

Bu belge gereksinim taslağıdır. Uygulama ve test sonuçları
içermez. Performans hedefleri ilk model denemesinden sonra
sayısal olarak kesinleştirilecektir.

## 2. Problem Tanımı

İnşaat çalışma alanlarında koruyucu ekipman kullanımının
sürekli gözle kontrol edilmesi zaman ve dikkat gerektirir.

Bu proje, kamera görüntüsündeki çalışanların üzerinde
gerekli ekipmanların görünür kullanımını değerlendirerek
olası eksikliklerin fark edilmesine yardımcı olmayı amaçlar.

## 3. Kullanım Senaryosu

Kullanıcı kamera veya video kaynağını seçer. Görüntü üzerinde
bir izleme alanı belirler ve bu alanda kontrol edilecek
ekipmanları seçer.

Sistem, alandaki çalışanları ve ekipmanları değerlendirir.
Olası eksiklik belirlenen süre boyunca devam ederse uyarı
oluşturur ve olay kaydını saklar.

Aynı alanın ekipman kuralları bütün çalışanlara uygulanır.

## 4. İlk Sürümün Kapsamı

- Tek bilgisayar ve tek görüntü kaynağı
- Webcam veya kayıtlı video
- Kullanıcı tarafından belirlenen tek izleme alanı
- Baret, reflektif yelek ve koruyucu gözlük kontrolü
- Ekipmanın ilgili çalışanın üzerinde değerlendirilmesi
- Ekranda uyarı ve yerel olay geçmişi
- Kontrollü ortamda deney ve ayrı test görüntüleriyle değerlendirme

Koruyucu gözlük kontrolünün çalışma mesafesi ve sınırlamaları
erken uygulanabilirlik denemesinde belirlenecektir.

## 5. Kapsam Dışı Konular

- Yüz tanıma ve çalışan kimliğini belirleme
- Kişisel çalışan profili ve kişiye özel ekipman kuralları
- Ekipmanın fiziksel sağlamlığını veya sertifikasını doğrulama
- Çoklu kamera ve mobil uygulama
- Eldiven, maske ve iş ayakkabısı kontrolü
- Otomatik ceza veya disiplin kararı

## 6. İşlevsel Gereksinimler

| Kod | Gereksinim |
|---|---|
| FR-01 | Kullanıcı webcam veya kayıtlı video seçebilmelidir. |
| FR-02 | Kullanıcı tek bir izleme alanı belirleyebilmelidir. |
| FR-03 | Baret, yelek ve gözlük kontrolleri ayrı ayrı açılıp kapatılabilmelidir. |
| FR-04 | Ekipmanlar ilgili çalışanın görüntüdeki konumuyla ilişkilendirilmelidir. |
| FR-05 | Her gerekli ekipman için tespit edildi, olası eksiklik veya değerlendirilemiyor sonucu üretilmelidir. |
| FR-06 | Olası eksiklik ayarlanabilir süre boyunca devam ederse uyarı oluşturulmalıdır. |
| FR-07 | Olay zamanı, alan ve ekipman türü yerel olarak kaydedilmelidir. |
| FR-08 | Kullanıcı olay geçmişini görüntüleyebilmelidir. |
| FR-09 | Kamera açılamaması ve okunamayan video gibi durumlarda açıklayıcı hata gösterilmelidir. |

## 7. Temel Kabul Senaryoları

| Senaryo | Beklenen davranış |
|---|---|
| Çalışanın başında baret görülüyor | Baret tespit edildi olarak gösterilir. |
| Baret elde veya masada bulunuyor | Çalışanın başında takılı kabul edilmez. |
| İki çalışandan yalnızca birinde ekipman var | Birinin ekipmanı diğerini uygun göstermez. |
| İlgili vücut bölgesi görüntüde değerlendirilemiyor | Kesin eksiklik yerine değerlendirilemiyor sonucu verilir. |
| Gözlük kontrolü kapalı | Gözlük için eksiklik uyarısı üretilmez. |
| Çalışan izleme alanının dışında | Bu alanın ekipman uyarısı üretilmez. |
| Eksiklik belirlenen süreden kısa sürüyor | Süre koşuluna bağlı uyarı oluşturulmaz. |
| Geçerli eksiklik süre koşulunu karşılıyor | Uyarı ve olay kaydı oluşturulur. |

Bu senaryolar test hedefleridir; başarıyla çalıştıkları
henüz doğrulanmamıştır.

## 8. Kalite ve Değerlendirme

Nesne tespiti; sınıf bazında precision, recall ve mAP ile
değerlendirilecektir.

Uyarı mekanizması ayrıca yanlış uyarı, kaçırılan eksiklik
ve uyarı gecikmesi açısından ölçülecektir.

Uygulamanın FPS değeri, kullanılan donanım ve görüntü
çözünürlüğü belirtilerek raporlanacaktır.

Kod, yapılandırmalar ve belgeler Git ile sürümlenecektir.
Kurulum ve çalıştırma adımları tekrar uygulanabilir biçimde
belgelenecektir.

## 9. Mevcut İmkânlar ve Açık Noktalar

- Webcam ve baret mevcuttur.
- Yelek ve koruyucu gözlük temini henüz kesinleşmemiştir.
- Veri seti, model ve Python ortamı henüz doğrulanmamıştır.
- Gözlüğün değerlendirilebildiği mesafe pilotta ölçülecektir.
- Sayısal kabul eşikleri pilot sonuçlarından sonra,
  nihai testler yapılmadan önce belirlenecektir.