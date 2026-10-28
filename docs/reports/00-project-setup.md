# Proje Başlangıcı ve Sürüm Kontrolü Kurulum Raporu

## 1. Rapor Bilgileri

- Proje: PPE Safety Monitor
- Hazırlayan: Mohamad Nour ALSALEH
- Tarih: 28 Ekim 2026
- Aşama: Proje deposunun oluşturulması
- İncelenen başlangıç commit'i: 3f984eb

## 2. Amaç

Bu aşamanın amacı, geliştirme sürecindeki değişikliklerin
izlenebilmesi ve danışman tarafından incelenebilmesi için
yerel Git deposu ile GitHub bağlantısını oluşturmaktır.

## 3. Gerçekleştirilen Çalışmalar

VS Code terminalinde Git ve GitHub CLI araçları kontrol
edilmiştir. GitHub CLI kurulmuş ve hesap doğrulaması
tamamlanmıştır.

ppe-safety-monitor klasörü oluşturulmuş ve main dalı ile
Git deposu başlatılmıştır. Commit yazarı bilgileri proje
düzeyinde yapılandırılmıştır.

Projenin amacını ve planlanan kapsamını açıklayan README.md
dosyası hazırlanmıştır. Sanal ortam, ham veriler, model
ağırlıkları ve çalışma çıktıları için .gitignore kuralları
tanımlanmıştır.

İlk commit oluşturularak özel GitHub deposuna yüklenmiştir.

## 4. Kullanılan Araçlar

| Araç | Doğrulanan bilgi |
|---|---|
| Geliştirme ortamı | Visual Studio Code |
| Terminal | Windows PowerShell |
| Sürüm kontrolü | Git 2.56.0.windows.2 |
| GitHub komut satırı aracı | GitHub CLI 2.103.3 |
| Uzak depo | mnalsaleh/ppe-safety-monitor |
| Ana dal | main |
| Depo görünürlüğü | Private |

## 5. Doğrulama Sonuçları

| Kontrol | Sonuç |
|---|---|
| GitHub hesabıyla kimlik doğrulama | Başarılı |
| İlk commit'in oluşturulması | Başarılı: 3f984eb |
| Dosyaların GitHub'a yüklenmesi | Başarılı |
| Yerel ve uzak main dallarının uyumu | Güncel |
| Kaydedilmemiş değişiklik kontrolü | Çalışma alanı temiz |
| GitHub arayüzünde dosyaların görülmesi | Doğrulandı |

## 6. Sonuç ve Sınırlamalar

Projenin sürüm kontrolü altyapısı kurulmuş ve ilk yükleme
doğrulanmıştır. Bu aşama yalnızca depo ve dokümantasyon
başlangıcını kapsamaktadır.

Python ortamı, GPU erişimi, kamera ve KKD tespit modeli
bu aşamada test edilmemiştir. README.md içindeki uygulama
özellikleri henüz geliştirilmemiş hedefleri ifade etmektedir.

## 7. Sonraki Çalışma

Proje gereksinimlerinin belgelenmesi, kabul ölçütlerinin
belirlenmesi ve geliştirme ortamının doğrulanması planlanmaktadır.
## 8. Kurulum Kanıtı

![GitHub deposu ve başarılı sürüm kontrolü sonuçları](../screenshots/01-github-setup.png)

Şekil 1. İlk commit'in GitHub deposuna aktarılması ve yerel
main dalının uzak depoyla güncel olduğunun doğrulanması.