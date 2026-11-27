# Baret ve yelek demosunu çalıştırma

ZIP’i bir klasöre tamamen çıkar. PowerShell’i `scripts`, `outputs` ve `requirements-dev.txt` öğelerinin bulunduğu klasörde aç. Core v10 modeli pakette demonun beklediği konumdadır.

## Mevcut proje ortamıyla başlatma

Çalışan proje ortamının Python yolunu kullan. Aşağıdaki komutta yol, projenin Belgeler klasöründeki konumunu örnek alır.

```powershell
$python = "$env:USERPROFILE\Documents\ppe-safety-monitor\.venv\Scripts\python.exe"
& $python .\scripts\stage4_webcam_wear_status.py --check-only
```

Çıktı `Ready` ile başlamalı ve `Person`, `helmet`, `vest` sınıflarını göstermeli. Ardından kamera penceresini aç.

```powershell
& $python .\scripts\stage4_webcam_wear_status.py
```

Fareyle izleme alanını çiz ve Enter’a bas. Kişinin kutusundaki P numarasını alt panelde bul. “Aday eşleşti”, sistemin ekipmanı o karede ilgili kişiyle eşleştirdiğini gösterir. “Belirsiz”, o karede ilgili ekipman için eşleşmenin doğrulanamadığını belirtir. Giyilme doğrulaması, gözlük denetimi ve otomatik uyarılar bu demoda kapalıdır. Q veya Esc ile çık.

## Yeni bir Windows ortamında kurulum

Projenin denendiği yapı Windows, Python 3.12.10 ve NVIDIA RTX 3050 Laptop GPU kullanır. Aşağıdaki adımlar projedeki sürüm kaydını ve CUDA 13.0 paket kaynağını izler. 27 Kasım 2026 tarihinde aynı Windows bilgisayarında yeni bir Python 3.12 sanal ortamı oluşturuldu. Bu ortamda bağımlılık kontrolü başarılı oldu, 15 test ve 9 alt test geçti. Core v10 modeli yüklendi ve proje klasöründen başlatılan canlı kamera paneli açıldı. Komutları sırayla çalıştır. Bir komut hata verirse sonraki adıma geçmeden hata çıktısını kontrol et.

```powershell
py -3.12 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
& $python -m pip install -r .\requirements-dev.txt
& $python -m pip check
& $python -m pytest -q tests
& $python .\scripts\stage4_webcam_wear_status.py --check-only
```

Model kontrolü başarılıysa aynı PowerShell penceresinde demoyu başlat.

```powershell
& $python .\scripts\stage4_webcam_wear_status.py
```
