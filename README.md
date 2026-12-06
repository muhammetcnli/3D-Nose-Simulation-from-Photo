# Fotoğraftan 3D Burun Simülasyonu

Telefonla çekilmiş üç fotoğraftan (ön, sağ 45°, sol 45°) kişiye özgü, dokulu bir 3D kafa üretir.
Burnun kemerini, ucunu ve genişliklerini milimetre ya da derece cinsinden değiştirmenize ve
sonucu standart görünümlerde öncesiyle karşılaştırmanıza izin verir.

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht), 5–6 Aralık 2026. Ekip: Eren, Muhammet, Salih.

> Bilgilendirme amaçlı bir simülasyondur. Tıbbi tavsiye ya da cerrahi sonuç garantisi değildir.

<!-- TODO (Salih): demo sonrası ekran görüntüleri: yükleme, model, yan yana, kanıt modu, pafta -->

## Özellikler

| Kod | Özellik | Durum |
|---|---|---|
| F1–F2 | Üç zorunlu fotoğraf; eksik, bulanık ya da yanlış pozlu fotoğrafta Türkçe uyarı; sağ/sol karışırsa otomatik düzeltme | ✓ |
| F3–F4 | Kişiye özgü 3D kafa (FLAME, çok görüşlü oturtma) ve fotoğraflardan ten dokusu | ✓ |
| F5 | Fare ya da dokunmayla döndürme ve yakınlaştırma | ✓ |
| F6–F7 | 6 burun aracı (mm ve °); araç seçilince kamera aracın referans görünümüne geçer | ✓ |
| F8–F10 | Yan yana ve perde karşılaştırma, 6 standart görünüm | ✓ |
| F11 | Geri al (Ctrl+Z) ve sıfırla | ✓ |
| F12 | Düzenlenmemiş dokulu model (GLB) ve değişiklik listesi (JSON) dışa aktarma | ✓ |
| F15 | Ölçüm çizgileri: alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu | ✓ |
| F16 | Öncesi ve sonrası arasındaki farkın mm cinsinden renkli haritası | ✓ |
| F17 | 6 görünümün öncesi ve sonrası tek sayfada (PNG ya da PDF) | ✓ |
| F18 | Yüklemeden düzenlenebilir modele geçen sürenin ekranda gösterilmesi | ✓ |
| F19 | Telefona uyumlu arayüz; telefondan QR ile yükleme | ✓ |
| F13 | Video kullanımı | <!-- TODO (Muhammet) --> |
| F14 | 6 ek burun aracı: burun kökü yüksekliği (±3 mm), burun uzunluğu (±5 mm, nasion–uç ekseni boyunca), delikler arası köprü görünürlüğü (±3 mm), kanat açıklığı (±2 mm), eğrilik düzeltme (%0–100, sırtı kişinin kendi orta hattına çeker), uç üstü çukurluğu (±2 mm). Hepsi ölçek doğrulamasında ✓ | ✓ |

Ek özellikler:
- **Kanıt modu:** Model, oturtma sırasında bulunan kamerayla orijinal fotoğrafın üstüne bindirilir. Kişiye özgülük gözle doğrulanabilir.
- **Canlı klinik ölçüm paneli:** Ölçümler her değişiklikte güncellenir; değerler tipik aralığa göre renklendirilir.
- **Ölçek doğrulaması:** Her araç uç değerinde uygulanır ve modeldeki gerçek hareket ölçülür (kaydırıcıda 2 mm görünüyorsa modelde de 2 mm).
- **Hazır şablonlar** ve **ışık modları:** "Fotoğraf" modu ışıksızdır ve fotoğrafa en yakın görünümü verir. "Şekil" modu gölgelidir ve araçların etkisini belirginleştirir.

## Kurulum (Windows)

Gerekenler: Python 3.10–3.12, [uv](https://docs.astral.sh/uv/), Node.js 18 ya da üstü. NVIDIA GPU önerilir.

```powershell
# Python ortamı ve bağımlılıklar (~4,5 GB)
uv venv --python 3.12 backend\.venv
uv pip install --python backend\.venv torch --index-url https://download.pytorch.org/whl/cu126   # GPU yoksa --index-url'siz
uv pip install --python backend\.venv -r requirements.txt
backend\.venv\Scripts\activate

# Ön yüz
cd frontend; npm install; npm run build; cd ..
```

### Model dosyaları

Model dosyaları lisans nedeniyle repoda yoktur. `assets/flame/` klasörüne elle konur:

| Dosya | Kaynak |
|---|---|
| `flame2023_Open.pkl`, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz` | https://flame.is.tue.mpg.de (kayıt gerekir) |
| `face_landmarker.task`, `selfie_multiclass_256x256.tflite` | Google MediaPipe; indirme komutları `requirements.txt` içinde |

Sonra tek seferlik ön hesaplamalar yapılır (birkaç saniye; sunucu eksikse açılışta hangi komutun gerektiğini yazar):

```powershell
python -m backend.uv          # assets/flame/uv.npz: UV açılımı + texel → (üçgen, barycentric) tablosu
python -m backend.tools --refs   # assets/flame/nose_refs.json: burun referans noktaları (nasion, pronasale, ...)
python -m backend.tools --test   # 12 aracın mm / derece doğruluğu ve yırtılma testi → out/debug/tool_<id>.png
```

## Çalıştırma

```powershell
# Demo: API ve derlenmiş ön yüz tek porttan
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000
# → http://localhost:8000   (telefondan: yükleme ekranındaki QR kod)

# Geliştirme: ön yüz canlı yenilemeyle (ikinci terminal)
cd frontend; npm run dev   # → http://localhost:5173, /api istekleri 8000'e gider

# Komut satırından tek kişi
python -m backend.cli data/test-biz/<kisi>
```

Sunucu açılışta ekip fotoğraflarıyla (`data/test-biz/salih`) bir **ısınma işi** çalıştırır: modeller ve CUDA ilk işten önce yüklenir. Yükleme ekranında "Sistem hazır" görünene kadar bekleyin. Isınmayı kapatmak için `NOSE_WARMUP=0`, başka bir klasör için `NOSE_WARMUP=<klasör>` verin.
Model dosyaları yoksa ya da `NOSE_MOCK=1` ortam değişkeni verilmişse sunucu sahte pipeline ile çalışır ve yükleme ekranında kırmızı uyarı gösterir. Bu modu ön yüz geliştirmesi için kullanın.
Test üretimi prosedürü: [`docs/TEST_URETIMI.md`](docs/TEST_URETIMI.md).
Telefondan yüklemede Windows güvenlik duvarına "Özel ağlar" izni verilmeli. Telefon ve bilgisayar aynı Wi-Fi ağında olmalı.

## Donanım ve süreler

<!-- TODO (Muhammet): test üretimindeki ölçümler; adım süreleri report.json → timings içinde -->

| Donanım | Yüklemeden düzenlenebilir modele |
|---|---|
| Laptop, NVIDIA RTX 4060 (8 GB) | — sn |

## Mimari

Ayrıntılar: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```
Tarayıcı (Vite + Three.js)                  FastAPI (backend/server.py)
  yükleme → ilerleme → görüntüleyici   ⇄     pipeline.run:
  araç deformasyonu tarayıcıda,                1 preprocess  MediaPipe 478 nokta, segmentasyon, kalite uyarıları
  gerçek zamanlı (frontend/src/deform.js)      2 fit         FLAME çok görüşlü oturtma (poz, şekil, ifade)
                                               3 nose        burun ince ayarı
                                               4 texture     fotoğrafların UV'ye izdüşümü ve harmanlanması
                                               5 tools       araç ağırlıkları ve referans noktaları
                                               6 export      model.glb + tools.json + report.json
```

Her adım hata verirse bir yedeğe düşer ve kullanıcıya uyarı gösterir. Ön fotoğraf kullanılamıyorsa iş net bir mesajla durur.

**Burun neden kişinin kendi burnu?** <!-- TODO (Muhammet): burun landmark ağırlıkları, profil kaybı, nose.py -->

**Kaydırıcıdaki mm değeri modelde doğru mu?** Model FLAME'in metrik uzayındadır (birim metre). Ağırlığı 1 olan vertex'ler tam olarak kaydırıcı değeri kadar hareket eder; genişlik araçlarında referans çiftinin genişliği tam değer kadar değişir. Python referansı `backend/tools.py → apply_tools` ve JS uygulaması `frontend/src/deform.js` aynı formülü kullanır. `npm test` ve arayüzdeki "Ölçek doğrulaması" paneli bunu sınar.

## Kullanılan modeller ve lisanslar

| Bileşen | Lisans | Ticari kullanım |
|---|---|---|
| FLAME 2023 Open | CC-BY-4.0 | Evet (atıf gerekli) |
| MediaPipe FaceLandmarker, selfie_multiclass_256x256 | Apache-2.0 | Evet |
| PyTorch | BSD-3 | Evet |
| NumPy, SciPy, OpenCV | BSD / Apache-2.0 | Evet |
| Open3D, trimesh, xatlas | MIT | Evet |
| Pillow, pillow-heif | HPND / BSD-3 (libheif LGPL) | Evet |
| FastAPI, uvicorn, python-multipart | MIT / BSD | Evet |
| Three.js, Vite, qrcode | MIT | Evet |
| Schibsted Grotesk yazı tipi (`@fontsource-variable/schibsted-grotesk`, ön yüze gömülü) | SIL OFL 1.1 | Evet (yazı tipi tek başına satılamaz) |

Ticari kullanıma kapalı hiçbir model ya da veri kullanılmadı. FLAME'in hazır doku verisi (CC BY-NC-SA) **kullanılmadı**: doku kişinin kendi fotoğraflarından üretilir.

## Kişisel veriler

- Fotoğraflar yalnızca bu bilgisayarda işlenir, hiçbir bulut servisine gönderilmez.
- Yüklenen dosyalar iş bitince silinir; loglara dosya içeriği yazılmaz.
- Organizasyonun geliştirme ve test setleri repoya eklenmez (`.gitignore`). `data/test-biz/` yalnızca ekibin kendi fotoğraflarıdır.

## Bilinen sınırlar

<!-- TODO (hepimiz): sunumdan önce dürüstçe doldurulacak (ör. saç geometrisi yok, ışık dokuya gömülü, kafa arkası dokusu tahmini) -->
