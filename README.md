<div align="center">

# Fotoğraftan 3D Burun Simülasyonu

**Üç telefon fotoğrafından kişiye özel, dokulu bir 3D kafa. Burnu milimetre ve derece ile düzenleyin, öncesiyle karşılaştırın.**

<img src="docs/images/kafa-donus.gif" width="360" alt="Ekip üyesinin fotoğraflarından üretilmiş dokulu 3D kafa modeli, önden profile dönüyor" />

![Python](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-optimizasyon-EE4C2C?logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-478_nokta-0097A7?logo=google&logoColor=white)
![FLAME](https://img.shields.io/badge/FLAME_2023-CC--BY--4.0-6A4CE2)
![FastAPI](https://img.shields.io/badge/FastAPI-sunucu-009688?logo=fastapi&logoColor=white)
![Three.js](https://img.shields.io/badge/Three.js-görüntüleyici-000000?logo=threedotjs&logoColor=white)
![Lisans](https://img.shields.io/badge/lisans-Apache_2.0-blue)

Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht), 5–6 Aralık 2026 · Takım **F12**

</div>

> [!NOTE]
> Bilgilendirme amaçlı bir simülasyondur. Tıbbi tavsiye ya da cerrahi sonuç garantisi değildir.

## Bir bakışta

| Konu | Özet |
|---|---|
| **Girdi** | Telefonla çekilmiş 3 fotoğraf: ön, sağ 45°, sol 45°. Profil, alttan fotoğraf ve video isteğe bağlı. |
| **Çıktı** | Dokulu, metre ölçekli 3D kafa (GLB), değişiklik listesi (JSON), 6 görünümlük öncesi/sonrası paftası |
| **Süre** | Yüklemeden düzenlenebilir modele ~30 sn (RTX 3050 Laptop) |
| **Benzerlik** | Profil siluetinin fotoğraftan ortalama sapması **0,2–0,6 mm** (yalnız FLAME ile 1,5–2,9 mm) |
| **Burun araçları** | 12 araç, mm / derece. Uç değerlerde ölçülen hata **< 0,001 mm** |
| **Gizlilik** | Her şey yerel bilgisayarda, internetsiz çalışır. Model eğitilmez, kişi başına yalnız optimizasyon. |

## İçindekiler

- [Sonuçlar](#sonuçlar)
- [Arayüz turu](#arayüz-turu)
- [Nasıl çalışır](#nasıl-çalışır)
- [Burun araçları](#burun-araçları)
- [Doğrulama](#doğrulama)
- [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma)
- [Donanım ve süreler](#donanım-ve-süreler)
- [Mimari](#mimari)
- [Bilinen sınırlar](#bilinen-sınırlar)
- [Lisanslar](#kullanılan-modeller-ve-lisanslar) · [Kişisel veriler](#kişisel-veriler) · [Ekip](#ekip)

## Sonuçlar

Aşağıdaki modellerin hepsi ekibin kendi fotoğraflarından ([`data/test-biz/`](data/test-biz)) bu repodaki kodla üretildi. Hiçbir görsele rötuş yapılmadı.

<table>
  <tr>
    <th align="center">Salih</th>
    <th align="center">Eren</th>
    <th align="center">Muhammet</th>
  </tr>
  <tr>
    <td><img src="docs/images/model-salih-l45.png" alt="Salih'in 3D modeli, çapraz görünüm" /></td>
    <td><img src="docs/images/model-eren-l45.png" alt="Eren'in 3D modeli, çapraz görünüm" /></td>
    <td><img src="docs/images/model-muhammet-l45.png" alt="Muhammet'in 3D modeli, çapraz görünüm" /></td>
  </tr>
  <tr>
    <td><img src="docs/images/model-salih-r90.png" alt="Salih'in 3D modeli, profil" /></td>
    <td><img src="docs/images/model-eren-r90.png" alt="Eren'in 3D modeli, profil" /></td>
    <td><img src="docs/images/model-muhammet-r90.png" alt="Muhammet'in 3D modeli, profil" /></td>
  </tr>
</table>

### Fotoğraf ve model, aynı kamerayla

Model, oturtma sırasında her fotoğraf için bulunan kamerayla çizildi. Böylece fotoğraf ve model aynı açıdan, aynı kadrajla karşılaştırılabiliyor (arayüzdeki **Fotoğrafla** modu).

![Üç ekip üyesi için önden, profilden ve alttan fotoğraf ile modelin yan yana karşılaştırması](docs/images/foto-model-karsilastirma.jpg)

### Burun neden kişinin kendi burnu?

FLAME'in şekil uzayı bir burnun profilini tam olarak veremez. Bu yüzden burun ikinci bir aşamada, profil fotoğrafının siluetine ayrıca oturtulur. Bu adım sapmayı her görüşte 5–12 kat azaltır:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/grafik-siluet-dark.png" />
  <img src="docs/images/grafik-siluet-light.png" alt="Profil siluet sapması: yalnız FLAME 1,50–2,86 mm, burun ince ayarından sonra 0,20–0,58 mm" />
</picture>

| Kişi | Profil siluet sapması (sağ / sol) | Burun deliği konturu, alttan (piksel) |
|---|---|---|
| Salih | 2,23 / 2,86 mm → **0,44 / 0,58 mm** | 5,49 → **1,39** |
| Eren | 1,97 / 1,50 mm → **0,29 / 0,20 mm** | 3,84 → **1,22** |
| Muhammet | 2,73 / 2,09 mm → **0,23 / 0,32 mm** | 5,72 → **1,60** |

Değerler her modelin `report.json` dosyasından alındı (`nose.silhouette_err_mm`, `nose.nostril_err_px`). Ok, yalnız FLAME oturtmasından burun ince ayarına geçişi gösteriyor.

### Sonrası, kişinin kendi fotoğrafında

Araç değerleri modelin yanında kişinin kendi fotoğrafına da uygulanabiliyor. Modeldeki yer değiştirme, oturtma kamerasıyla fotoğrafa izdüşürülüyor ve görüntü bükülüyor ([`backend/photo_warp.py`](backend/photo_warp.py), istek başına 10–90 ms). Aşağıda üç kişide de aynı değerler var: sırt kemeri −3 mm, uç kalkıklığı +8°, uç çıkıklığı +1 mm.

![Üç ekip üyesinin profil fotoğrafı ve aynı fotoğrafta burun düzenlemesinin sonrası](docs/images/fotografta-sonrasi.jpg)

## Arayüz turu

<table>
  <tr>
    <td width="50%"><img src="docs/images/ekran-yukleme.jpg" alt="Yükleme ekranı" /></td>
    <td width="50%"><img src="docs/images/ekran-ilerleme.jpg" alt="İlerleme ekranı" /></td>
  </tr>
  <tr>
    <td><b>Yükleme.</b> Ön ve iki çapraz zorunlu; profil, alttan ve video isteğe bağlı. Her fotoğraf yüklenir yüklenmez yüz, açı ve netlik açısından denetlenir. Sağ ile sol karışırsa otomatik düzeltilir. Telefondan QR kodla da yüklenebilir.</td>
    <td><b>İlerleme.</b> Altı adım ve geçen süre canlı gösterilir. Bir adım hata verirse bir yedeğe düşülür ve kullanıcı uyarılır.</td>
  </tr>
  <tr>
    <td><img src="docs/images/ekran-goruntuleyici.jpg" alt="Görüntüleyici" /></td>
    <td><img src="docs/images/ekran-arac.jpg" alt="Araç seçilince kamera profile döner" /></td>
  </tr>
  <tr>
    <td><b>Görüntüleyici.</b> Döndürme, yakınlaştırma, 6 standart görünüm. Üstteki rozet profil sapmasını ve kaç fotoğraf ile video karesinin kullanıldığını gösterir.</td>
    <td><b>Araca göre kamera.</b> Bir araç seçilince kamera, değişikliğin en iyi göründüğü açıya kendiliğinden döner. Kullanıcı yakınlaştırmışsa kadrajı korunur.</td>
  </tr>
  <tr>
    <td><img src="docs/images/ekran-yan-yana.jpg" alt="Yan yana karşılaştırma" /></td>
    <td><img src="docs/images/ekran-perde.jpg" alt="Perde karşılaştırma" /></td>
  </tr>
  <tr>
    <td><b>Yan yana.</b> Solda öncesi, sağda sonrası, aynı kamerayla. Üstte serbest açı, altta sabit profil yakın çekimi.</td>
    <td><b>Perde.</b> Aynı görüntüde tutamacı sürükleyerek öncesi ile sonrasını karşılaştırma.</td>
  </tr>
  <tr>
    <td><img src="docs/images/ekran-olcum-fark.jpg" alt="Ölçüm çizgileri ve fark haritası" /></td>
    <td><img src="docs/images/ekran-fotografla.jpg" alt="Model fotoğrafın üstünde" /></td>
  </tr>
  <tr>
    <td><b>Ölçüm ve fark.</b> Alın–burun açısı, burun–dudak açısı, uç çıkıklığı ve burun uzunluğu modelin üstünde. Isı haritası yüzeyin nerede kaç mm değiştiğini gösterir.</td>
    <td><b>Fotoğrafla.</b> Model, oturtma kamerasıyla kişinin fotoğrafının üstüne bindirilir. Kişiye özgülük gözle doğrulanabilir.</td>
  </tr>
</table>

Bunların yanında: geri al (Ctrl+Z) ve sıfırla, kişiye göre hazır şablonlar (düz sırt, kalkık uç, ince uç, doğal küçültme), ışıksız "Fotoğraf" ve gölgeli "Şekil" ışık modları, canlı klinik ölçüm paneli, tek sayfalık öncesi/sonrası paftası (PNG ya da PDF) ve telefona uyumlu arayüz.

## Nasıl çalışır

```mermaid
flowchart LR
    A["📷 Fotoğraflar<br/>ön · sağ 45° · sol 45°<br/><i>+ profil, alttan, video</i>"] --> B
    subgraph S["Sunucu (FastAPI) · yerel, internetsiz"]
        direction LR
        B["1 · Ön işlem<br/>MediaPipe 478 nokta<br/>saç / ten maskesi<br/>kalite denetimi"] --> C["2 · Oturtma<br/>FLAME 2023<br/>tüm görüşler birlikte<br/>poz · şekil · ifade"]
        C --> D["3 · Burun<br/>profil siluetine<br/>ve burun deliklerine<br/>ince ayar"]
        D --> E["4 · Doku<br/>fotoğraflardan UV'ye<br/>iki bantlı harmanlama<br/>4096 px"]
        E --> F["5 · Araçlar<br/>vertex ağırlıkları<br/>referans noktaları"]
        F --> G["6 · Dışa aktarma<br/>model.glb<br/>tools.json · report.json"]
    end
    G --> H["🖥️ Tarayıcı (Three.js)<br/>12 araç gerçek zamanlı<br/>karşılaştırma · ölçüm<br/>GLB / JSON / pafta"]
```

**Neden FLAME?** FLAME metre ölçeğinde çalışan, açık lisanslı (CC-BY-4.0) parametrik bir kafa modeli. Kaydırıcıda 2 mm görünüyorsa modelde de 2 mm hareket var. Tek fotoğraftan kafa üreten ağlar genel bir burun verir. Bu yüzden biz bütün açıları aynı anda oturtup burnu ayrıca profil siluetine uyduruyoruz. Hiçbir ağ eğitilmedi; kişi başına yalnızca optimizasyon çalışıyor.

**Burun iki aşamada oturtulur:**

```mermaid
flowchart LR
    P["Fotoğraflar +<br/>MediaPipe noktaları"] --> F1["<b>Aşama 1</b><br/>FLAME oturtması<br/><code>fit.py</code><br/>burun noktaları ×3 ağırlık"]
    F1 --> F2["<b>Aşama 2</b><br/>Burun ince ayarı<br/><code>nose.py</code><br/>yalnız burun vertex'lerine<br/>serbest ofset"]
    L1["Profil siluet kaybı"] --> F2
    L2["Burun noktaları<br/>ön, 45°, video"] --> F2
    L3["Alttan: burun<br/>deliği konturu"] --> F2
    L4["Pürüzsüzlük, simetri,<br/>FLAME'e yakınlık"] --> F2
    F2 --> R["Kişinin kendi<br/>sırt kemeri, uç<br/>çıkıklığı ve uç açısı"]
```

- **Aşama 1:** Burun noktaları diğer noktaların 3 katı ağırlık alır. Ön ve iki 45° fotoğraf burnu üç yönden görür; 45° görüşler uç çıkıklığını ve sırt yüksekliğini üçgenler.
- **Aşama 2:** FLAME'in 100 boyutlu şekil uzayı bir burnun profilini tam veremez. Bu yüzden yalnız burun bölgesindeki vertex'ler serbestçe kaydırılır; çevresinde 3 halkalık yumuşak geçiş olduğu için dikiş oluşmaz. Profil kaybında modelin her satırdaki en dış noktası, fotoğraftaki siluetin en dış noktasıyla karşılaştırılır (nasion'dan subnasale'ye).

**Video (isteğe bağlı).** Başın sağdan sola döndüğü 5–10 sn'lik videodan iki yanda ~22° ve ~60°'lik birer net kare seçilir. Bu kareler oturtmaya yarım ağırlıklı ek görüş olarak girer; doku yalnızca fotoğraflardan gelir. Oturtmaya girmeyen ek fotoğraflarda burun noktası hatası 13,0 px'ten 11,2 px'e iner (3 kişi), süreye 4–5 sn eklenir.

## Burun araçları

Araçların hepsi tarayıcıda, gerçek zamanlı çalışır. Python referansı ([`backend/tools.py`](backend/tools.py) → `apply_tools`) ile JS uygulaması ([`frontend/src/deform.js`](frontend/src/deform.js)) aynı formülü kullanır.

| Araç | Aralık | | Araç | Aralık |
|---|---|---|---|---|
| Sırt kemeri | −4 … +2 mm | | Burun kökü yüksekliği | −3 … +3 mm |
| Uç çıkıklığı | −4 … +4 mm | | Burun uzunluğu | −5 … +5 mm |
| Uç kalkıklığı | −15 … +15° | | Delikler arası köprü görünürlüğü | −3 … +3 mm |
| Uç genişliği | −3 … +1 mm | | Kanat açıklığı | −2 … +2 mm |
| Kanat tabanı genişliği | −4 … +2 mm | | Eğrilik düzeltme | %0 … %100 |
| Sırt genişliği | −2 … +2 mm | | Uç üstü çukurluğu | −2 … +2 mm |

Ağırlığı 1 olan vertex'ler tam olarak kaydırıcı değeri kadar hareket eder. Genişlik araçlarında referans çiftinin genişliği tam o değer kadar değişir. "Eğrilik düzeltme" sırtı kişinin kendi orta hattına çeker. "Düz sırt" şablonu da kişinin kemerini ölçer ve tam o kadarını alır, sırtta basamak kalmaz.

## Doğrulama

```bash
python -m backend.tools --test   # 12 araç × 2 uç değer: mm / derece doğruluğu, yırtılma, ters dönen üçgen
cd frontend && npm test          # JS deformasyonu: simetri, işaret, toplamsallık, sıfırda orijinal
```

| Test | Sonuç |
|---|---|
| 24 uç değer (12 araç × min/max) | Hepsi geçti. En büyük ölçü hatası **0,0005 mm**, ters dönen üçgen **0**, kesilen ağırlık **0** |
| JS deformasyon testleri | Hepsi geçti |
| Arayüzdeki "Ölçek doğrulaması" paneli | Aynı ölçümü kullanıcının modelinde canlı gösterir |

## Kurulum ve çalıştırma

Gerekenler: Python 3.10–3.12, [uv](https://docs.astral.sh/uv/), Node.js 18 ya da üstü. NVIDIA GPU önerilir ama şart değil.

```powershell
# Python ortamı ve bağımlılıklar (~4,5 GB)
uv venv --python 3.12 backend\.venv
uv pip install --python backend\.venv torch --index-url https://download.pytorch.org/whl/cu126   # GPU yoksa --index-url'siz
uv pip install --python backend\.venv -r requirements.txt
backend\.venv\Scripts\activate

# Ön yüz
cd frontend; npm install; npm run build; cd ..

# Tek seferlik ön hesaplamalar (birkaç saniye)
python -m backend.uv              # assets/flame/uv.npz: UV açılımı
python -m backend.tools --refs    # assets/flame/nose_refs.json: burun referans noktaları
```

Model dosyaları (`flame2023_Open.pkl`, MediaPipe modelleri) `assets/flame/` altında repoda bulunuyor. Kaynakları ve lisansları: [`assets/flame/README.md`](assets/flame/README.md).

```powershell
# Demo: API ve derlenmiş ön yüz tek porttan → http://localhost:8000
python -m uvicorn backend.server:app --host 0.0.0.0 --port 8000

# Geliştirme: ön yüz canlı yenilemeyle (ikinci terminal) → http://localhost:5173
cd frontend; npm run dev

# Komut satırından tek kişi → out/<kişi>/model.glb, tools.json, report.json
python -m backend.cli data/test-biz/salih
```

<details>
<summary>Sunucu ayarları ve ipuçları</summary>

- Sunucu açılışta ekip fotoğraflarıyla (`data/test-biz/salih`) bir **ısınma işi** çalıştırır: modeller ve CUDA ilk işten önce yüklenir. Yükleme ekranında "Sistem hazır" görünene kadar bekleyin. Kapatmak için `NOSE_WARMUP=0`, başka bir klasör için `NOSE_WARMUP=<klasör>`.
- Model dosyaları yoksa ya da `NOSE_MOCK=1` verilmişse sunucu sahte pipeline ile çalışır ve yükleme ekranında kırmızı uyarı gösterir. Ön yüz geliştirmesi için kullanılır.
- Telefondan yükleme için telefon ve bilgisayar aynı Wi-Fi ağında olmalı. Windows güvenlik duvarında "Özel ağlar" izni verilmeli.
- Biten bir iş doğrudan açılabilir: `http://localhost:8000/?job=<iş-kimliği>`.
- Test üretimi prosedürü: [`docs/TEST_URETIMI.md`](docs/TEST_URETIMI.md).

</details>

## Donanım ve süreler

Sunucu süresi (`report.json` → `timings.total`), ısınma işinden sonra, ekip fotoğraflarıyla (3 kişi):

| Donanım | Yalnız fotoğraflar | Fotoğraflar + video |
|---|---|---|
| Laptop, NVIDIA RTX 3050 Laptop (4 GB), AMD Ryzen 5 5600H, 16 GB | 29–30 sn | 33–34 sn |
| GPU'suz, 2 çekirdekli Linux sanal makine (bu README'nin görselleri) | — | 40–45 sn |

Adımlar (RTX 3050, yalnız fotoğraflar): ön işlem 4,5 sn · oturtma 3,6 sn · burun 2,2–2,8 sn · doku 16–17 sn · dışa aktarma 1,2 sn. En uzun adım doku. Video ön işlemeye ~2,5 sn (çözme fotoğraflarla paralel), oturtmaya ~1,5–2 sn ekler.

## Mimari

```mermaid
sequenceDiagram
    autonumber
    participant T as Tarayıcı (Vite + Three.js)
    participant S as Sunucu (FastAPI)
    participant P as Pipeline (arka plan iş parçacığı)
    T->>S: POST /api/check_photo (her fotoğraf yüklenince)
    S-->>T: yüz · açı · netlik çipleri
    T->>S: POST /api/jobs (fotoğraflar / video)
    S->>P: iş kuyruğa
    loop her 500 ms
        T->>S: GET /api/jobs/{id}
        S-->>T: adım, ilerleme, süre, uyarılar
    end
    P-->>S: model.glb · tools.json · report.json
    T->>S: GET model.glb, tools.json
    Note over T: 12 araç, karşılaştırma, ölçüm, fark haritası<br/>tamamen tarayıcıda, gerçek zamanlı
    T->>S: POST /api/jobs/{id}/photo_after
    S-->>T: araçlar uygulanmış fotoğraf (JPEG)
```

Her adım hata verirse bir yedeğe düşer ve kullanıcıya uyarı gösterir. Ön fotoğraf kullanılamıyorsa iş net bir mesajla durur. Koordinat sistemi, kamera modeli, dosya sözleşmeleri ve yedek zinciri: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```
backend/
  preprocess.py   EXIF ve odak, MediaPipe noktaları, segmentasyon, kalite uyarıları
  fit.py          FLAME çok görüşlü oturtma, saç kabuğu
  nose.py         burun ince ayarı (profil siluet, burun noktaları, delik konturu)
  texture.py      fotoğraflardan UV dokusu, kulak/boyun dolgusu, gölge
  tools.py        12 burun aracının referans uygulaması ve testi
  photo_warp.py   araçları kişinin fotoğrafına uygulama
  video.py        videodan ara açı karesi seçimi
  pipeline.py     adımlar, yedekler, süreler · cli.py · server.py
frontend/src/
  viewer.js       Three.js sahne, kamera, perde, 2×2 karşılaştırma
  deform.js       araç matematiği (tools.py ile aynı)
  tools.js · measure.js · metrics.js · proof.js · pafta.js · upload.js · phone.js
```

## Bilinen sınırlar

- **Saç geometrisi yok.** Saç, profil siluetine oturtulan bir kabuk olarak yaklaşık hacim veriyor. Gerçek saç teli ya da hacmi modellenmiyor.
- **Kulak ve kafa arkası dokusu tahmini.** Fotoğraflar kafanın arkasını görmediği için bu bölgeler sade bir ten ve saç dolgusuyla kapatılıyor.
- **Işık dokuya gömülü.** Doku fotoğrafın ışığını taşıyor; sahnede yeniden aydınlatma yok.
- **Burun–dudak açısı.** FEI yüz setinde (50 kişi) modeldeki açı ortalama ~6° yüksek çıkıyor.
- **Cerrahi tahmin değil.** Araçlar yüzeyi geometrik olarak değiştirir; doku, kıkırdak ve iyileşme davranışı modellenmez.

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
| Schibsted Grotesk yazı tipi | SIL OFL 1.1 | Evet (yazı tipi tek başına satılamaz) |

Ticari kullanıma kapalı hiçbir model ya da veri kullanılmadı. FLAME'in hazır doku verisi (CC BY-NC-SA) **kullanılmadı**: doku kişinin kendi fotoğraflarından üretiliyor. FEI yüz seti yalnızca değerlendirmede kullanıldı ve repoda yok.

FLAME atfı: T. Li, T. Bolkart, M. J. Black, H. Li, J. Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.

Proje kodu [Apache 2.0](LICENSE) lisanslıdır.

## Kişisel veriler

- Fotoğraflar yalnızca yerel bilgisayarda işlenir, hiçbir bulut servisine gönderilmez.
- Yüklenen dosyalar iş bitince silinir; loglara dosya içeriği yazılmaz.
- Organizasyonun geliştirme ve test setleri repoya eklenmedi (`.gitignore`). `data/test-biz/` ile bu README'deki bütün modeller ve portreler yalnızca ekip üyelerine aittir.

## Ekip

| Üye | Rol | Sahip olduğu kısım |
|---|---|---|
| **Muhammet Canlı** | Geometri ve entegrasyon | Ön işlem, FLAME oturtması, burun ince ayarı, fotoğrafta sonrası, pipeline |
| **Eren Erdem** | Doku ve burun araçları | UV açılımı, doku, 12 aracın matematiği ve testi, klinik ölçümler, dışa aktarma |
| **Salih Karakuş** | Sunucu ve ön yüz | FastAPI sunucusu, Three.js görüntüleyici, karşılaştırma modları, arayüz |

Orijinal repo: [muhammetcnli/-3D-Nose-Simulation-from-Photo](https://github.com/muhammetcnli/-3D-Nose-Simulation-from-Photo)
