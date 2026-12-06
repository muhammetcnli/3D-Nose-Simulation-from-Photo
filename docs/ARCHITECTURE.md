# Mimari: Fotoğraftan 3D Burun Simülasyonu

Bu belge 3 kişinin **birbirini beklemeden paralel çalışabilmesi** için yazıldı. Temel fikir:
modüller arasındaki **sözleşmeler** (dosya biçimleri, koordinat sistemi, API) baştan sabitlenir,
her kişi ilk saatte karşı tarafın çıktısının **sahte (mock) bir sürümüyle** çalışmaya başlar.

> Sözleşme değişikliği (bölüm 3) sadece üç kişinin onayıyla yapılır. Geri kalan her şey sahibinin kararıdır.

---

## 1. Genel akış

```
 Tarayıcı (Vite + Three.js)                         Arka uç (FastAPI, tek süreç)
 ─────────────────────────                          ────────────────────────────
 [Yükleme: ön / sağ45 / sol45 (+90, video)]
        │  POST /api/jobs (multipart)  ───────────▶ pipeline.run(job)  (arka plan iş parçacığı)
        │                                              1 preprocess   HEIC→RGB, EXIF, odak, MediaPipe 478,
        │  GET /api/jobs/{id}  (her 500 ms) ◀─────────                 segmentasyon, kalite uyarıları
        │  {step, progress, elapsed, warnings}         2 fit          FLAME çok görüşlü oturtma (β, ψ, f, R_i, t_i)
        │                                              3 nose         burun ince ayarı (offset + Laplacian)
        │                                              4 texture      UV bake (fotoğraflardan)
        │                                              5 tools        6 aracın vertex ağırlıkları + referans noktalar
        │                                              6 export       model.glb + tools.json + report.json
        │  GET model.glb, tools.json  ◀───────────────
        ▼
 [Görüntüleyici: 6 araç, 6 görünüm, karşılaştırma, geri al, dışa aktar]
   Deformasyon TAMAMEN tarayıcıda, gerçek zamanlı (5023 vertex, ihmal edilebilir maliyet).
```

Her adım bir öncekinin çıktısıyla çalışabilir (bölüm 6). Toplam hedef: < 60 sn.

---

## 2. Roller (öneri)

| Rol | Sahip olduğu dosyalar | Bağımlı olduğu | Başkasına verdiği |
|---|---|---|---|
| **A — Geometri (Muhammet)** | `flame.py`, `preprocess.py`, `fit.py`, `nose.py`, `pipeline.py`, `cli.py` | — | `FitResult` (3.3) |
| **B — Doku + Araçlar (Eren)** | `uv.py` (tek seferlik), `texture.py`, `tools.py`, `export.py` | `FitResult` (ilk saat: mock) | `model.glb`, `tools.json` (3.4, 3.5) |
| **C — Sunucu + Ön yüz (Salih)** | `server.py`, `frontend/**` | `model.glb`, `tools.json` (ilk saat: mock) | Kullanıcının gördüğü her şey |

- **A** entegrasyonun sahibidir: `pipeline.py` ve `cli.py`, test kişisinin (`data/test-biz`) her zaman uçtan uca çalışmasından A sorumludur.
- **B**'nin `tools.py`'si ile **C**'nin `frontend/src/tools.js`'i **aynı matematiği** uygular (bölüm 4). B Python tarafında referans uygulamayı ve testini yazar, C onu birebir JS'e taşır.
- Dosya sahipliği net olduğu için merge çakışması neredeyse olmaz. Herkes kendi dalında çalışır, `main`'e sık merge eder.

---

## 3. Sözleşmeler

### 3.1 Koordinat sistemi ve birimler

- **Model uzayı = FLAME kanonik uzayı.** Birim **metre**. `+Y` yukarı, `+Z` ileri (yüzün baktığı yön),
  `+X` kişinin **solu** (önden bakana göre sağ). Orta hat `x = 0`.
- Global baş pozu **kameralara** yazılır, mesh hep kanonik kalır. Yani her görüş için `R_i, t_i` bulunur, vertex'ler döndürülmez.
- glTF de `+Y` yukarı ve sağ el kuralı kullanır, GLB'ye eksen dönüşümü yapılmadan yazılır.
- Araç değerleri arayüzde **mm** ve **derece**, iç hesaplarda metre ve radyan.

### 3.2 Kamera modeli (OpenCV)

```
x_cam = R · X + t           (X: model uzayında nokta, metre)
u = fx · x_cam.x / x_cam.z + cx
v = fy · x_cam.y / x_cam.z + cy     (görüntü y'si aşağı)
```
- Önden çekimde yaklaşık değerler `R ≈ diag(1, -1, -1)`, `t ≈ (0, 0, 0.4…0.6)`.
- `fx = fy = f` (piksel cinsinden). Başlangıç değeri EXIF'teki 35 mm eşdeğer odaktan (`FocalLengthIn35mmFilm`, tag 41989) gelir:
  `f = f35 · sqrt(W² + H²) / 43.27`. EXIF yoksa (ör. WhatsApp'tan geçmiş fotoğraf) telefon ana kamerası varsayılır: `f35 = 26 mm`, 3:4 görüntüde `f ≈ 0.75 · max(W, H)`. Bu durumda rapora bir uyarı düşer. Eski varsayılan `1.2 · max` (≈ 41 mm), ekip fotoğraflarında kamera mesafesini %60 uzak buluyordu (35 cm yerine 55 cm).
  Test verisinde (iPhone, 3024×4032) `f35 = 26` → `f ≈ 3028 px`. Görüntü küçültülürse `f` de aynı oranla ölçeklenir.
- `cx, cy` görüntü merkezidir. Ölçek tutarlılığı için iç göz köşeleri (endokantiyon) arası mesafe `report.json`'a yazılır (beklenen aralık 28–38 mm).

### 3.3 `FitResult` (A → B), dosya: `out/<kisi>/fit.npz`

| Anahtar | Şekil / tip | Açıklama |
|---|---|---|
| `vertices` | (5023, 3) float32 | Burun ince ayarı **dahil** son mesh, kanonik uzay, metre |
| `vertices_flame` | (5023, 3) float32 | Burun ince ayarı **öncesi** FLAME fit (yedek ve karşılaştırma için) |
| `faces` | (9976, 3) int32 | FLAME üçgenleri |
| `view_names` | (V,) str | `front`, `right45`, `left45`, `right90`, `left90`, `alt`; videodan seçilen kareler `video_r22`, `video_r60`, `video_l22`, `video_l60` (olanlar, bkz. `video.py`) |
| `K` | (V, 3, 3) float32 | İç parametreler |
| `R` | (V, 3, 3) float32 | Model → kamera dönüşümü |
| `t` | (V, 3) float32 | Model → kamera ötelemesi |
| `image_paths` | (V,) str | EXIF'e göre döndürülmüş RGB görüntüler (`out/<kisi>/views/<ad>.png`) |
| `face_masks` | (V,) str | Yüz derisi + burun maskesi PNG yolları (0/255), aynı boyutta |
| `person_masks` | (V,) str | Kişi maskesi PNG yolları (0/255): saç, ten, kıyafet birlikte |
| `seg_masks` | (V,) str | Sınıf haritası PNG yolları (`<ad>_seg.png`, tek kanal): 0 arka plan, 1 saç, 2 vücut derisi (boyun), 3 yüz derisi (kulak ve sakal dahil), 4 kıyafet, 5 diğer. Kişi dışı 0. Eski fit.npz'lerde yok |
| `reproj_px` | (V,) float32 | Görüş başına ortalama landmark hatası (piksel) |

Görüş adlandırması şartnameye ve `data/test-biz/README.md`'ye uyar: `right45` = kişi başını **kendi sağına** çevirmiş,
fotoğrafta burun görüntünün **soluna** bakar, kişinin **sol** yanağı görünür. Model uzayında bu kamera **+X** tarafındadır. `left` tersidir.
`fit.py` yaw açısını kendisi tahmin eder. Etiket ters girilmişse tahmine güvenir ve uyarı ekler.

**Mock:** `python -m backend.cli mock` komutu ortalama FLAME başı (β = 0) ve sentetik 3 kamerayla bir `fit.npz` üretir. B ve C ilk saatten itibaren bununla çalışır.

### 3.4 `model.glb` (B → C)

- trimesh ile yazılır, `process=False` kullanılır. Tek mesh, tek malzeme, gömülü `baseColorTexture` (PNG, sRGB) vardır.
- Vertex'ler UV dikişlerinde **bölünmüştür**: `Ng ≥ 5023`. Bölünmüş vertex'lerin FLAME indeksi `tools.json` içindeki `flame_index` dizisinde tutulur.
  Topoloji herkes için aynı olduğundan `Ng` ve `flame_index` **kişiden kişiye değişmez**.
- Doku boyutu varsayılan olarak 2048² olur. Süre bütçesi izin verirse 4096² yapılır (`config` sabiti).
- Malzeme olarak C her zaman `MeshBasicMaterial({ map })` kullanır, `map.colorSpace = SRGBColorSpace` ve `anisotropy = renderer.capabilities.getMaxAnisotropy()` ayarlanır.

### 3.5 `tools.json` (B → C)

```jsonc
{
  "version": 1,
  "vertex_count": 5310,                // Ng, GLB'deki vertex sayısıyla aynı olmalı
  "flame_index": [ ... ],              // Ng uzunluğunda
  "head_center": [0.0, 0.02, 0.03],    // kamera hedefi (metre)
  "refs": {                            // metre, kanonik uzay
    "nasion": [..], "rhinion": [..], "pronasale": [..], "subnasale": [..],
    "dome_l": [..], "dome_r": [..], "alar_l": [..], "alar_r": [..],
    "dorsum_l": [..], "dorsum_r": [..], "en_l": [..], "en_r": [..]
  },
  "tools": [
    {
      "id": "dorsal_hump", "label": "Sırt kemeri", "unit": "mm",
      "min": -4, "max": 2, "step": 0.1, "default": 0,
      "op": "translate", "axis": [0, 0, 1],
      "view": "right90",
      "idx": [ ... ], "w": [ ... ]       // seyrek ağırlıklar: GLB vertex indeksleri ve 0–1 ağırlıklar
    }
    // op = "rotate": "pivot": [..], "axis": [-1,0,0] (değer derece; sağ el kuralı, −X ekseni → + = uç yukarı)
    // op = "scale_x": "ref_width_mm": 9.8, "ref_pair": ["dome_l", "dome_r"]
    //                 (değer = ref_pair noktaları arasındaki genişliğin mm değişimi; ref_pair'de ağırlık her zaman 1)
  ],
  "ref_vertex": { "nasion": 1234, ... },  // bölüm 10.1: referansların GLB vertex indeksleri (canlı ölçüm için)
  "metrics":    [ ... ],                  // bölüm 10.1
  "presets":    [ ... ]                   // bölüm 10.4
}
```

### 3.6 HTTP API (C)

| Yöntem | Yol | Açıklama |
|---|---|---|
| POST | `/api/jobs` | multipart; `mode`: `photo` ya da `video` (iki ayrı iş). `photo`: `front`, `right45`, `left45` zorunlu; `right90`, `left90`, `alt` (alttan, burun altı) isteğe bağlı. `video`: yalnız `video` (ön, 45° ve profil kareleri videodan seçilir, `video.extract_views`). `mode` yoksa eski davranış (fotoğraflar zorunlu, `video` ek). Yanıt `{job_id}` |
| POST | `/api/check_photo` | `slot`, `file` → `{checks, warnings, reject, suggest}`. `reject`: fotoğraf bu alana ait değil (yüz / kişi yok, açı açıkça başka alanın; `preprocess.reject_reason`), arayüz kabul etmez; `suggest`: ait göründüğü alan |
| GET | `/api/jobs/{id}` | `{status: queued\|running\|done\|failed, step, progress: 0–1, elapsed_s, timings: {step: s}, warnings: [str]}` |
| GET | `/api/jobs/{id}/model.glb` | |
| GET | `/api/jobs/{id}/tools.json` | |
| GET | `/api/jobs/{id}/report.json` | süreler, uyarılar, `reproj_px`, `intercanthal_mm`, hangi adımın yedeğe düştüğü, görüş kameraları (10.3) |
| GET | `/api/jobs/{id}/views/{name}.jpg` | küçültülmüş görüş fotoğrafı (10.3 bindirme için) |
| POST | `/api/jobs/{id}/photo_after` | `{view, values}` → JPEG (10.2) |
| GET | `/api/lan_url` | telefon yüklemesi için `http://<LAN-IP>:8000/` (10.6) |

- Modeller (MediaPipe, FLAME) sunucu açılışında **bir kez** yüklenir. İşler tek bir iş parçacığında, sırayla çalışır.
- Yüklenen dosyalar geçici klasöre yazılır, iş bitince silinir. Loglara dosya adı dışında hiçbir şey yazılmaz.
- Vite geliştirme sunucusu `/api` isteklerini `localhost:8000`'e proxy'ler.

### 3.7 Standart görünümler (C, ve B'nin debug görselleri)

Kamera `head_center`'a bakar, uzaklık `d = 0.45 m`, FOV 30°.

| Ad | Kamera konumu (head_center'a göre) |
|---|---|
| `front` | `(0, 0, d)` |
| `right45` | `(+d·sin45, 0, d·cos45)` (baş sağa dönük = kamera kişinin solunda, +X) |
| `left45` | `(−d·sin45, 0, d·cos45)` |
| `right90` | `(+d, 0, 0)` |
| `left90` | `(−d, 0, 0)` |

Bu adlar fotoğraf görüşleriyle aynı anlama gelir: görüntüleyicideki `right90` görünümü, `right90.jpg` fotoğrafıyla aynı taraftan bakar.
| `bottom` | `(0, −d·sin55, d·cos55)` (yukarı bakar, burun deliklerini gösterir) |

---

## 4. Burun araçları: tek matematik (Python referansı = JS)

Her aracın yer değiştirmesi **orijinal** mesh üzerinden hesaplanır ve yer değiştirmeler **toplanır**:

```
v' = v0 + Σ_k d_k(v0, value_k)
```
Bu yüzden sıra önemli değildir. Başka araç aktif değilken ağırlığı 1 olan vertex'ler tam olarak slider değeri kadar hareket eder.

| op | `d(v0, value)` (yalnız `idx` içindeki vertex'ler, ağırlık `w`) |
|---|---|
| `translate` | `w · (value/1000) · axis` |
| `rotate` | `Rot(axis, w · value°) · (v0 − pivot) + pivot − v0` (açı ağırlıkla çarpıldığı için kenarda yumuşak geçer) |
| `scale_x` | `(w · value / ref_width_mm) · (v0.x, 0, 0)`. Orta hatta göre simetriktir, `x = 0` sabit kalır. Referans genişlik tam `value` mm değişir |

| Araç (id) | op | Merkez / bölge | Başlangıç yarıçapları (iç → dış) | Referans görünüm |
|---|---|---|---|---|
| Sırt kemeri `dorsal_hump` (−4/+2 mm) | translate, axis +Z | sırt çizgisi (nasion→pronasale %0–%95, orta hat) × kişinin kemer şekli\*\* | 3 → 10 mm | `right90` |
| Uç çıkıklığı `tip_projection` (±4 mm) | translate, axis +Z | pronasale | 3 → 14 mm | `right90` |
| Uç kalkıklığı `tip_rotation` (±15°) | rotate, axis **−X**, pivot subnasale (+ = uç yukarı) | pronasale, columella | 4 → 14 mm | `right90` |
| Uç genişliği `tip_width` (−3/+1 mm) | scale_x, ref_pair = dome_l–dome_r | pronasale | 4 → 10 mm* | `bottom` |
| Kanat tabanı `alar_base` (−4/+2 mm) | scale_x, ref_pair = alar_l–alar_r | alar_l, alar_r (yansımalı) | 3 → 10 mm* | `bottom` |
| Sırt genişliği `dorsum_width` (±2 mm) | scale_x, ref_pair = dorsum_l–dorsum_r | sırt çizgisi | 4 → 10 mm* | `front` |

\* scale_x araçlarında iç yarıçap kişiye göre büyütülür: `ref_pair` noktaları merkeze iç yarıçaptan uzaksa
`r_in` ve `r_out` aynı miktar artırılır (geçiş genişliği sabit). Böylece referans noktalarında ağırlık her zaman 1 olur.

\*\* `dorsal_hump` ağırlığı ayrıca sırt boyunca kişinin kemer şekliyle çarpılır (`tools.hump_profile`): orta hat kesitinin
arkadan dış bükey zarfı kemerin altından geçen düz çizgidir, kemer = profil − zarf, uç lobülünde (%72–%95) sıfıra iner.
Değer = −kemer mm sırtı tam düzler; kök ve uç yerinde kalır. 1,5 mm'den küçük kemer genel çan eğrisiyle karışır
(dar kemer −4'te çukur açmasın), 0,3 mm'den küçükse yalnız genel eğri (%20–%85, sin²) kullanılır.

- **Ağırlık:** `w = 1 − smoothstep(r_in, r_out, geodesic(v, merkez))` uygulanır ve sonuç dilate edilmiş burun maskesiyle sınırlanır.
  Jeodezik mesafe mesh kenar grafında `scipy.sparse.csgraph.dijkstra` ile bulunur (5023 vertex, ~10 ms).
- Simetrik araçlarda mesafe `|x|` ile hesaplanır, yani yansıtılmış merkeze olan mesafenin minimumu alınır.
- Ağırlıklar FLAME vertex'lerinde hesaplanır ve `flame_index` ile bölünmüş vertex'lere kopyalanır. Böylece dikişlerde yırtılma olmaz.
- **Referans noktaları** FLAME şablonunda bir kez seçilir ve FLAME vertex indeksi olarak `assets/flame/nose_refs.json`'a yazılır (B, ilk saat). Kişiye göre konumları fit edilmiş mesh'ten okunur.
- **Test** (`tools.py` içinde): her araç için `value = max` uygulanır. Ağırlığı 1 olan vertex'lerdeki ölçülen hareketin `value` ile 0.01 mm içinde eşleştiği kontrol edilir. Komşu üçgenlerde kenar uzunluğu oranı < 1.5 olmalıdır (basamak / yırtılma yok).

---

## 5. Modül tasarımları

### A — Geometri

**`flame.py`**
- pkl dosyası `encoding="latin1"` ile yüklenir, chumpy dizileri `np.array`'e çevrilir.
- `forward(β[:100], ψ[:50]) = v_template + S·β + E·ψ` (LBS yok).
- Ayrıca maskeler (`nose`, `face`), landmark embedding (`lmk_face_idx`, `lmk_b_coords`, MediaPipe indeksleri) ve barycentric ile 3D landmark hesabı bu modülde yer alır.
- İlk iş: embedding'in FLAME 2023 topolojisiyle uyumlu olduğunu doğrula (vertex sayısı 5023 mü?).

**`preprocess.py`**
- HEIC dosyaları `pillow-heif` ile açılır, ardından `ImageOps.exif_transpose` uygulanır.
- Uzun kenar 1600 px'e küçültülür ve `f` buna göre ölçeklenir.
- Landmark: MediaPipe **Tasks FaceLandmarker** (478 nokta ve `facial_transformation_matrix`). Bu matris R'nin başlangıç değeri olarak kullanılır.
- Segmentasyon: MediaPipe `selfie_multiclass_256x256` (saç / yüz derisi / gövde, Apache-2.0). Burun maskesi landmark'ların dış bükey zarfından çıkarılır. Ağır bir face-parsing modeli gerekmez.
- Uyarılar:
  - bulanıklık (Laplacian varyansı < eşik)
  - yüz bulunamadı
  - yaw etiketle uyuşmuyor
  - yüz çok küçük
  - aşırı ifade (MediaPipe blendshape `jawOpen`, `mouthSmile` > 0.4)

**`fit.py`** (PyTorch, CPU'da da birkaç saniye)
1. Rijit aşama (150 adım, Adam): görüş başına `R_i` (axis-angle) ve `t_i`. Ortak parametre `log f`.
2. Şekil aşaması (300 adım): β ve ψ eklenir. Kayıplar:
   - landmark reprojeksiyonu (Huber, burun landmark'ları ×3 ağırlık)
   - yanak/çene ovali: MediaPipe'ın oval noktaları (FLAME gömmesinde yok) FLAME yüz maskesinin dış sınır eğrisine
     kayan nokta-eğri mesafesiyle bağlanır. Ön görüşte hepsi; 45°'de yakın taraf + çene (uzak taraf kapalı).
   - `‖β‖²` ve `‖ψ‖²` önselleri
3. 90° görüşlerde MediaPipe landmark'ı hiç kullanılmaz (görünmeyen yarım yüzü uydurur; eski "yaw ≥ 55° ise kullan" kuralı
   gerçek profilin ~50° okunmasıyla sınırdaydı, aynı fotoğraf yeniden sıkıştırılınca yol değiştiriyordu). Görüş yalnız
   profil noktalarıyla ve `nose.py`'deki profil kaybıyla oturur.
   90° kamerası profil noktalarına (glabella, nasion, burun ucu, subnasale, üst dudak) oturur; nominal yönü ön kamera ·
   Ry(∓90°). Nominalden sapma kamera ekseninde ayrıştırılır: görüntü düzlemindeki dönüş (baş kaldırma) noktalarca
   belirlenir, ~N(0, 8°); görüntü dışı iki dönüş (sağa-sola, yukarı-aşağı) orta hattaki noktaları kaydırmaz, profili
   yalnız basar, ~N(0, 3°). Serbest kalınca burnun boy / çıkıntı oranını burun şekli yerine kamerayı yatırarak
   tutturuyordu (Salih −25°: profil %10 basık, kulak saçta).
4. Kafa derinliği (burun ucu → kulak): hiçbir kayıp belirlemez, β önseli ortalama kafada tutar; test kişilerinde model
   kulağı 90° fotoğrafta gerçek kulağın 2–3 cm önüne düşüyor, doku orada hayalet kulak bırakıyordu. Fit'ten sonra
   90° fotoğraflarda kulak kepçesinin arka kenarı (yüz derisi sınıfının kulak hizasında arkaya en çok uzandığı yer)
   modelinkiyle karşılaştırılır; fark kadar kulak ve kafanın arka-yan kısmı model ekseninde kaydırılır (yüz maskesinden
   15 mm'de doğrusal geçiş; en büyük kenar gerilmesi ×2.5'i geçerse kaydırma küçültülür). Yüz maskesi
   (burun, landmark'lar, çene hattı) ve kulak memesinin altındaki boyun birebir aynı kalır: burun ve fit hataları
   değişmez. İki yan 10 mm'den fazla ayrışırsa (profil kamera duruşu şüpheli) düzeltme yapılmaz.
5. Saç hacmi (kafatası kabuğu, `SCALP_*`): FLAME saçsız kafatasıdır, doku saçı yüzeye boyar; fotoğrafta saç tepede
   ve arkada 2–3 cm dışarıda, model basık ve uzun görünüyordu. Fit'ten sonra 90° fotoğraflarda kulak merkezinden
   çıkan ışınlarla (3° kutular, arka yataydan alnın önüne) baş maskesinin (saç ∪ yüz derisi) yarıçapı modelin siluet
   yarıçapıyla karşılaştırılır. Fark, kafatası vertex'lerine sagital düzlemde kulak merkezinden dışarı uygulanır
   (−30…+45 mm, iki görüşün ortalaması, yüzeyde Laplace yumuşatma). Ağırlık yüz maskesinden 2 cm, kulaklardan ve
   boyundan 1.5 cm uzakta, kulak merkezi hizasının üstünde 1: yüz, burun, kulak ve boyun birebir aynı kalır.
   `report.json` → `accuracy.scalp_mm` (en büyük kaydırma), `views[].ear.scalp` (görüş başına önce / sonra medyan fark).
6. Alttan görüş (`alt`, isteğe bağlı): fit'e girmez (5 görüşlü sonuç birebir aynı kalır). Fit bittikten sonra kamerası
   son mesh sabitken burun dışı landmark'larla PnP'den bulunur (odak ortak `log f` ölçeğiyle; hata 20 px@1600'ü
   geçerse görüş atılır). Sonuç dizilerinin sonuna eklenir, `reproj_px_mean` ortalamasına girmez. Doku bu fotoğraftan
   burun altını, çene altını alır.

**`video.py`** (F13, isteğe bağlı)
- Girdi: `POST /api/jobs` alanı `video`; CLI'de kişi klasöründeki `video.mp4 / .mov / .m4v / .webm` (`--no-video` ile atlanır).
  Baş sağdan sola dönerken çekilmiş 5–10 sn'lik video.
- Çözme fotoğrafların ön işlemesiyle paralel çalışır (`video.start`). En fazla ilk 20 sn'den 40 eşit aralıklı kare
  taranır, MediaPipe yaw'ına göre iki yanda iki bant seçilir: |yaw| 14–32° (hedef 22°) ve 52–72° (hedef 60°;
  MediaPipe büyük açıyı eksik okur, gerçekte ~65–75°). Bantta en net karenin %60'ından net olanlar arasından hedefe
  en yakını alınır; eğimi ön fotoğraftan 15°'den fazla farklı ya da ifadesi > 0.4 olan kare atılır.
- Seçilen kareler fit'e `kind="video"`, ağırlık 0.5 (`VIDEO_WEIGHT`) ile ek landmark görüşü olarak girer, yanak/çene
  oval terimi olmadan (`fit.VIDEO_OVAL`). `nose.py`'de burun landmark'ları aynı ağırlıkla kullanılır (`VIDEO_IN_NOSE`).
  Doku video karelerini kullanmaz (sıkıştırma, hareket bulanıklığı).
- Odak: video EXIF taşımaz; ön fotoğrafın odak / uzun kenar oranı alınır, fit'teki ortak `log f` ikisini birlikte ölçekler.
- Video açılamazsa ya da uygun kare yoksa uyarı verilir, iş yalnız fotoğraflarla sürer (yedek zinciri, bölüm 6).
- `report.json → video` (video yoksa `null`): `{file, fps, frames_total, duration_s, decode_s, hw, rotation, samples,
  faces, yaw_range, selected: [{name, label, frame, time_s, yaw, pitch, sharpness}], wait_s, select_s, error?}`.

**`nose.py`**
- Burun maskesindeki vertex'lere `δ` (N×3) offset'i eklenir.
- Kayıplar:
  - tüm görüşlerde burun landmark'ları (45° görüşler burun derinliğini üçgenler, kişiye özgülüğün ana kaynağı budur)
  - ±90° varsa profil kaybı: maskenin her satırındaki en dış x ile projekte edilmiş burun vertex'lerinin `logsumexp` yumuşak max'ı karşılaştırılır
  - alttan görüş varsa burun deliği kaybı: preprocess delikleri MediaPipe burun bölgesindeki iki koyu blob olarak bulur
    (orta hattın iki yanında, subnasale'nin üstünde; bıyık elenir; pitch > −20° ise alttan sayılmaz). Şablondaki delik
    ağzı halkaları (`NOSTRIL_RIMS`, yanda 11 vertex) projekte edilip kontura iki yönlü chamfer ile oturur (σ 3 px).
    PnP kayması için görüşe 2B öteleme serbest (önsel 10 px). Test kişilerinde kontur hatası 6–8 px → 1.2–1.5 px,
    model delik alanı fotoğrafın %31–49'undan %67–72'sine çıkar; profil, landmark ve burun ölçüleri değişmez (kanat
    genişliği +0.1–0.9 mm). MediaPipe'ın alttan burun noktaları bıyık / dudak üstüne düştüğü için landmark kaybına girmez.
  - Laplacian düzgünlük
  - maske sınırında `δ → 0`
- **LYHM PCA kapsam dışıdır.** Veri elde ve zaman kalırsa yarın sabah eklenir.

### B — Doku + Araçlar

**`uv.py`** (bir kez çalışır, sonuç `assets/flame/uv.npz`)
- Önce FLAME 2023 Open zip'inde UV'li şablon var mı bakılır. Yoksa xatlas kullanılır: `vmapping` doğrudan `flame_index` olur.
- Aynı dosyaya **texel → (yüz, barycentric)** rasteri de ön hesaplanıp yazılır (2048² için birkaç saniye).

**`texture.py`**
1. Texel'in 3D konumu ve normali hesaplanır, her görüşe projekte edilip `cv2.remap` ile örneklenir.
2. Görünürlük Open3D `RaycastingScene` ile belirlenir: kameradan texel'e ışın atılır, ilk çarpılan yüz aynı mı diye bakılır.
3. Ağırlık: `cos(normal, bakış)^3 × maske × görünürlük`. Maske kenarları 15 px erode edilip yumuşatılır. Yüz derisi
   tam ağırlık alır; saç ve boyun derisi sınıf haritasından (`seg`) `PERSON_W` ile girer. Kıyafet, arka plan ve
   kıyafete 25 px'ten yakın ten hiç girmez (yaka kenarı ve kumaşın boyna yansıyan rengi). Uyumu kötü görüş
   (fit kaymış, yüz saça / arka plana düşüyor) azaltılır ya da atılır (`AGREE_*`, `report.json` → `texture.view_factor`).
   Göz bölgesi, göz küresi ve dudakta ön dışı görüşler ×0.1: kişi her fotoğrafta kameraya baktığı için iris her
   görüşte göz küresinin başka yerinde; karışınca soluk "hayalet iris" ve çift kaş oluşuyordu.
4. Renk eşitleme: görüşler ön görüşle başlayarak sırayla, önceki görüşlerle ortak yüz vertex'lerinde (ikisinin de
   < ~54° gördüğü yerler) log oranın ağırlıklı medyanıyla kanal kazancı alır. Kazanç yarım uygulanır ve 0.8–1.25
   ile sınırlıdır (`report.json` → `texture.gain`).
5. İki bantlı birleştirme: alçak bant (vertex aralığında renk ve ışık) tüm görüşlerin ağırlıklı ortalaması, ince
   ayrıntı (kaş, kirpik, sakal, gözenek) ağırlığın 4. kuvvetiyle, pratikte o noktaya en dik bakan görüşten. Fit
   1–3 mm kayınca düz ortalama ayrıntıyı çift ve bulanık yapıyordu (ekipte netlik ~%40, göz netliği ~2 kat arttı).
6. Boşluklar (kafa arkası, ağız içi): görülen renkler mesh üzerinde komşulara yayılır, UV boşlukları push-pull ile
   doldurulur (dikiş izi olmasın diye). Burun deliği içi (burun vertex'lerinin ortam kapanması ≥ ~0.6) hiçbir
   fotoğraf görmüyorsa koyu tene (medyan ten × 0.22) boyanır; alttan fotoğrafın iyi gördüğü kısım kendi rengini korur.
7. **Kulak, boyun ve kafanın yanı (herkes için genel kural, `GENERIC_*`):** bu bölgelerde fit 1–2 cm kayabildiği için
   fotoğraf kulağı model kulağına ve yanındaki kafa derisine kayık boyanıyordu (çift kulak); saç ve yaka rengi de
   bulaşıyordu. Artık:
   - Kulak ve boyun fotoğraftan renk almaz. Yüz kenarının ten rengiyle (kulak çevresindeki yanak texel'leri,
     parlaklığın %50–90 dilimi: sakal, gölge ve parlama dışarıda) 10 mm yumuşak geçişle doldurulur.
   - Kulağın 55–75 mm çevresinde, yüz maskesinin dışında kalan yerlerde fotoğraftaki ten pikselleri (seg yüz/vücut
     derisi) kendi rengi yerine bu ten rengini verir. Saç pikselleri kendi rengini verir, kıyafet ve arka plan
     hiç renk vermez. Ten rengine dönüş yalnız kulağın dibindeki ~1 cm'lik bantta (`GENERIC_EAR_SKIN`); bandın
     dışında ten pikseli renk vermez, bölge üstteki / arkadaki saçtan mesh dolgusuyla tamamlanır (kısa kesimde kafa
     derisi seg'de ten görünür, kulak çevresi kel bir hale gibi boyanıyordu). Bölge 55–75 mm: kayık fit'te fotoğraf
     kulağı model kulağının 2–4 cm arkasına düşüyor, daha dar bölgede geçiş bandına turuncu leke olarak boyanıyordu.
   - Saç dolgusu: saç bölgesinde zayıf (eğik açılı) gözlem dolguya yenilir (`HAIR_PRIOR`), dolgu yüz teni yerine iyi
     görülen saçın medyan renginde (gri-kahve lekeler yok); kişi maskesinin bulanık kuyruğu siluet kenarında sert
     kapıyla kesilir (arka plan rengi sızmasın). Hiçbir fotoğrafın iyi görmediği saça, iyi görülen saçtan alınan
     parlaklık detayı UV'de döşenir (`HAIR_DETAIL_*`, uydurma): kafanın arka-üstü kask gibi pürüzsüz kalmaz.
   - Yüz maskesi, alın ve kafanın tepesi değişmez. Burun texel'leri ve render'daki burun pikselleri bire bir aynıdır.
   - Ten dolgusu düz renk değil, gölgeli: görüntüleyici dokuyu ışıksız çizdiği için düz kulak karton gibi duruyordu.
     Önden-yukarıdan ışık (Lambert, `GENERIC_LIGHT`) × ortam gölgesi (AO, vertex başına 48 ışın, 3 cm) pişirilir;
     yanağın gölgesine göre normalize edilir (yanak = 1), kulak kıvrımları ve çene altı okunur.
   - Saçla kapalı kulak: kulak texel'lerinin fotoğraflarda saç görünen payı (`GENERIC_EAR_HAIR` = 0.5) aşılırsa o
     kulak ten dolgusu almaz, fotoğraftaki saçı korur. Karar kulak başına; kulak kenarına kayan birkaç saç pikseli
     kararı değiştirmez. Pay `report.json` → `texture.ear_hair` (ekipte 0.02–0.19).
8. `out/debug/` altına doku ve görüş başına ağırlık haritaları yazılır.

**`tools.py`**: bölüm 4'teki ağırlıkları, referans noktalarını, Python referans deformasyonunu ve testini içerir.

**`export.py`**: bölünmüş vertex'ler, UV ve doku ile GLB üretir. Ayrıca `tools.json` ve `report.json` yazar.

### C — Sunucu + Ön yüz

**`server.py`**: bölüm 3.6'daki API. Arka plan iş parçacığında `pipeline.run(job, progress_cb)` çağrılır.

**`frontend/`** (Vite, vanilla JS, Three.js)

| Dosya | İçerik |
|---|---|
| `main.js` | yükleme ekranı → ilerleme → görüntüleyici akışı |
| `upload.js` | 3 etiketli alan + isteğe bağlı alanlar. HEIC önizlemesi tarayıcıda çıkmayabilir, dosya adı göstermek yeterli. Uyarılar backend'den gelir |
| `viewer.js` | `GLTFLoader`, `OrbitControls`, `MeshBasicMaterial`, sRGB çıktı |
| `tools.js` | slider'lar (anlık mm / derece değeri). `BufferAttribute` güncellemesi bölüm 4'e birebir uyar. Araç seçilince `view`'a yumuşak kamera geçişi yapılır |
| `views.js` | bölüm 3.7'deki 6 butonlu görünüm |
| `compare.js` | iki mesh (orijinal geometri klonu ve düzenlenmiş), **tek doku ve tek kamera** paylaşır. Yan yana modda iki viewport `setScissor` ile çizilir. Perde modunda önce orijinal tam ekran, sonra düzenlenmiş perdenin solunda scissor ile çizilir |
| `history.js` | slider bırakıldığında değer anlık görüntüsü yığına eklenir. Geri al ve sıfırla buradan çalışır |
| `export.js` | sunucudan gelen düzenlenmemiş GLB baytları + `changes.json` (`{version, tools: {id: value}, units, created_at}`) |

---

## 6. Hata durumunda yedek zinciri ("Kişi 1 asla çökmez")

`pipeline.py` her adımı `try/except` içinde çalıştırır. Hata olursa adımın yedeği kullanılır, `report.json`'a `fallbacks` olarak yazılır ve kullanıcıya uyarı gösterilir.

| Adım hata verirse | Yedek |
|---|---|
| Bir görüşte landmark yok | O görüş atılır (ön görüş de yoksa iş durur ve net bir hata mesajı döner) |
| `fit` şekil aşaması | Sadece rijit fit ve β = 0 |
| `nose` | `vertices_flame` kullanılır |
| Laplacian blending | Ağırlıklı ortalama |
| `texture` tamamen | Ön görüşten basit projeksiyon, o da olmazsa düz ten rengi |
| `tools` jeodezik | Öklid mesafesiyle aynı smoothstep |

---

## 7. Zaman planı (Türkiye saati)

| Saat | Kilometre taşı | "Bitti" kontrolü |
|---|---|---|
| **16:00–17:00** | **M0: sözleşmeler ve mock'lar.** A: `flame.py` + `cli mock`. B: assets, UV kararı, `nose_refs.json`. C: Vite + FastAPI iskeleti, mock GLB'yi gösterme | Rastgele β ile `.obj` (burun kırmızı). Tarayıcıda mock baş dönüyor |
| **17:00–20:00** | **M1: modüller tek başına.** A: preprocess + fit. B: texture v1 + tools + export (mock fit ile). C: yükleme, ilerleme, 6 görünüm, 6 slider (mock tools.json ile) | A: mesh fotoğrafların üstüne projekte. B: mock üzerinde dokulu GLB ve tools testi geçiyor. C: slider'lar mock başı deforme ediyor |
| **20:00–21:00** | **M2: ilk uçtan uca entegrasyon** (`data/test-biz`) → etiket `v0.1` | Yüklemeden düzenlenebilir modele tarayıcıda, süre logu ile |
| **21:00–00:30** | **M3:** `nose.py`, karşılaştırma (yan yana + perde), geri al, dışa aktar, uyarılar, klinik ölçüm paneli, şablonlar, fark haritası → etiket `v0.2` | Zorunlu F1–F12 listesi tek tek işaretlenir |
| 00:30–08:00 | Uyku | |
| **08:00–10:30** | **M4: farklılaştırıcılar** (bölüm 10): fotoğrafta sonrası, bindirme, telefonla yükleme, pafta, Laplacian blending, video kareleri | Her özellik üç kişinin verisiyle denenir |
| **10:30** | **Özellik dondurma.** Bundan sonra sadece hata düzeltmesi | |
| 10:30–12:00 | README: kurulum, donanım, model ve lisans tablosu, mimari. Temiz makinede kurulum denemesi → `v1.0` | |
| **12:30** | Kod donar | |

İş üçe bölündüğü için bonusların çoğu kapsama alındı (bölüm 10). Kapsam dışı: LYHM burun PCA.
Kural: bir farklılaştırıcı yarım kalırsa arayüzden gizlenir, demoda yarım özellik gösterilmez.

---

## 8. Bağımlılıklar ve lisanslar (README tablosunun taslağı)

| Bileşen | Lisans | Not |
|---|---|---|
| FLAME 2023 Open | CC-BY-4.0 | atıf gerekli |
| MediaPipe + FaceLandmarker / selfie_multiclass modelleri | Apache-2.0 | |
| PyTorch | BSD-3 | |
| NumPy, SciPy, OpenCV (opencv-python) | BSD / Apache-2.0 | |
| Open3D | MIT | |
| trimesh | MIT | |
| xatlas (python-xatlas) | MIT | |
| pillow, pillow-heif | HPND / BSD-3 (libheif LGPL) | HEIC için **eklendi** |
| FastAPI, uvicorn, python-multipart | MIT / BSD | |
| Three.js, Vite | MIT | |
| LYHM (kullanılırsa) | araştırma amaçlı | **ticari değil**, işaretle |

---

## 9. Ekip çalışma kuralları

- `python -m backend.cli data/test-biz/<kisi>` komutu üç kişi (`eren`, `muhammet`, `salih`) için `main`'de **her zaman** çalışır. Push etmeden önce herkes en az birini çalıştırır.
- Kişiye özel yol haritaları: `docs/roadmap/muhammet.md`, `docs/roadmap/eren.md`, `docs/roadmap/salih.md`.
- Her modül `out/debug/<modül>_*.png` üretir. M0, M1 ve M2'de debug görselleri ekipçe birlikte kontrol edilir.
- Sözleşme (bölüm 3–4) değişikliği gerekirse önce bu dosya güncellenir, sonra kod.
- `out/` klasörünü `git add` etmeyin. `assets/flame/` git'te (lisanslar `assets/flame/README.md`); `uv.npz` hariç, onu `python -m backend.uv` üretir.

---

## 10. Farklılaştırıcılar: ortak sözleşmeler

Ayrıntılı görev dağılımı `docs/roadmap/` altındaki kişisel dosyalardadır. Burada sadece birden fazla kişiyi ilgilendiren kısımlar var.

### 10.1 Canlı klinik ölçüm paneli (Eren tanımlar, Salih gösterir)
- Ek referanslar: `glabella`, `columella`, `labrale_sup` (üst dudağın en ön noktası), `alar_crease_l`, `alar_crease_r`.
- `tools.json → ref_vertex` her referansın GLB vertex indeksini verir. Ön yüz ölçümleri **deforme edilmiş** konumlardan anlık hesaplar.
- Profil açıları YZ düzleminde (x yok sayılarak) hesaplanır.

| id | Tanım | Tipik aralık |
|---|---|---|
| `nasofrontal_deg` | nasion'da (glabella − nasion) ile (pronasale − nasion) arasındaki açı | 115–135° |
| `nasolabial_deg` | subnasale'de (columella − subnasale) ile (labrale_sup − subnasale) arasındaki açı | 90–110° |
| `goode_ratio` | (pronasale.z − alar_crease ortalaması.z) / ‖pronasale − nasion‖ | 0.55–0.60 |
| `nasal_length_mm` | ‖pronasale − nasion‖ | — |
| `tip_projection_mm` | pronasale.z − alar_crease ortalaması.z | — |
| `alar_width_mm` | ‖alar_l − alar_r‖ | — |
| `alar_intercanthal_ratio` | alar_width / ‖en_l − en_r‖ | ≈ 1.0 |

- `tools.json → metrics`: `[{id, label, unit, normal: [min, max]}]`.
- Python referansı `tools.py → compute_metrics()`, JS karşılığı `frontend/src/metrics.js`. Aynı mesh için ikisi 0.1 birim içinde aynı sonucu verir.
- Arayüzde not: "Bilgilendirme amaçlıdır, tıbbi tavsiye değildir. Aralıklar cinsiyete ve etnik kökene göre değişir."

### 10.2 Fotoğrafta sonrası (Muhammet hesaplar, Salih gösterir)
- `POST /api/jobs/{id}/photo_after`, gövde `{"view": "right90", "values": {"tip_rotation": 8, ...}}`, yanıt JPEG (uzun kenar 1600 px). Hedef süre < 300 ms.
- `backend/photo_warp.py → warp(job, view, values) -> np.ndarray`. Yer değiştirmeler `tools.py → apply_tools()` (Eren'in Python referansı) ile hesaplanır, görüntü dışında ayrı bir araç matematiği yazılmaz.

### 10.3 Fotoğraf üstü bindirme / kişiye özgülük kanıtı (Muhammet verir, Salih gösterir)
- `report.json → views: [{name, width, height, K, R, t, reproj_px, oval_px, kind, label, ear}]` (fotoğrafın küçültülmüş boyutuna göre; `oval_px` ±90°'de `null`). `kind`: `photo` ya da `video`; `label` video karelerinde arayüz etiketi ("Video sağ 21°"), fotoğraflarda `null`. `ear` yalnız ±90°'de: `{photo_px, d0_mm, d_mm, used, note?}`, kulak arka kenarı farkı (fotoğraf − model, + : fotoğraftaki kulak daha geride), kafa derinliği düzeltmesinden önce / sonra.
- `report.json → accuracy: {reproj_px_mean, reproj_px_video_mean, oval_px_mean, silhouette_err_mm, intercanthal_mm, head_depth_mm, head_depth_req_mm, scalp_mm}`. `reproj_px_mean` yalnız fotoğraf fit görüşleri (alttan ve video kareleri hariç); `reproj_px_video_mean` video karelerinin ortalaması (video yoksa `null`). `oval_px_mean`: yanak/çene hattı noktalarının model yüz sınırına ortalama uzaklığı. `head_depth_mm`: kulak ve kafanın arkasının geriye kaydırılma miktarı (0 = düzeltme yok); `head_depth_req_mm`: kulak farkının istediği (gerilme sınırından önce).
- Ön yüz bu kamerayla mesh'i fotoğrafın üstüne çizer (dönüşüm formülü Salih'in yol haritasında).

### 10.4 Hazır şablonlar (Eren tanımlar, Salih gösterir)
- `tools.json → presets: [{id, label, values: {tool_id: value}, title?, disabled?}]`. "Düz sırt", "Kalkık uç", "İnce uç", "Doğal küçültme".
- Sırt kemeri değeri kişiye göre yazılır (`tools.presets`): "Düz sırt" kemerin tamamını, "Doğal küçültme" %60'ını alır.
  Kemer yoksa (sırt zaten düz) "Düz sırt" `disabled: true` gelir; `title` düğmenin açıklamasıdır.

### 10.5 Fark haritası, ölçüm çizgileri, pafta, süre göstergesi (Salih)
- Sadece ön yüz. `tools.json` ve `report.json` dışında yeni veri gerekmez.

### 10.6 Telefonla canlı yükleme (Salih)
- Sunucu `0.0.0.0:8000`'de hem API'yi hem derlenmiş ön yüzü (`frontend/dist`) sunar.
- `GET /api/lan_url` bilgisayarın yerel ağ adresini döner. Ön yüz bunu QR kod olarak gösterir.
- Telefon aynı Wi-Fi'da (ya da bilgisayarın açtığı hotspot'ta) olmalıdır.
