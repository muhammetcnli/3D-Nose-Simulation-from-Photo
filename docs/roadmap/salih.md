# Salih: Sunucu ve ön yüz yol haritası

**Rol:** kullanıcının ve jürinin gördüğü her şey. FastAPI sunucusu, Three.js görüntüleyici, zorunlu F1–F12, ön yüzdeki tüm farklılaştırıcılar ve demo akışı.
**Sahip olduğun dosyalar:** `backend/server.py`, `frontend/**`, `README.md` iskeleti
**Ortak belge:** `docs/ARCHITECTURE.md`. Özellikle bölüm 3.4–3.7 (GLB, `tools.json`, API, standart görünümler), 4 (araç matematiği), 10.

Öncelik etiketleri:
- **P0:** zorunlu.
- **P1:** farklılaştırıcı.
- **P2:** zaman kalırsa.

---

## Kimden ne, ne zaman bekliyorsun?

| Saat | Ne | Kimden | O gelene kadar |
|---|---|---|---|
| 17:30 | `out/mock/model.glb` + `tools.json` | Eren | Herhangi bir GLB + elle yazılmış küçük `tools.json` |
| 21:00 | `pipeline.run(job_dir, images, progress_cb)` | Muhammet | Sahte iş: 10 sn'de adım adım ilerleyip mock dosyaları döndüren fonksiyon |
| 22:00 | `ref_vertex`, `metrics`, `presets` ve Python referansı | Eren | Panel tasarımı sahte verilerle |
| 00:30 | `report.json → views, accuracy` | Muhammet | — |
| 10:00 | `photo_warp.warp()` | Muhammet | Uç nokta sahte görüntü döndürür |

---

## M0 · 16:00–17:00 · İskelet (P0)

- [ ] `frontend/`: `npm create vite@latest` (vanilla JS), `npm i three`. `vite.config.js` içinde `/api` → `http://localhost:8000` proxy.
- [ ] `backend/server.py`:
  - FastAPI, bölüm 3.6'daki uç noktalar
  - iş durumu bellekte bir sözlük
  - işler tek bir `ThreadPoolExecutor(max_workers=1)` ile sırayla çalışır
  - modeller `@app.on_event("startup")` içinde bir kez yüklenir (Muhammet'in yükleme fonksiyonu)
- [ ] Yüklenen dosyalar `tempfile.mkdtemp()` içine yazılır, iş bitince fotoğraflar silinir. Loglara dosya içeriği yazılmaz.
- [ ] **Bitti kontrolü:** tarayıcıda herhangi bir GLB dönüyor ve yakınlaştırılabiliyor (OrbitControls).

## M1 · 17:00–20:00 · Zorunlu akış (P0)

### Yükleme ekranı: `upload.js` (F1, F2)
- [ ] Üç etiketli alan: **Ön**, **Sağ 45°**, **Sol 45°**. Her birinin yanında küçük bir yön çizimi:
  - "Sağ 45°: başınızı kendi sağınıza çevirin"
  - "Sol 45°": tersi
- [ ] İsteğe bağlı alanlar: **Sağ 90°**, **Sol 90°**, **Video (5–10 sn)**. "Profil fotoğrafları burnun doğruluğunu artırır" notu.
- [ ] Sürükle-bırak ve tıklayıp seçme. `accept="image/*,.heic"`. HEIC önizlemesi çıkmazsa dosya adını göster.
- [ ] İstemci tarafı kontroller: zorunlu 3 alan dolu mu, dosya boyutu < 25 MB mı. Sunucudan gelen uyarılar ilgili alanın altında gösterilir.

### İlerleme ekranı (F3)
- [ ] 500 ms'de bir `GET /api/jobs/{id}`. Adım adları Türkçe:
  1. Fotoğraflar hazırlanıyor
  2. Yüz oturtuluyor
  3. Burun inceleniyor
  4. Doku oluşturuluyor
  5. Araçlar hazırlanıyor
- [ ] İlerleme çubuğu ve canlı sayaç ("23,4 sn").
- [ ] Bitince adım süreleri küçük bir tabloda gösterilir. Bu F18 süre göstergesini de karşılar.

### Görüntüleyici: `viewer.js` (F4)
- [ ] `GLTFLoader` ile model yüklenir. Malzeme her zaman şöyle değiştirilir:
  ```js
  const tex = mesh.material.map;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  mesh.material = new THREE.MeshBasicMaterial({ map: tex });
  ```
- [ ] `renderer.outputColorSpace = THREE.SRGBColorSpace`, `camera.near = 0.01` (birim metre).
- [ ] `OrbitControls`. Hedef `tools.json → head_center`.

### Standart görünümler: `views.js` (F6)
- [ ] 6 düğme: Ön, Sağ 45°, Sol 45°, Sağ 90°, Sol 90°, Alt. Konumlar bölüm 3.7'de.
  **Dikkat:** `right` görünümü kamerayı **+X** tarafına koyar (baş sağa dönük görünür).
- [ ] Görünüme geçiş 400 ms yumuşak animasyonla (konumu lerp ile, `controls.update()`).

### Araç paneli: `tools.js` (F5, F7)
- [ ] Slider'lar `tools.json → tools` listesinden **otomatik** üretilir, araç adı kodda yazılmaz. Etiket, anlık değer ("+2,4 mm", "−8°") ve sıfırla düğmesi.
- [ ] Deformasyon (bölüm 4, Eren'in Python referansıyla birebir):
  ```js
  // base: orijinal konumlar (Float32Array kopyası), pos: geometry.attributes.position.array
  pos.set(base);
  for (const t of tools) {
    const val = values[t.id];
    if (!val) continue;
    for (let k = 0; k < t.idx.length; k++) {
      const i = t.idx[k], w = t.w[k];
      // translate:  pos += w * val/1000 * axis
      // rotate:     açı = w * val°, pivot etrafında axis'te döndür, farkı ekle
      // scale_x:    pos.x += (w * val / t.ref_width_mm) * base.x
    }
  }
  geometry.attributes.position.needsUpdate = true;
  ```
  Her yer değiştirme **base** üzerinden hesaplanır, sonuçlar toplanır.
- [ ] Bir slider'a dokunulunca kamera o aracın `view` görünümüne geçer (F7).
- [ ] **Bitti kontrolü:** mock başta 6 araç da yumuşak deforme ediyor. Eren'in testteki örnek değeriyle JS sonucu aynı (konsolda bir vertex'i karşılaştır).

## M2 · 20:00–21:00 · Entegrasyon (P0)
- [ ] `server.py` → `pipeline.run` gerçek fonksiyona bağlanır. Üç kişiyle tarayıcıdan uçtan uca denenir.
- [ ] Hata durumunda net bir Türkçe mesaj gösterilir, sayfa çökmez.

## M3 · 21:00–00:30 · Zorunlular tamam (P0) + ilk farklılaştırıcılar (P1)

### Karşılaştırma: `compare.js` (F8)
- [ ] İki mesh: orijinal (geometri klonu) ve düzenlenmiş. **Aynı doku, aynı kamera.**
- [ ] **Yan yana:**
  ```js
  renderer.setScissorTest(true);
  // sol yarı
  renderer.setViewport(0, 0, w/2, h); renderer.setScissor(0, 0, w/2, h);
  // ... orijinali çiz
  // sağ yarı
  renderer.setViewport(w/2, 0, w/2, h); renderer.setScissor(w/2, 0, w/2, h);
  // ... düzenlenmişi çiz
  ```
  Kamera `aspect`'i yarım genişliğe göre güncellenir.
- [ ] **Perde:** tam ekran orijinal çizilir, sonra `setScissor(0, 0, perdeX, h)` ile düzenlenmiş. Sürüklenebilir dikey çizgi.

### Geri al / sıfırla: `history.js` (F9)
- [ ] Slider bırakıldığında (`change` olayı) değerlerin kopyası yığına eklenir. Ctrl+Z ile geri al, "Tümünü sıfırla" düğmesi.

### Dışa aktar: `export.js` (F10)
- [ ] Sunucudan gelen **düzenlenmemiş** GLB baytları olduğu gibi indirilir.
- [ ] `changes.json`: `{version: 1, created_at, units: {mm, deg}, tools: {id: value}, metrics_before, metrics_after}`

### Klinik ölçüm paneli: `metrics.js` (P1, bölüm 10.1)
- [ ] Ölçüler `tools.json → ref_vertex` ile **deforme edilmiş** konumlardan her karede hesaplanır.
- [ ] Panel satırı: ad, değer, normal aralık. Aralık dışındaysa turuncu, içindeyse yeşil. Başlangıç değeri gri olarak yanında ("92° → 101°").
- [ ] Panelin altında not: "Bilgilendirme amaçlıdır, tıbbi tavsiye değildir."

### Ölçüm çizgileri (F15, P1)
- [ ] Profil görünümünde nasion–pronasale, subnasale–labrale_sup gibi çizgiler ve açı yayları.
- [ ] `CSS2DRenderer` ile mm ve derece etiketleri. Bir düğmeyle açılıp kapanır.

### Fark haritası (F16, P1)
- [ ] Vertex başına `|pos − base|` (mm) → renk (0 mm doku rengi, 4 mm koyu kırmızı). Vertex rengi olarak verilir.
- [ ] Açılınca `MeshBasicMaterial({ map, vertexColors: true })`. Doku ile çarpılır, kişi tanınır kalır. Yanında renk ölçeği.

### Hazır şablonlar (P1, bölüm 10.4)
- [ ] `tools.json → presets` düğmeleri. Tıklanınca slider'lar 300 ms'de hedef değerlere animasyonla gider. Geri al yığınına eklenir.

## M4 · 08:00–10:30 · Demo farklılaştırıcıları

### Kanıt modu: model fotoğrafın üstünde (P1, bölüm 10.3)
- [ ] `report.json → views` listesinden görüş seçilir. Fotoğraf (`/api/jobs/{id}/views/<ad>.jpg`) arka plan olur, mesh üstüne yarı saydam ya da sadece kontur olarak çizilir.
- [ ] OpenCV kamerasından Three.js kamerasına dönüşüm (w, h: görüntü boyutu; n, f: near, far):
  ```js
  cam.projectionMatrix.set(
    2*fx/w, 0,      1 - 2*cx/w,        0,
    0,      2*fy/h, 2*cy/h - 1,        0,
    0,      0,      -(f+n)/(f-n),      -2*f*n/(f-n),
    0,      0,      -1,                0);
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  // görüş matrisi: diag(1,-1,-1) · [R | t]   (OpenCV → OpenGL)
  const V = new THREE.Matrix4().set(
     R[0][0],  R[0][1],  R[0][2],  t[0],
    -R[1][0], -R[1][1], -R[1][2], -t[1],
    -R[2][0], -R[2][1], -R[2][2], -t[2],
     0, 0, 0, 1);
  cam.matrixAutoUpdate = false;
  cam.matrixWorldInverse.copy(V);
  cam.matrixWorld.copy(V).invert();
  ```
  Canvas en-boy oranı fotoğrafınkine eşit olmalı.
- [ ] Köşede `accuracy` değerleri: "Ortalama sapma: 2,1 px · Profil silüeti: 0,8 mm".

### Fotoğrafta sonrası (P1, bölüm 10.2)
- [ ] "Fotoğrafımda gör" sekmesi: görüş seçimi (önerilen `right90` ya da `front`).
- [ ] Slider bırakıldığında 300 ms debounce ile `POST /api/jobs/{id}/photo_after`. Orijinal ve sonuç arasında perde ile karşılaştırma.
- [ ] Sunucu tarafında uç nokta `photo_warp.warp()`'ı çağırır.

### Telefonla canlı yükleme (P1, bölüm 10.6)
Jüriden biriyle canlı demo için.
- [ ] `npm run build` → `server.py` `frontend/dist`'i `StaticFiles` ile sunar. Tek komut: `uvicorn backend.server:app --host 0.0.0.0 --port 8000`.
- [ ] `GET /api/lan_url`: UDP soket hilesi ile yerel IP (`socket.connect(("8.8.8.8", 80))`, paket gönderilmez).
- [ ] Ana ekranda QR kod (`qrcode` npm paketi, MIT).
- [ ] Telefonda açılan sayfada yükleme alanları `<input type="file" accept="image/*" capture="environment">`. Yükleme bitince bilgisayar ekranı işi otomatik takip eder (son işi gösterme).
- [ ] Demo öncesi: bilgisayarın hotspot'u ile telefonda dene. Okul ya da yarışma Wi-Fi'ı cihazları birbirinden izole edebilir.

### Pafta (F17, P2)
- [ ] Ekran dışı render ile 6 görünümde öncesi / sonrası, ölçüm tablosu, değişiklik listesi, tarih. Tek sayfa.
- [ ] `window.print()` ile yazdırma CSS'i yeterli ("PDF olarak kaydet"). Ek kütüphane gerekmez.

## 10:30 sonrası
- [ ] Sadece hata düzeltme.
- [ ] README iskeleti: proje özeti, ekran görüntüleri, kurulum (Windows, Python 3.11, Node), donanım, çalıştırma komutu, mimari özeti (`docs/ARCHITECTURE.md`'ye bağlantı). Diğerleri kendi bölümlerini doldurur.
- [ ] **Demo provası (11:00):** 3 dakikalık akış.
  1. Telefonla yükleme
  2. İlerleme ve süre
  3. Model ve kanıt modu
  4. Şablon "Kalkık uç" ve ölçüm paneli
  5. Fotoğrafta sonrası
  6. Perde karşılaştırma
  7. Dışa aktar

  Yedek: önceden üretilmiş model ile aynı akış.

---

## Tuzaklar ve ipuçları
- **Renk:** `MeshBasicMaterial`, doku `SRGBColorSpace`, çıktı `SRGBColorSpace`. Biri eksikse yüz soluk ya da çok koyu görünür.
- **Birimler:** model metre, slider mm. `val / 1000` unutulursa burun 1 m uzar.
- **Performans:** her slider hareketinde sadece `idx` listesindeki vertex'leri güncellemek yeter. 5310 vertex'te tam döngü de sorun değil.
- **Bölünmüş vertex'ler:** araç ağırlıkları zaten GLB indeksinde geliyor, ön yüzde ek iş yok. Normal hesaplamaya gerek yok (`MeshBasicMaterial`).
- **Arayüz metinleri Türkçe, ondalık ayracı virgül:** `toLocaleString("tr-TR", { maximumFractionDigits: 1 })`.
- Yarım kalan bir farklılaştırıcıyı demoda gösterme, düğmesini gizle.
