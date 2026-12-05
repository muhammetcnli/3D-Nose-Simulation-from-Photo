# Muhammet: Geometri ve entegrasyon yol haritası

**Rol:** fotoğraflardan kişiye özgü 3D baş. Boru hattının (`pipeline.py`, `cli.py`) ve "Kişi 1 asla çökmez" kuralının sahibi.
**Sahip olduğun dosyalar:** `backend/flame.py`, `preprocess.py`, `fit.py`, `nose.py`, `photo_warp.py`, `pipeline.py`, `cli.py`, `requirements.txt`
**Ortak belge:** `docs/ARCHITECTURE.md`. Özellikle bölüm 3.1–3.3 (koordinatlar, kamera, `fit.npz`), 6 (yedekler) ve 10.2–10.3.

Öncelik etiketleri:
- **P0:** zorunlu. Olmazsa proje olmaz.
- **P1:** farklılaştırıcı.
- **P2:** zaman kalırsa.

---

## Kime ne, ne zaman teslim edeceksin?

| Saat | Teslim | Kime |
|---|---|---|
| 17:00 | `python -m backend.cli mock` → `out/mock/fit.npz` (ortalama baş + sahte kameralar) | Eren |
| 17:00 | `requirements.txt` + `flame.py` (Eren de FLAME'i yükleyecek) | Eren, Salih |
| 20:00 | Üç kişi için gerçek `fit.npz` | Eren |
| 21:00 | `pipeline.run(job, progress_cb)` imzası çalışır halde | Salih |
| 00:30 | `report.json` içinde `views` ve `accuracy` (bölüm 10.3) | Salih |
| 10:00 | `photo_warp.warp()` | Salih |

---

## M0 · 16:00–17:00 · Ortam ve FLAME (P0)

- [ ] Python 3.11 sanal ortamı ve `requirements.txt`: torch, mediapipe, opencv-python, numpy, scipy, trimesh, open3d, xatlas, fastapi, uvicorn, python-multipart, pillow, pillow-heif
- [ ] `backend/` klasörü, `__init__.py`, boş modül dosyaları (herkes kendi dosyasını doldurur)
- [ ] `flame.py`
  - `load_flame(path)`: pkl dosyasını `encoding="latin1"` ile aç.
    **Dikkat:** pkl içinde chumpy nesneleri varsa `pickle` `chumpy` modülünü arar. Paketi kurma (yeni NumPy ile bozuk). Bunun yerine `chumpy.*` sınıflarını sahte bir sınıfa eşleyen küçük bir `pickle.Unpickler` alt sınıfı yaz ve dizileri `np.array`'e çevir.
  - Kontrol: `v_template (5023, 3)`, `f (9976, 3)`, `shapedirs (5023, 3, 400)`. İlk 300 kanal şekil, sonraki 100 ifade.
  - `forward(beta[:100], psi[:50])`: `v_template + S·β + E·ψ` (torch, türevlenebilir)
  - `masks`: `FLAME_masks.pkl` dosyasından `nose`, `face`, `eye_region`
  - `landmarks_3d(verts)`: `mediapipe_landmark_embedding.npz` dosyasından üçgen ve barycentric ile 3D landmark. Dosyadaki anahtarları yazdır ve hangi 105 MediaPipe indeksinin kapsandığını not et.
- [ ] **Bitti kontrolü:** rastgele β ile `out/debug/flame_random.ply`, burun vertex'leri kırmızı. MeshLab ya da Windows 3D Görüntüleyici'de aç, ekip olarak bak.
- [ ] `cli.py mock`: β = 0, 3 sahte kamera (`front`: `R = diag(1, -1, -1)`, `t = (0, 0, 0.5)`, ±45° için Y ekseninde döndürülmüş hali). Görüntü yolları `data/test-biz/eren/*.jpg`. Sadece biçim testi.

## M1 · 17:00–20:00 · Ön işleme ve oturtma (P0)

### `preprocess.py`
- [ ] Görüntüyü aç (`.jpg`, `.png`, `.heic`), `ImageOps.exif_transpose` uygula, uzun kenarı 1600 px'e küçült.
- [ ] Odak: `f = f35 · sqrt(W² + H²) / 43.27` (tag 41989), sonra küçültme oranıyla çarp. Test verisinde `f35 = 26`.
- [ ] MediaPipe **Tasks FaceLandmarker** (`face_landmarker.task`, IMAGE modu, `num_faces=1`, `output_facial_transformation_matrixes=True`, `output_face_blendshapes=True`). Model sunucu açılışında **bir kez** yüklenir.
- [ ] MediaPipe ImageSegmenter `selfie_multiclass_256x256`:
  - kişi maskesi = arka plan dışındaki her şey (profil silüeti için)
  - yüz derisi maskesi (doku için)
- [ ] Burun maskesi: burun landmark'larının dış bükey zarfı, biraz dilate edilmiş.
- [ ] Yaw tahmini: transformation matrix'ten. Etiketle karşılaştır. `right` = baş kişinin kendi sağına dönük, burun görüntünün **solunu** gösterir.
- [ ] Uyarılar (Türkçe, kullanıcıya gidecek):
  - "Ön fotoğraf bulanık"
  - "Sağ 45° fotoğrafta yüz bulunamadı"
  - "Fotoğraf etiketi ters görünüyor, otomatik düzeltildi"
  - "Gülümseme algılandı, nötr ifade önerilir" (`mouthSmile*` > 0.4)
  - "Yüz çok küçük"
- [ ] **Bitti kontrolü:** `out/debug/preprocess_<view>.jpg`, landmark'lar, maske ve yaw yazısıyla. Üç kişinin 5 görüşü.

### `fit.py`
- [ ] Parametreler: β (100), ψ (50), `log f` (ortak), görüş başına axis-angle `r_i` ve `t_i`.
  - `r_i` başlangıcı: transformation matrix'ten.
  - `t_i` başlangıcı: landmark ölçeğinden.
- [ ] Aşama 1 (rijit, ~150 adım Adam, lr 1e-2): sadece `r_i`, `t_i`, `log f`.
- [ ] Aşama 2 (~300 adım): β ve ψ eklenir.
  - Kayıp: Huber landmark reprojeksiyonu (piksel / görüntü köşegeni), burun landmark'ları ×3.
  - Önseller: `1e-3·‖β‖²`, `1e-2·‖ψ‖²`. Değerleri debug görsellerine bakarak ayarla.
- [ ] ±90° görüşlerde MediaPipe güvenilmez. Bu görüşlerde landmark ağırlığı 0.2, sadece rijit kısmı ve göz, kulak çevresi kullanılsın. Asıl katkıları `nose.py`'deki silüet kaybından gelir.
- [ ] Ölçek kontrolü: `intercanthal_mm = ‖en_l − en_r‖ · 1000` 28–38 aralığında değilse uyarı ver.
- [ ] **Bitti kontrolü:** `out/debug/fit_<view>.jpg`, mesh kenarları fotoğrafın üstüne çizilmiş halde. Görüş başına `reproj_px` < ~4 px (1600 px görüntüde). Süre < 10 sn.

## M2 · 20:00–21:00 · Entegrasyon (P0)

- [ ] `pipeline.py`:
  - adımlar: preprocess → fit → nose → texture (Eren) → tools (Eren) → export (Eren)
  - her adım `try/except` içinde, yedeği bölüm 6'daki gibi
  - `progress_cb(step, progress)` çağrıları
  - `time.perf_counter` ile adım süreleri
- [ ] `cli.py data/test-biz/<kisi>` → `out/<kisi>/model.glb`, `tools.json`, `report.json`
- [ ] Salih'e `pipeline.run(job_dir, images: dict[str, path], progress_cb) -> dict` imzasını ver.
- [ ] **Bitti kontrolü:** üç kişi uçtan uca çalışıyor, toplam süre tablosu ekipte paylaşıldı. Etiket `v0.1`.

## M3 · 21:00–00:30 · Kişiye özgü burun (P0) + doğruluk raporu (P1)

### `nose.py`
- [ ] Değişken: burun maskesindeki (biraz dilate edilmiş) vertex'ler için `δ (N, 3)`. Başlangıç sıfır.
- [ ] Kayıplar:
  1. **Landmark:** tüm görüşlerde burun landmark'ları. 45° görüşler burnun derinliğini üçgenler.
  2. **Profil silüeti** (±90° görüşler):
     - Burun satır aralığında (nasion ile subnasale'nin projeksiyonları arası) kişi maskesinin her satırındaki en dış x değeri hedef.
     - Tahmin: o satıra yakın projekte edilmiş vertex'lerin x değerlerinin yumuşak max'ı, `τ · logsumexp(x / τ)`. Satıra yakınlık Gauss ağırlığıyla belirlenir.
     - `right90`'da burun görüntünün **soluna** bakar, en dış nokta minimum x'tir. İşareti çevir.
     - Huber kaybı.
  3. **Düzgünlük:** `‖L·δ‖²` (kotanjant ya da düzgün Laplacian) ve maske sınırında `δ → 0`.
- [ ] Sonuç patlarsa (silüet hatası artarsa ya da `‖δ‖` > 8 mm) `vertices_flame`'e dön ve uyarı ver.
- [ ] **Bitti kontrolü:** `out/debug/nose_<view>.jpg`, profil fotoğrafının üstüne **öncesi** (FLAME, mavi) ve **sonrası** (kırmızı) silüet çizilmiş. Burnun FLAME ortalamasından gerçekten ayrıldığı görünmeli.

### Doğruluk raporu (P1)
Jüriye "burun kişiye özgü" kanıtı olarak gidecek.
- [ ] `report.json → accuracy`:
  - `reproj_px_mean`
  - `silhouette_err_mm`: piksel hatası × z / f
  - `intercanthal_mm`
- [ ] `report.json → views`: `[{name, width, height, K, R, t, reproj_px}]`. Küçültülmüş görüntü boyutuna göre, Salih'in bindirmesi için.
- [ ] Küçültülmüş görüş fotoğraflarını `out/<kisi>/views/<ad>.jpg` olarak yaz (Salih sunacak).
- [ ] Üç kişi için FLAME ve burun ince ayarı ile silüet hatasını gösteren bir tablo çıkar. Sunum slaytına gidecek.

## M4 · 08:00–10:30 · Farklılaştırıcılar

### Fotoğrafta sonrası: `photo_warp.py` (P1, en büyük "vay" anı)
- [ ] `warp(job_dir, view, values) -> np.ndarray (BGR)`
  1. `v0` = mesh, `v1 = tools.apply_tools(v0, tools_json, values)`. Eren'in Python referansını kullan, araç matematiğini tekrar yazma.
  2. İkisini de `K, R, t` ile projekte et. Sadece o görüşte görünen vertex'leri al (Eren'in görünürlük hesabı ya da basit normal·bakış > 0).
  3. Seyrek 2D yer değiştirme `d = p1 − p0`. Burun maskesi dışında 10–15 px'lik bir halkaya `d = 0` noktaları ekle.
  4. `scipy.interpolate.griddata(..., method="linear")` ile yoğun alan, ardından Gauss yumuşatma.
  5. Geri bükme: `src = dst − d(dst)`, 2 sabit nokta iterasyonu, sonra `cv2.remap`.
- [ ] Süre < 300 ms için alanı sadece burun çevresindeki kutuda hesapla.
- [ ] **Bitti kontrolü:** `right90` görüşünde uç kalkıklığı +10° ve sırt kemeri −3 mm için öncesi / sonrası JPEG. Fotoğrafta yırtılma olmamalı.

### Video kareleri ek görüş olarak (P2)
- [ ] `video.mp4` dosyasından yaw açısı −60° ile +60° arasına yayılan 6–8 kare seç (her karede FaceLandmarker çalıştır).
- [ ] Sadece `fit` ve `nose` landmark kaybına ek görüş olarak eklenir, dokuya girmez. Süre bütçesini aşarsa kapat.
- [ ] Üç kişide silüet hatası düşüyor mu? Ölç, düşmüyorsa kapat.

## 10:30 sonrası
- [ ] Özellik yok, sadece hata düzeltme.
- [ ] README: "Kurulum" ve "Boru hattı" bölümleri, kullanılan modeller (FLAME 2023 Open CC-BY-4.0, MediaPipe Apache-2.0).
- [ ] Demo için üç kişinin modelini önceden üret, `out/` yedeğini ayrı bir klasöre kopyala.

---

## Tuzaklar ve ipuçları
- **Koordinatlar:** mesh hep kanonik kalır (Y yukarı, Z ileri, +X kişinin solu). Baş pozu sadece kameraya yazılır. Bunu bozarsan Eren'in dokusu ve Salih'in görünümleri kayar.
- **Açı adları:** `right45` = baş kişinin **kendi sağına** dönük, kamera model uzayında **+X** tarafında.
- **Önce rijit, sonra şekil:** ikisini aynı anda açarsan β kamera hatasını telafi etmeye çalışır, yüz bozulur.
- **Ölçek:** FLAME ölçeği β'dan gelir, `f` ve `t_z` birbirini telafi edebilir. EXIF `f` iyi bir başlangıç, çok uzaklaşırsa `log f`'ye önsel koy.
- **CPU yeter:** 5023 vertex için GPU şart değil, ama torch CUDA varsa `device` seçimi bir satır.
- Debug görsellerini her adımda üret. Ekip "bitti" kontrolünü bunlara bakarak yapıyor.
