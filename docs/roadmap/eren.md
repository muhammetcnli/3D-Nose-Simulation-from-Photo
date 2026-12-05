# Eren: Doku ve burun araçları yol haritası

**Rol:** kişinin kendi fotoğraflarından dikişsiz, gerçekçi doku. 6 burun aracının matematiği, klinik ölçümler ve dışa aktarma.
**Sahip olduğun dosyalar:** `backend/uv.py` (tek seferlik), `texture.py`, `tools.py`, `export.py`, `assets/flame/nose_refs.json`
**Ortak belge:** `docs/ARCHITECTURE.md`. Özellikle bölüm 3.3–3.5 (`fit.npz`, GLB, `tools.json`), 4 (araç matematiği), 10.1 ve 10.4.

Öncelik etiketleri:
- **P0:** zorunlu.
- **P1:** farklılaştırıcı.
- **P2:** zaman kalırsa.

---

## Kime ne, ne zaman teslim edeceksin?

| Saat | Teslim | Kime |
|---|---|---|
| 17:30 | **Şablon başından** `out/mock/model.glb` + `tools.json` (gri doku olabilir) | Salih (ön yüzü bununla geliştirecek) |
| 20:00 | `texture.bake()`, `tools.build()`, `export.write()` fonksiyonları | Muhammet (pipeline'a bağlayacak) |
| 22:00 | `tools.json` içinde `ref_vertex`, `metrics`, `presets` | Salih |
| 22:00 | `tools.apply_tools()` ve `compute_metrics()` Python referansı | Salih (JS'e taşıyacak), Muhammet (photo_warp) |

---

## M0 · 16:00–17:00 · Varlıklar ve UV (P0)

- [ ] `assets/flame/` dosyalarını indir ve ekibe dağıt: FLAME 2023 Open, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz`. Muhammet'in `flame.py`'si hazır olana kadar pkl dosyasını sadece okumak için onun Unpickler hilesini kullan.
- [ ] **UV kararı:**
  - FLAME 2023 Open zip'inde UV'li bir `.obj` (`vt` satırları) var mı bak. Varsa onu kullan.
  - Yoksa: `xatlas.parametrize(v_template, faces)` → `vmapping, indices, uvs`. `vmapping` doğrudan `flame_index` olur.
- [ ] `uv.py` → `assets/flame/uv.npz`: `uv (Ng, 2)`, `faces_uv (F, 3)`, `flame_index (Ng,)`
- [ ] **Texel rasteri** (aynı dosya, 2048²): her texel için `face_id (int32, −1 = boş)` ve `bary (3 × float32)`. Üçgen başına bounding box içinde barycentric hesabı yeterli, bir kez çalışır.
- [ ] **Bitti kontrolü:** `out/debug/uv_layout.png` (UV adaları çizgi olarak) ve `out/debug/uv_checker.png` (dama tahtası dokulu mesh render'ı). Yüzde büyük bozulma olmamalı.

## M1 · 17:00–20:00 · Referanslar, araçlar ve dışa aktarma (P0)

### Referans noktaları: `assets/flame/nose_refs.json`
- [ ] Şablon mesh üzerinde FLAME vertex indeksleri. Önce sezgisel bul, sonra gözle doğrula:
  - `pronasale`: burun maskesinde en büyük z
  - `nasion`: orta hatta (|x| < 2 mm) gözlerin hizasında en küçük z
  - `subnasale`: pronasale'nin altında, orta hatta, burun ile dudak arasındaki en içteki nokta
  - `rhinion`: nasion ile pronasale arasının ~%55'i, orta hatta
  - `dome_l/r`, `alar_l/r` (kanadın en dış noktası), `alar_crease_l/r` (kanadın yanağa birleştiği yer), `dorsum_l/r` (rhinion hizasında sırtın kenarları)
  - `en_l/r` (iç göz köşeleri), `glabella`, `columella`, `labrale_sup`
- [ ] **Bitti kontrolü:** `out/debug/refs_front.png` ve `refs_profile.png`, noktalar adlarıyla. Ekip birlikte bakar.

Render için ek bağımlılık gerekmez: Open3D `RaycastingScene` ile kameradan ışın at, normal·ışık ile gri gölgeleme yap.

### `tools.py` (bölüm 4'e birebir uy)
- [ ] Kenar grafı + `scipy.sparse.csgraph.dijkstra` ile jeodezik mesafe.
- [ ] Ağırlık: `w = 1 − smoothstep(r_in, r_out, d)`, dilate edilmiş burun maskesiyle sınırlı.
  - Simetrik araçlarda mesafe iki yansımalı merkezin minimumu.
  - Ağırlıklar `flame_index` ile bölünmüş vertex'lere kopyalanır.
- [ ] `ref_width_mm` değerleri kişinin kendi mesh'inden hesaplanır.
- [ ] `apply_tools(verts, tools_json, values) -> verts`: tüm yer değiştirmeler **orijinalden** hesaplanıp toplanır. Muhammet (`photo_warp`) ve Salih (JS) bunu referans alacak.
- [ ] **Testler** (`python -m backend.tools --test`):
  - her araçta `value = max` iken ağırlığı 1 olan vertex'lerin hareketi = `value` ± 0.01 mm
  - `tip_rotation`'da açı = `value` ± 0.1°
  - `scale_x` araçlarında referans genişlik tam `value` mm değişiyor
  - komşu üçgenlerde kenar uzunluğu oranı < 1.5 (yırtılma ya da basamak yok)
- [ ] **Bitti kontrolü:** her araç için `out/debug/tool_<id>_min.png` / `_max.png`, referans görünümünden ve ağırlıklar renkli.

### `export.py`
- [ ] `trimesh.Trimesh(vertices=v[flame_index], faces=faces_uv, visual=TextureVisuals(uv, image), process=False)` → `.export("model.glb")`
- [ ] `tools.json` (bölüm 3.5) ve `report.json`. `report.json`'daki ortak alanları Muhammet'le konuş.
- [ ] **17:30 teslimi:** şablon baş (β = 0) ve gri ya da dama tahtası doku ile `out/mock/model.glb` + `tools.json`. Salih bunu bekliyor, en erken bu çıksın.

### `texture.py` v1 (mock `fit.npz` ile başla, 20:00'de gerçeğe geç)
- [ ] Texel'lerin 3D konumu ve normali (rasterden).
- [ ] Görüş başına:
  - projeksiyon ve `cv2.remap` ile örnekleme
  - görünürlük: Open3D `RaycastingScene.cast_rays`, kameradan texel'e ışın, çarpan üçgen = texel'in üçgeni mi?
  - ağırlık: `max(0, cos(n, bakış))³ × yüz maskesi`. Maske 15 px erode, 15 px Gauss yumuşatma.
- [ ] v1: ağırlıklı ortalama. Boş texel'ler `cv2.inpaint`, UV adalarına 8 px dilatasyon.
- [ ] **Bitti kontrolü:** `out/debug/texture.png`, `texture_weights_<view>.png` ve 6 görünümden render. Süre < 10 sn.

## M2 · 20:00–21:00 · Entegrasyon (P0)
- [ ] Muhammet'in gerçek `fit.npz`'i ile üç kişide çalıştır. Pipeline'a bağlanmasına yardım et.
- [ ] Tarayıcıda Salih'le birlikte dokuya bak: sRGB doğru mu, UV ters mi (glTF'te V ekseni çevrilir), dikiş var mı?

## M3 · 21:00–00:30 · Kalite (P0) ve klinik ölçümler (P1)

### Doku kalitesi
Jürinin ilk 3 saniyede gördüğü şey bu.
- [ ] **Renk eşitleme:** her görüş için Lab uzayında, ön görüşle örtüşen texel'lerde ortalama ve std eşleme. Önce ön görüş, sonra ±45, sonra ±90.
- [ ] **Silüet kenarı:** maske kenarındaki arka plan sızıntısını kes (erode), kenara yakın texel'lerin ağırlığını sıfıra yaklaştır.
- [ ] **Parlama bastırma (P1):** HSV'de çok parlak ve düşük doygunluklu pikseller (burun ucundaki flaş ya da ışık parlaması) için ağırlığı düşür. Böylece o noktayı başka görüş doldurur, model döndürülünce parlama "yapışık" görünmez.
- [ ] Kafa arkası ve boyun gibi hiç görülmeyen yerler: saç maskesinden ortalama saç rengi, yüzde ortalama ten rengi. Push-pull doldurma.

### Klinik ölçümler ve şablonlar (P1, bölüm 10.1 ve 10.4)
- [ ] `tools.json → ref_vertex`: her referans için GLB vertex indeksi (`flame_index` içindeki ilk eşleşme).
- [ ] `tools.json → metrics`: id, etiket, birim, normal aralık.
- [ ] `compute_metrics(verts, ref_vertex) -> dict`: tablodaki 7 ölçü. Üç kişide değerler mantıklı mı? Örneğin nazolabial açı 80–120° arasında olmalı. Değilse referans noktası yanlış seçilmiştir.
- [ ] `tools.json → presets`: 4 şablon. Değerleri öncesi / sonrası render'larına bakarak seç, doğal görünsünler:
  - "Düz sırt": `dorsal_hump −3`
  - "Kalkık uç": `tip_rotation +8`, `tip_projection +1`
  - "İnce uç": `tip_width −2`, `alar_base −1.5`
  - "Doğal küçültme": karma
- [ ] **Bitti kontrolü:** `python -m backend.tools --metrics out/<kisi>` ölçü tablosunu yazdırıyor. Her şablon uygulanınca ölçüler beklenen yönde değişiyor (örneğin "Kalkık uç" → nazolabial açı artıyor).

## M4 · 08:00–10:30 · Doku son kalite

- [ ] **Laplacian piramit blending (P1):** 4–5 seviye. Her seviyede ağırlıklar normalize edilir, ağırlık haritaları da Gauss piramidiyle yumuşatılır. Dikişleri ve renk geçişlerini yok eder. Patlarsa ağırlıklı ortalamaya dön (bölüm 6).
- [ ] **4096² doku (P2):** toplam süre 60 sn altında kalıyorsa aç (`config.TEX_SIZE`).
- [ ] Araç bölgelerinin ince ayarı: `r_in` / `r_out` değerleri. Üç kişide uç araçları sırta, sırt araçları dudağa taşmamalı.
- [ ] Sunum için üç kişinin öncesi / sonrası render'larını hazırla (6 görünüm). Salih'in pafta tasarımıyla aynı düzende olsun.

## 10:30 sonrası
- [ ] Sadece hata düzeltme.
- [ ] README: **lisans tablosu** (her model ve kütüphane, ticari olmayanlar işaretli) ve "Doku" / "Burun araçları" bölümleri.

---

## Tuzaklar ve ipuçları
- **glTF UV yönü:** glTF'te V aşağıdan yukarı değil yukarıdan aşağıya. trimesh genelde çevirir, ilk tarayıcı denemesinde doku ters görünürse `uv[:, 1] = 1 − uv[:, 1]`.
- **Bölünmüş vertex'ler:** ağırlıklar, referanslar ve yer değiştirmeler her zaman FLAME indeksinde hesaplanır, sonra `flame_index` ile kopyalanır. Böylece dikiş açılmaz.
- **Görünürlükte kendini vurma:** ışını texel'den kameraya atıyorsan başlangıcı normal yönünde ~0.5 mm kaydır.
- **Renk uzayı:** OpenCV BGR okur, doku PNG'si RGB yazılmalı. Doku sRGB olarak işaretlenir.
- **Süre:** rasteri bir kez hesapla ve diskte tut, kişi başına sadece örnekleme ve harmanlama çalışsın.
