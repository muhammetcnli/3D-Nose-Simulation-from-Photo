# README bölümleri taslağı (Eren): Doku, Burun araçları, Klinik ölçümler, Bilinen sınırlar

Salih'in README iskeletine bu başlıklarla taşınır.

## Doku

- Doku sadece kişinin kendi fotoğraflarından gelir. FLAME albedo ya da doku modeli kullanılmaz.
- UV: yüz ve burun için ayrı LSCM parçaları (yüzde dikiş yok; burun mm² başına ~113 texel, yüz ~35). Geri kalan xatlas ile.
  `python -m backend.uv` bir kez çalıştırılır ve `assets/flame/uv.npz`'yi üretir.
- Bake (2048², ~7 sn):
  - Her texel her fotoğrafa projekte edilir. Görünürlük Open3D ışın testiyle kontrol edilir.
  - Ağırlık = cos³ (bakış açısı) × yumuşak yüz maskesi. ±90° görüşler burundan uzaklaştıkça %10'a düşer.
  - Saç ve kulak, kişi maskesinden düşük ağırlıkla gelir; boyunda bu kullanılmaz.
- Hiçbir fotoğrafın görmediği yerler (kafa arkası, burun delikleri, çene altı) mesh üzerinde komşu renklerden doldurulur
  (harmonik dolgu, `texture.mesh_fill`).
- Ağız içi ve dudak temas yüzeyleri fotoğraftan renk almaz; dudak renginden doldurulur. Aksi halde ağız köşelerinde
  diş ya da yanak rengi leke oluyordu.

## Burun araçları

- 6 araç: sırt kemeri, uç çıkıklığı, uç kalkıklığı, uç genişliği, kanat tabanı genişliği, sırt genişliği.
- Ağırlıklar FLAME vertex'lerinde jeodezik mesafe + smoothstep ile hesaplanır. Burun maskesi (3 halka genişletilmiş)
  dışında ağırlık 0'dır.
- Kaydırıcı değeri modelde gerçekten o kadar mm ya da derecedir. Test: `python -m backend.tools --test`
  (doğruluk ±0.01 mm / ±0.1°, ters üçgen yok, komşu üçgen uzama oranı < 1.5).

## Klinik ölçümler ve hazır şablonlar

- 7 ölçü (`tools.compute_metrics`, ön yüzde `metrics.js`; ikisi 1e-13 içinde aynı):
  alın–burun açısı, burun–dudak açısı, Goode oranı, burun uzunluğu, uç çıkıklığı, kanat genişliği, kanat / göz arası oranı.
- 4 şablon: Düz sırt, Kalkık uç, İnce uç, Doğal küçültme.
- Doğrulama: `python -m backend.tools --metrics out/<kisi>` iki şey üretir:
  - ölçü tablosu ve şablonların ölçüleri beklenen yönde değiştirdiğinin kontrolü
  - `out/debug/refs_profile.png`: referans noktaları ve açı çizgileri, ±90° fotoğrafların üstünde.
    Jüri "ölçümleri nasıl doğruladınız" diye sorarsa gösterilecek görsel budur.
- Bilgilendirme amaçlıdır, tıbbi tavsiye değildir. Normal aralıklar cinsiyete ve etnik kökene göre değişir.

## Bilinen sınırlar

- **Kafa arkası:** fotoğraflarda görülmez. Kenardaki saç renginden düz bir renkle doldurulur; saç teli dokusu yoktur.
- **Burun delikleri, çene altı:** fotoğraflarda görülmez, komşu renklerden doldurulur.
- **Kulaklar:** FLAME kulağı kişinin kulağına tam oturmaz; kulak dokusu soluk ya da kaymış olabilir.
- **Bıyık / sakal:** üst dudak profilini gizler. `labrale_sup` noktası birkaç mm yukarıda kalabilir; bu da burun–dudak
  açısını birkaç derece büyütebilir.
- **Uç kalkıklığı aracı** ucu subnasale etrafında döndürür, ama columella'nın alt kısmı az hareket eder. Bu yüzden 8°'lik
  dönüş burun–dudak açısını yalnız ~0.5° artırır.
