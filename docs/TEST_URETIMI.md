# Test üretimi el kitabı (6 Aralık, 12:30–13:00)

Bu pencerede hata yapmanın bedeli çok ağır: **Kişi 1'in modeli 10 dakikada çıkmazsa takım hiç puan alamaz.**
Hız bonusu ekran kaydından ölçülür: süre, fotoğraflar yüklendiği andan düzenlenebilir model ekranda görünene kadar sayılır.
5 dakikanın altı +5, 3 dakikanın altı +10, 1 dakikanın altı +20 puan.
Her adım tek tek ve sesli yapılır. Bu el kitabının provası 11:30'da yapılır.

## Roller

| Kişi | Görev |
|---|---|
| Salih | Klavye ve fare: sunucu, tarayıcı, dışa aktarma |
| Muhammet | Kontrol listesini sesli okur, ekranda saati ve uyarıları izler; pipeline hatasında ilk müdahale |
| Eren | Ekran kaydı (OBS), dosya adları, hackathon.prosicht.com yüklemesi |

## A. 11:30'a kadar hazırlık (laptop: Salih, RTX 4060)

- [ ] Laptop **şarjda**, Windows güç modu **En iyi performans**. Pilde GPU kısılır ve hız bonusu gider.
- [ ] NVIDIA Denetim Masası → 3D Ayarları → `backend\.venv\Scripts\python.exe` için **Yüksek performanslı NVIDIA işlemci**.
- [ ] OneDrive eşitlemesi **duraklatıldı** (24 saat).
- [ ] Bildirimler kapalı: Windows "Rahatsız etmeyin", Teams, WhatsApp Web.
- [ ] `backend\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` → `True`.
- [ ] `assets/flame/uv.npz` var (`python -m backend.uv` ile üretilir).
- [ ] OBS: sahnede **tüm ekran** ve **saat**. Görev çubuğundaki saat görünüyorsa yeter; değilse OBS'e "Metin (saat)" kaynağı eklenir.
  - Çıktı ayarı: MKV, 1080p, 30 fps, yaklaşık 6000 kbps. 30 dakika ≈ 1,4 GB olur; dosya başına 2 GB sınırının altında kalır.
  - Kayıt bitince OBS → Dosya → "Kayıtları dönüştür (remux)" ile MP4 yapılır.
- [ ] Tarayıcı: Chrome, **tek sekme**, yakınlaştırma %100. İndirme klasörü boş, "her dosyada nereye kaydedileceğini sor" **kapalı**.
- [ ] 1 tam prova: `data/test-biz/eren` ile ekran kaydı açıkken baştan sona (aşağıdaki C bölümü). Süre: ____ sn.

## B. 12:20–12:30 son kontrol

```powershell
cd "C:\Users\Salih\OneDrive\Belgeler\GitHub\-3D-Nose-Simulation-from-Photo"
git status                       # temiz olmalı
git pull
cd frontend; npm run build; cd ..
backend\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 0.0.0.0 --port 8000
```

- [ ] Sunucu açılınca ekip fotoğraflarıyla **ısınma** yapar. Tarayıcıda `http://localhost:8000` açılır.
- [ ] Yükleme ekranının üstünde **yeşil "✓ Sistem hazır"** görünmeden başlanmaz.
  - **Kırmızı "SAHTE PIPELINE"** görünürse **DUR**: model dosyaları eksik ya da `NOSE_MOCK=1` açık kalmış. Gerçek model üretilmiyor demektir.
- [ ] **12:30 kod dondurma:**
  ```powershell
  git tag v1.0; git push --tags
  ```
  Bundan sonra koda dokunulmaz. Sunucu kapanırsa aynı komutla yeniden açılır ve "Sistem hazır" beklenir.

## C. 12:30 veri gelince (kişi başına en fazla 10 dakika)

1. Gizli test verisini `data/gizli/kisi1`, `kisi2`, `kisi3` klasörlerine kopyala. `data/` git'e girmez (KVKK).
2. **OBS kaydını başlat.** Saat görünüyor mu kontrol et.
3. **Kişi 1:**
   1. "📂 Toplu seç" ile kişinin bütün dosyalarını seç (fotoğraflar ve video).
      Adından alanı anlaşılamayan dosyalar sarı kutuda listelenir; onları ilgili alana sürükle.
   2. **Alanları gözle kontrol et:** Ön, Sağ 45°, Sol 45° doğru mu? Profil ve video eklendi mi? Video +5 puan getirir.
   3. "3D modeli oluştur". Süre bu andan sayılır. Ekrandaki sayaç ve adımlar kayıtta görünür.
   4. Model açılınca sağ üstteki **"Model … sn'de hazır"** rozetini kayıtta 2 saniye göster.
   5. Dışa aktar: önek kutusuna `kisi1` yaz → **Modeli indir (GLB)** → **Değişiklikleri indir (JSON)**.
      Düzenleme yapılmadıysa JSON boş değişiklik listesiyle iner; bu beklenen bir durum.
   6. İsteğe bağlı: bir şablon uygula (ör. "Doğal küçültme") → JSON'u ve **Pafta indir (PNG)** dosyasını tekrar indir.
4. **Kişi 2 ve Kişi 3:** sağ üstteki "Yeni model" ile aynı adımlar; önek `kisi2`, `kisi3`. Her biri +5 puan.
5. **12:58'de** OBS kaydını durdur.

### Bir şey ters giderse

| Belirti | Ne yapılır |
|---|---|
| Fotoğraf alanının altında kırmızı uyarı | Dosya türü ya da boyut sorunu: doğru dosyayı tekrar bırak |
| İlerleme ekranında sarı uyarılar | Okunur, iş devam eder; uyarılar modeli durdurmaz |
| "Model üretilemedi: …" | 1) Video ve profilleri kaldırıp sadece 3 zorunlu fotoğrafla tekrar dene. 2) Muhammet: komut satırından `backend\.venv\Scripts\python.exe -m backend.cli data/gizli/kisi1` |
| Sayfa donar | F5. Adres çubuğundaki `?job=…` biten işi yeniden açar, iş kaybolmaz |
| Sunucu çöker | Terminalde ↑ + Enter ile yeniden başlat, "Sistem hazır" bekle (~__ sn) |
| Kişi 1 için 7. dakika geçti | Kişi 2 ve 3'ü bırak, yalnız Kişi 1'e odaklan |

## D. 13:00 teslim (hackathon.prosicht.com, 6 karakterlik takım kodu)

- [ ] Ekran kaydı (MP4)
- [ ] Modeller: `kisi1_model.glb`, `kisi1_degisiklikler.json` (ve kişi 2 ile 3 için aynısı)
- [ ] Sunum (PDF ya da PPTX, 5–7 slayt) ve proje raporu
- [ ] Repo linki README'de; repo jüriye açık ya da jüriye erişim verilmiş

Panel kapanınca dosya eklenemez ve silinemez. Yüklemeyi **12:55'te başlat**, ekran kaydını en son ekle.

## E. Etkinlik sonunda (KVKK)

Gizli test verisi ve ondan üretilenler silinir:
- `data/gizli/`
- `out/jobs/`
- indirilen `kisi*` dosyaları
- OBS kaydının yerel kopyası (yüklendikten sonra)
