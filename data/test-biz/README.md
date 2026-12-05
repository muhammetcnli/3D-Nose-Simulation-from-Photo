# Takım test verisi

Her kişi kendi klasöründe: `front`, `right45`, `left45`, `right90`, `left90` (.jpg, 3024x4032) ve `video.mp4` (H.264, 2160x3840 dikey, 6-7 sn).

Açı adlandırması (rapordaki "baş sağa dönük" tanımı): `right` = kişi başını **kendi sağına** çevirmiş.
Arka kamerayla çekilen fotoğrafta burun görüntünün **soluna** bakar, kişinin sol yanağı görünür.
`left` bunun tersi. Kod açıyı yaw değerinden yine de doğrulamalı.

## Ek açılar (`<kişi>/ek/`)

Her kişi için 10 ek fotoğraf: farklı dönüş açıları ve eğimler, sağlamlık testi için. Pipeline yalnız ana dosya adlarını
(`front`, `right45` …) aradığı için bu klasör ana seti etkilemez.

- Ad: `<yön><açı>_<eğim>` → `right90_yukari` = başını kendi sağına ~90° çevirmiş, çene kalkık.
  `asagi` = baş öne eğik, `alt` = alttan çekim, `ust` = üstten çekim, `on` = önden, `arka` = 90°'den fazla dönük.
- **Uyarı:** Bu fotoğraflar WhatsApp'tan geçtiği için EXIF bilgisi yok (odak uzaklığı bilinmiyor) ve bir kısmı
  1200×1600'e küçültülmüş. EXIF'siz fotoğrafta pipeline odağı varsayar; bu set o varsayımı sınamak için de kullanılabilir.
