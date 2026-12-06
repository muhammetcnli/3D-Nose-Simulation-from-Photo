"""Ön işleme: görüntü açma, odak, MediaPipe landmark + segmentasyon, maskeler, kalite uyarıları.

    python -m backend.preprocess data/test-biz/eren      # out/<kisi>/views + out/debug/preprocess_<kisi>_<view>.jpg

Çıktı (görüş başına ViewData):
- image (H, W, 3) RGB uint8, uzun kenar 1600 px, EXIF'e göre döndürülmüş
- K (3, 3): f EXIF'ten (docs 3.2), cx, cy görüntü merkezi
- landmarks (478, 3) piksel (x, y) + MediaPipe göreli z (piksel ölçeğinde); güvenilmezse None
- R_init (3, 3): model → kamera (OpenCV) dönüşümünün başlangıç tahmini, yaw / pitch (derece)
- person_mask, face_mask (yüz derisi ∪ burun), nose_mask, head_mask: uint8 0/255
- seg (H, W) uint8 sınıf haritası: 0 arka plan, 1 saç, 2 vücut derisi (boyun), 3 yüz derisi (kulak ve sakal
  dahil), 4 kıyafet, 5 diğer. Kişi maskesi dışı 0. Dokuda bölge kuralları için (kafa derisi ← saç, boyun ← vücut)
  burun maskesi: ön/45°'de MediaPipe mesh üçgenlerinden, profilde nasion-subnasale arası profil bölgesi
- profile (H,): ±90° görüşlerde satır başına yüzün en dış x'i (burunun baktığı yön), yoksa NaN
- profile_points: ±90° görüşlerde profil eğrisinden pronasale, nasion, glabella, subnasale, labrale_sup (x, y)
  (MediaPipe tam profilde yüz bulamaz; bu noktalar fit.py'de 90° kamerasını, nose.py'de burun satırlarını verir)
- warnings: kullanıcıya gidecek Türkçe uyarılar

Yaw işareti sözleşmeyle aynı: right45 ≈ +45 (baş kişinin sağına dönük, burun görüntünün solunda).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from backend.flame import ASSETS, REPO_ROOT, get_flame
from backend.imio import imread, imwrite  # noqa: F401  (cv2 ASCII dışı yolda sessizce yazmıyor)

try:  # HEIC (iPhone) desteği
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass

MAX_SIDE = 1600
# EXIF yoksa (WhatsApp vb. siler) odak: telefon ana kamerası ~26 mm eşdeğer → f = 26·√(W²+H²)/43.27 ≈ 0.75·max(W, H)
# (3:4). Eski 1.2·max ≈ 41 mm eşdeğerdi: f %60 fazla → kamera uzakta, perspektif zayıf, burun şekli bozuluyordu.
DEFAULT_F35_MM = 26.0
# 35 mm karşılığını (FocalLengthIn35mmFilm) yazmayan kameralar yalnız gerçek odağı (FocalLength, mm) yazar; eşdeğer için
# sensör boyutu gerekir. Sırayla: EXIF'teki odak düzlemi çözünürlüğü, bilinen model tablosu, küçük sensör varsayımı.
# Odak yanlışsa fit perspektifi yüz şekliyle telafi eder: Sony DSC-W1 (FEI yüz arşivi, 18.7 mm = ~90 mm eşdeğer) 26 mm
# varsayılınca yüz burun hizasında ~13 mm geniş, yanaklar ~8 mm öne şişkin çıkıyordu. Odak fit'te veriden de
# bulunamıyor (önseli gevşetince yerinden oynamıyor; sabit odak taramasında hata minimumu gerçek değerden ±%50 sapıyor).
CROP_FACTORS = {                  # (üretici, model) küçük harf → 35 mm eşdeğer / gerçek odak
    ("sony", "dsc-w1"): 38.0 / 7.9,   # kılavuz: f = 7.9–23.7 mm (35 mm'de 38–114 mm)
}
SMALL_SENSOR_CROP = 5.6           # bilinmeyen kamera: 1/2.3"–1/1.8" kompakt sensör (çarpan 4.8–6.0) varsayımı
F35_RANGE_MM = (12.0, 300.0)      # bunun dışındaki eşdeğer odak bozuk EXIF sayılır
VIEW_YAW = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
# İsteğe bağlı ek görüş: alttan (bazal), burun delikleri ve kanat tabanı görünür. Fit'e girmez; poz fit sonrası
# landmark'larla bulunur, nose.py burun deliği konturlarını oturtur, doku da bu fotoğraftan burun altını alır.
EXTRA_VIEWS = ("alt",)
VIEW_TR = {"front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°", "right90": "Sağ profil", "left90": "Sol profil",
           "alt": "Alt (burun altı)"}
ALT_PITCH_MAX = -20.0     # MediaPipe pitch'i (alttan çekimde ~ -40°); bundan büyükse burun altı görünmüyor
NOSTRIL_MIN_PX = 150      # 1600 px'lik görüntüde burun deliği blobu en az bu kadar piksel
REQUIRED = ("front", "right45", "left45")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")

# Eşikler (data/test-biz üzerinde ayarlandı, bkz. __main__ çıktısı)
SHARPNESS_MIN = 25.0      # yüz bölgesinde Laplacian varyansı (yüz genişliği 300 px'e ölçeklenerek)
FACE_MIN_FRAC = 0.18      # yüz yüksekliği / görüntü yüksekliği
EXPR_MAX = 0.4            # mouthSmile*, jawOpen
YAW_TOL_FRONT = 20.0
YAW_MIN_45, YAW_MAX_45 = 15.0, 70.0
# Red (reject_reason): fotoğraf belirgin biçimde başka alanın ya da yüz / kişi yok. Yükleme ön kontrolü dosyayı
# reddeder, pipeline durur (zorunlu görüş) ya da görüşü atar (isteğe bağlı). Eşikler ekip ve arşiv setlerinde:
# ön alanında bundan dönük yüz: 45° fotoğrafı (ekip + arşiv setleri: ön ≤ 3°, gerçek 45° 17-47°). Bundan aşağı
# eğik yüz: alttan fotoğrafı (ön -13…+8°, alttan -38…-45°)
REJECT_FRONT_YAW, REJECT_FRONT_PITCH = 13.0, -25.0
# 90° alanında önden fotoğraf: yüz derisi ağırlık merkezinin baş merkezine uzaklığı / baş genişliği (face_turn) önden
# ≤ 0.015, 45° 0.027-0.086, profil 0.146-0.201. MediaPipe gerçek profilde bazen saçma yüz bulur (yaw -22°), yarı
# profiller (FEI "90°", yaw 36-56°) pipeline'da desteklenir: ikisi de reddedilmesin diye iki koşul birlikte aranır.
REJECT_PROFILE_TURN, REJECT_PROFILE_YAW = 0.035, 20.0
# ±90° görüşte MediaPipe landmark'ı kullanılmaz: görünmeyen yarım yüzü uydurur ve gerçek profilde yaw'ı ~50° okur.
# Eski kural (yaw ≥ 55° ise kullan) eşiğin tam sınırındaydı: aynı profil JPEG yeniden sıkıştırılınca landmark yoluna
# geçiyor, 90° kamera sınırı da uygulanmıyordu (Salih EXIF'siz: burun farkı 0.63 mm, siluet 1.6 mm; hep profil
# yolu: 0.21 mm, 0.41 mm). 90° görüş her zaman profil noktaları + nose.py profil kaybıyla oturur.

SEG_BG, SEG_HAIR, SEG_BODY, SEG_FACE, SEG_CLOTHES, SEG_OTHER = range(6)

# MediaPipe burun bölgesi: dış hat (simetrik çiftler, görsel olarak seçildi) + hattın içindeki noktalar
# (3 test kişisinin ön fotoğrafında aynı 66 nokta). Maske bu noktaların mesh üçgenlerinden doldurulur;
# dış bükey zarf 45°'de burunla yanak arasındaki çukuru da dolduruyordu.
MP_NOSE_OUTLINE = (168, 417, 351, 412, 399, 437, 420, 429, 279, 358, 294, 327, 326, 2,
                   97, 98, 64, 129, 49, 209, 198, 217, 174, 188, 122, 193)
MP_NOSE_INNER = (1, 3, 4, 5, 6, 19, 20, 44, 45, 48, 51, 59, 60, 75, 79, 94, 99, 115, 125, 131, 134, 141,
                 166, 195, 196, 197, 218, 219, 220, 235, 236, 237, 238, 239, 240, 241, 242, 248, 250, 274,
                 275, 278, 281, 289, 290, 305, 309, 328, 344, 354, 360, 363, 370, 392, 419, 438, 439, 440,
                 455, 456, 457, 458, 459, 460, 461, 462)
NOSE_DILATE_FRAC = 0.003     # burun maskesi genişletmesi (uzun kenarın oranı, 1600 px'te ~5 px)
HEAD_CROP_MARGIN = 1.3       # ikinci segmentasyon geçişi için baş kutusunun büyütülmesi

# Google'ın resmi MediaPipe modelleri (Apache 2.0), assets/flame/ altına (boyut: 3 758 596 ve 16 371 837 bayt)
MP_MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                            "float16/1/face_landmarker.task",
    "selfie_multiclass_256x256.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                                        "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}

# OpenGL (MediaPipe kamera) → OpenCV kamera
_GL2CV = np.diag([1.0, -1.0, -1.0])


def _num(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return x if np.isfinite(x) and x > 0 else None


def exif_focal(img: Image.Image) -> tuple[float | None, str, str]:
    """EXIF'ten 35 mm eşdeğer odak: (f35 mm ya da None, kaynak, kamera adı).

    kaynak: "f35" (FocalLengthIn35mmFilm), "sensor" (FocalLength + odak düzlemi çözünürlüğü), "model" (FocalLength +
    CROP_FACTORS), "guess" (FocalLength + SMALL_SENSOR_CROP), "none" (odak yok: EXIF silinmiş ya da eksik)."""
    try:
        ex = img.getexif()
        sub = ex.get_ifd(0x8769)
    except Exception:
        return None, "none", ""
    camera = " ".join(str(ex.get(t, "")).strip("\x00 ") for t in (271, 272)).strip()
    ok = lambda f: f is not None and F35_RANGE_MM[0] <= f <= F35_RANGE_MM[1]
    f35 = _num(sub.get(41989))
    if ok(f35):
        return f35, "f35", camera
    fmm = _num(sub.get(37386))
    if fmm is None:
        return None, "none", camera
    # odak düzlemi: piksel / birim (birim 2 inç, 3 cm, 4 mm); kayıttaki genişlik ExifImageWidth
    fpx, unit = _num(sub.get(41486)), {2: 25.4, 3: 10.0, 4: 1.0}.get(sub.get(41488, 2))
    w_rec, w, h = _num(sub.get(40962)), *img.size
    if fpx and unit and w_rec:
        # kayıt yatayken dosya dikey kaydedilmiş olabilir: uzun kenarlar eşlenir
        f_px = fmm * fpx / unit * max(w, h) / max(w_rec, _num(sub.get(40963)) or 0)
        f35 = f_px * 43.27 / float(np.hypot(w, h))
        if ok(f35):
            return f35, "sensor", camera
    crop = CROP_FACTORS.get((str(ex.get(271, "")).strip("\x00 ").lower(), str(ex.get(272, "")).strip("\x00 ").lower()))
    if crop and ok(fmm * crop):
        return fmm * crop, "model", camera
    if ok(fmm * SMALL_SENSOR_CROP):
        return fmm * SMALL_SENSOR_CROP, "guess", camera
    return None, "none", camera


def exif_f35(img: Image.Image) -> float | None:
    """EXIF'ten bulunan 35 mm eşdeğer odak (bkz. exif_focal), yoksa None."""
    return exif_focal(img)[0]


def focal_from_exif(img: Image.Image, w: int, h: int) -> float:
    """f = f35 · sqrt(W²+H²) / 43.27 (docs 3.2). EXIF'te odak yoksa f35 = DEFAULT_F35_MM (telefon ana kamerası,
    3:4'te ≈ 0.75 · max(W, H)). w, h: orijinal boyut."""
    return (exif_f35(img) or DEFAULT_F35_MM) * float(np.hypot(w, h)) / 43.27


def load_image(path: str | Path, max_side: int = MAX_SIDE) -> tuple[np.ndarray, float]:
    """RGB uint8 (EXIF'e göre döndürülmüş, uzun kenar ≤ max_side) ve piksel cinsinden f."""
    im = Image.open(path)
    w0, h0 = im.size
    f = focal_from_exif(im, w0, h0)
    im = ImageOps.exif_transpose(im).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        f *= s
    return np.asarray(im), f


def find_views(person_dir: str | Path) -> dict[str, Path]:
    """Klasördeki front / right45 / left45 / right90 / left90 (+ isteğe bağlı alt) dosyaları (uzantı serbest)."""
    person_dir = Path(person_dir)
    out = {}
    for name in (*VIEW_YAW, *EXTRA_VIEWS):
        for ext in IMAGE_EXTS:
            for cand in (person_dir / f"{name}{ext}", person_dir / f"{name}{ext.upper()}"):
                if cand.exists():
                    out[name] = cand
                    break
            if name in out:
                break
    return out


@dataclass
class ViewData:
    name: str
    image: np.ndarray
    K: np.ndarray
    landmarks: np.ndarray | None = None
    R_init: np.ndarray | None = None
    yaw: float | None = None
    pitch: float | None = None
    blendshapes: dict = field(default_factory=dict)
    person_mask: np.ndarray | None = None
    head_mask: np.ndarray | None = None
    face_mask: np.ndarray | None = None
    nose_mask: np.ndarray | None = None
    seg: np.ndarray | None = None                        # sınıf haritası (SEG_*), kişi dışı SEG_BG; dokuda bölge kuralları için
    profile: np.ndarray | None = None
    profile_points: dict = field(default_factory=dict)   # ±90°: pronasale, glabella, nasion, subnasale, labrale_sup (x, y)
    facing_left: bool | None = None                      # ±90°: burun görüntünün solunda mı
    sharpness: float | None = None
    face_frac: float | None = None
    warnings: list = field(default_factory=list)
    source: str = ""
    focal_exif: bool = True                              # odak EXIF'ten güvenilir biçimde bulundu mu (f35 / sensor / model)
    focal_src: str = "f35"                               # exif_focal kaynağı: f35, sensor, model, guess, none
    camera: str = ""                                     # EXIF üretici + model
    nostril_mask: np.ndarray | None = None               # alt: burun delikleri (0 yok, 1 / 2 iki delik), bulunamazsa None
    kind: str = "photo"                                  # "photo" ya da "video" (videodan seçilen kare, bkz. video.py)
    weight: float = 1.0                                  # fit'te görüşün kayıp ağırlığı (video kareleri daha düşük)
    label: str = ""                                      # arayüz etiketi (video kareleri: "Video sağ 22°")
    mp_yaw: float | None = None                          # MediaPipe yaw'ı (±90° görüşlerde de; landmark'lar orada atılır)
    face_turn: float | None = None                       # ±90°: yüz derisinin başa göre kayması (REJECT_PROFILE_TURN)

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def lmk_ok(self) -> bool:
        return self.landmarks is not None


def reject_reason(vd: ViewData) -> tuple[str, str | None] | None:
    """Fotoğraf bu alana ait değilse (kısa neden, ait göründüğü alan ya da None), değilse None.

    Yalnız kesin durumlar: yüz / kişi yok, açı açıkça başka alanın. Bulanıklık, küçük yüz, ifade uyarı olarak kalır.
    Yükleme ön kontrolü (server /api/check_photo) ve Preprocessor.run aynı kuralı kullanır."""
    n = vd.name
    if n.endswith("90"):
        if vd.profile is None or not np.isfinite(vd.profile).any():
            return "Bu fotoğrafta kişi bulunamadı.", None
        if (vd.mp_yaw is not None and abs(vd.mp_yaw) < REJECT_PROFILE_YAW
                and vd.face_turn is not None and vd.face_turn < REJECT_PROFILE_TURN):
            return "Bu fotoğraf profil değil, yüz kameraya dönük.", "front"
        return None
    if not vd.lmk_ok:
        return "Bu fotoğrafta yüz bulunamadı.", None
    side = lambda y: "right45" if y > 0 else "left45"
    if n == "front" and abs(vd.yaw) > REJECT_FRONT_YAW:
        return f"Bu fotoğraf önden değil, baş yaklaşık {abs(vd.yaw):.0f}° dönük.", side(vd.yaw)
    if n == "front" and vd.pitch < REJECT_FRONT_PITCH:
        return "Bu fotoğraf alttan çekilmiş görünüyor, önden değil.", "alt"
    if n.endswith("45"):
        if abs(vd.yaw) < YAW_MIN_45:
            return "Baş dönük değil, bu fotoğraf önden çekilmiş görünüyor.", "front"
        if vd.yaw * (1 if n == "right45" else -1) < 0:
            return f"Bu fotoğraf {VIEW_TR[side(vd.yaw)]} gibi görünüyor.", side(vd.yaw)
    if n == "alt" and vd.pitch is not None and vd.pitch > ALT_PITCH_MAX:
        return ("Bu fotoğraf alttan çekilmemiş, burun delikleri görünmüyor.",
                "front" if abs(vd.yaw) <= REJECT_FRONT_YAW else None)
    return None


@dataclass
class PreprocessResult:
    views: dict            # name -> ViewData (etiketler gerekirse düzeltilmiş)
    warnings: list         # tüm kullanıcı uyarıları
    fatal: str | None = None   # boş değilse iş durmalı (ör. ön fotoğrafta yüz yok)


def _nostril_mask(img: np.ndarray, L: np.ndarray, nose_poly: np.ndarray) -> np.ndarray | None:
    """Alttan görüş: burun delikleri. MediaPipe burun bölgesinde (genişletilmiş) koyu bloblar (L kanalı, Otsu ve en
    koyu %25), orta hattın (burun ucu 1 → subnasale 2) iki yanında birer tane, subnasale'nin üstünde (bıyık elenir).
    0 / 1 / 2 etiketli maske; iki yan da bulunamazsa None."""
    H, W = img.shape[:2]
    s = max(H, W) / 1600.0
    k = int(round(41 * s)) | 1
    region = cv2.dilate(nose_poly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0]
    vals = lum[region > 0]
    if vals.size < 100:
        return None
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((lum < min(thr, np.percentile(vals, 25))) & (region > 0)).astype(np.uint8)
    o = max(3, int(round(5 * s)))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((o, o), np.uint8))
    n, lbl, st, cen = cv2.connectedComponentsWithStats(dark)
    a, b = L[1, :2], L[2, :2]
    ln = float(np.linalg.norm(b - a))
    if ln < 1:
        return None
    ax = (b - a) / ln
    nrm = np.array([-ax[1], ax[0]])
    amin, amax = NOSTRIL_MIN_PX * s * s, 0.25 * float((region > 0).sum())
    out = np.zeros((H, W), np.uint8)
    for lab, sgn in ((1, 1.0), (2, -1.0)):
        cand = [i for i in range(1, n) if np.sign((cen[i] - a) @ nrm) == sgn and (cen[i] - a) @ ax <= 0.8 * ln
                and amin <= st[i, cv2.CC_STAT_AREA] <= amax]
        if not cand:
            return None
        out[lbl == max(cand, key=lambda i: st[i, cv2.CC_STAT_AREA])] = lab
    return out


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(lab == k, 255, 0).astype(np.uint8)


def _nose_triangles(tessellation) -> np.ndarray:
    """MediaPipe mesh'inde 3 köşesi de burun bölgesinde olan üçgenler (kenar grafındaki 3'lü klikler)."""
    region = set(MP_NOSE_OUTLINE) | set(MP_NOSE_INNER)
    adj = {i: set() for i in region}
    for c in tessellation:
        if c.start in region and c.end in region:
            adj[c.start].add(c.end)
            adj[c.end].add(c.start)
    tris = {tuple(sorted((a, b, c))) for a in region for b in adj[a] for c in adj[a] & adj[b]}
    return np.array(sorted(tris), dtype=np.int64)


def _profile_points(prof: np.ndarray, face_skin: np.ndarray, facing_left: bool) -> dict:
    """Profil eğrisinden burun noktaları: pronasale (en dış), nasion (uç-alın kirişinin en derin noktası), glabella,
    subnasale (uç-dudak kirişinin en derin noktası), labrale_sup (üst dudağın en dışı)."""
    from scipy.ndimage import gaussian_filter1d

    rows = np.flatnonzero(face_skin.any(1))
    if len(rows) < 50:
        return {}
    top, bot = rows[0], rows[-1]
    hf = bot - top
    o = -prof if facing_left else prof.copy()            # dışarı doğru koordinat (büyük = burun yönü)
    ys = np.arange(len(o))
    ok = ~np.isnan(o)
    if ok.sum() < 50:
        return {}
    o = np.interp(ys, ys[ok], o[ok])
    o = gaussian_filter1d(o, sigma=max(1.5, 0.004 * hf))

    def arg(fn, a, b):
        a, b = int(max(a, top)), int(min(b, bot))
        if b - a < 3:
            return None
        return a + int(fn(o[a:b]))

    tip = arg(np.argmax, top + 0.15 * hf, top + 0.75 * hf)   # alt kısım (çene/sakal) hariç
    if tip is None:
        return {}

    def concave(a, b):
        """a-b kirişinin en çok içeride kalan noktası (kirişe göre en derin çukur)."""
        a, b = int(a), int(b)
        if b - a < 3:
            return None
        y = np.arange(a, b + 1)
        chord = o[a] + (o[b] - o[a]) * (y - a) / (b - a)
        return a + int(np.argmax(chord - o[a:b + 1]))

    # nasion: uç ile alnı birleştiren kirişin en derin noktası (alın eğimi ve kaş çıkıntısından bağımsız)
    forehead = int(max(top, tip - 0.50 * hf))
    nasion = concave(forehead, tip)
    # glabella: modeldeki tanım (tools.find_refs_template) nasion'un 5–30 mm üstünde en önde nokta. Metrik ölçek yok;
    # nasion → uç dikey mesafesi (~40 mm) ölçü alınır. Eskiden alın yarısına kadar aranıyordu: baş hafif öne eğikse
    # alnın tepesi en önde kalıyor, glabella saç çizgisine düşüyordu (arşiv fotoğraflarında profil hatası 2-3 kat).
    d = tip - nasion if nasion is not None else 0
    g0 = int(max(top, nasion - 0.75 * d)) if d > 3 else 0
    glabella = arg(np.argmax, g0, nasion - 0.12 * d + 1) if d > 3 else None
    if glabella is not None and glabella <= g0 + 1:
        glabella = None     # pencerenin tepesinde: alın düz ve öne eğik, gerçek bir çıkıntı yok (fit onsuz da oturur)
    # burnun hemen altı hâlâ dudaktan önde olduğu için sıra: uç altındaki çukur → onun altındaki ilk
    # çıkıntı (üst dudak, labrale_sup) → uç ile dudak kirişinin en derin noktası (subnasale)
    dip = arg(np.argmin, tip + 0.02 * hf, tip + 0.15 * hf)
    lab = arg(np.argmax, dip, dip + 0.12 * hf) if dip is not None else None
    sub = concave(tip, lab) if lab is not None else None
    pts = {"pronasale": tip, "glabella": glabella, "nasion": nasion, "subnasale": sub, "labrale_sup": lab}
    return {k: (float(prof[y]) if not np.isnan(prof[y]) else float(-o[y] if facing_left else o[y]), float(y))
            for k, y in pts.items() if y is not None}


def _fill_profile_nose(mask: np.ndarray, prof: np.ndarray, pp: dict) -> None:
    """Profilde burun bölgesi: nasion-subnasale arası profil eğrisi ile iki noktayı birleştiren kirişin arası."""
    y0, y1 = int(pp["nasion"][1]), int(pp["subnasale"][1])
    ys = np.arange(y0, y1 + 1)
    xs = prof[ys]
    keep = ~np.isnan(xs)
    curve = np.stack([xs[keep], ys[keep]], 1)
    if len(curve) < 3:
        return
    cv2.fillPoly(mask, [np.round(curve).astype(np.int32)], 255)   # kiriş: son noktadan ilke kapanış


class Preprocessor:
    """MediaPipe modellerini bir kez yükler (sunucu açılışında)."""

    def __init__(self, assets_dir: str | Path = ASSETS):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        assets_dir = Path(assets_dir)
        self._mp = mp
        missing = [f"{n}  ←  {u}" for n, u in MP_MODEL_URLS.items() if not (assets_dir / n).exists()]
        if missing:
            raise FileNotFoundError(f"MediaPipe modeli eksik, {assets_dir} altına indirin:\n  " + "\n  ".join(missing))
        # Dosya yolu yerine bayt: Windows'ta ASCII dışı yol (ör. "Canlı") MediaPipe'ı bozabiliyor.
        lm_buf = (assets_dir / "face_landmarker.task").read_bytes()
        sg_buf = (assets_dir / "selfie_multiclass_256x256.tflite").read_bytes()
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=lm_buf), num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=sg_buf),
            output_category_mask=True, output_confidence_masks=False))
        fl = get_flame()
        self.nose_tris = _nose_triangles(vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION)
        self.mp_embedded = fl.lmk_mp_index
        self.mp_embedded_nose = fl.lmk_mp_index[fl.lmk_is_nose]

    # --------------------------------------------------------------- tek görüş
    def process_view(self, name: str, path: str | Path, f_rel: float | None = None) -> ViewData:
        """f_rel: videodan çıkarılmış kare (EXIF yok): odak = f_rel · uzun kenar (bkz. video.VIDEO_F_REL)."""
        img, f = load_image(path)
        if f_rel is not None:
            return self.process_array(name, img, f_rel * max(img.shape[:2]), source=str(path),
                                      focal_src="video", focal_exif=False)
        H, W = img.shape[:2]
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)
        vd = ViewData(name=name, image=img, K=K, source=str(path))
        with Image.open(path) as im:
            _, vd.focal_src, vd.camera = exif_focal(im)
            vd.focal_exif = vd.focal_src in ("f35", "sensor", "model")
        self._process(vd)
        return vd

    def process_array(self, name: str, img: np.ndarray, f: float, **fields) -> ViewData:
        """Dosyası olmayan görüntü (video karesi): RGB uint8, uzun kenar ≤ MAX_SIDE, f piksel. fields: ViewData alanları."""
        H, W = img.shape[:2]
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)
        vd = ViewData(name=name, image=np.ascontiguousarray(img), K=K, **fields)
        self._process(vd)
        return vd

    def _process(self, vd: ViewData) -> None:
        name, img = vd.name, vd.image
        H, W = img.shape[:2]
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))

        # video karesi (video.py) yalnız landmark için fit'e girer: segmentasyon (iki geçiş, ~0.3 sn) atlanır, maskeler
        # landmark zarfından (doku, profil, kulak ve saç adımları video karelerini kullanmaz)
        light = vd.kind == "video"
        if not light:
            person, head, face_skin, vd.seg = self.masks(img)
            vd.person_mask, vd.head_mask = person, head

        # landmark
        res = self.landmarker.detect(mp_img)
        if res.face_landmarks:
            pts = res.face_landmarks[0]
            L = np.array([(p.x * W, p.y * H, p.z * W) for p in pts], dtype=np.float64)
            M = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            Rmp = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)   # olası ölçeği at
            yaw = float(np.degrees(np.arctan2(Rmp[2, 0], Rmp[0, 0])))
            pitch = float(np.degrees(np.arcsin(np.clip(-Rmp[1, 2], -1, 1))))
            vd.mp_yaw = yaw
            reliable = not name.endswith("90")
            if reliable:
                vd.landmarks = L
                vd.R_init = _GL2CV @ Rmp
                vd.yaw, vd.pitch = yaw, pitch
                vd.blendshapes = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}

        if light:
            face_skin = np.zeros((H, W), np.uint8)
            if vd.lmk_ok:
                cv2.fillConvexPoly(face_skin, cv2.convexHull(np.round(vd.landmarks[:, :2]).astype(np.int32)), 255)
            person = head = face_skin
            vd.person_mask, vd.head_mask = person, head

        # burun maskesi (landmark varsa) ve yüz maskesi
        nose = np.zeros((H, W), np.uint8)
        if vd.lmk_ok:
            pts = vd.landmarks[:, :2]
            cv2.fillPoly(nose, [np.round(pts[t]).astype(np.int32) for t in self.nose_tris], 255)

        # alttan: burun delikleri (yeterince aşağıdan çekilmişse)
        if name in EXTRA_VIEWS and vd.lmk_ok and vd.pitch is not None and vd.pitch <= ALT_PITCH_MAX:
            vd.nostril_mask = _nostril_mask(img, vd.landmarks, nose)

        # profil (±90°): satır başına kişi maskesinin burun yönündeki en dış x'i + burun noktaları
        if name.endswith("90") and head.any():
            if face_skin.any():
                xs = np.nonzero(head)[1]
                vd.face_turn = float(abs(np.nonzero(face_skin)[1].mean() - xs.mean()) / max(1, xs.max() - xs.min()))
            vd.facing_left = self._facing_left(name, face_skin, head)
            vd.profile = self._profile(person, head, vd.facing_left)
            vd.profile_points = _profile_points(vd.profile, face_skin, vd.facing_left)
            if not vd.lmk_ok and {"nasion", "subnasale"} <= vd.profile_points.keys():
                _fill_profile_nose(nose, vd.profile, vd.profile_points)

        if nose.any():
            r = max(2, int(NOSE_DILATE_FRAC * max(H, W)))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            nose = cv2.dilate(nose, k)
        vd.nose_mask = nose
        vd.face_mask = np.maximum(face_skin, nose)

        self._quality(vd, face_skin)

    def masks(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Kişi, baş (saç ∪ yüz), yüz derisi maskeleri (uint8 0/255) ve kişi dışı arka plan sayılan sınıf haritası.

        Segmentasyon önce tüm görüntüde, sonra baş bölgesi kırpılıp tekrar (model 256x256 çalışır; kırpınca etkin
        çözünürlük 2-4 kat artar, profil kenarı ~2 mm yerine ~0.5-1 mm hassasiyete iner)."""
        cat = self._segment(img)
        cat = self._refine_head(img, cat)
        person = _largest_component(np.where(cat != SEG_BG, 255, 0).astype(np.uint8))
        head = np.where(np.isin(cat, (SEG_HAIR, SEG_FACE)) & (person > 0), 255, 0).astype(np.uint8)
        head = _largest_component(head) if head.any() else head
        face_skin = np.where((cat == SEG_FACE) & (person > 0), 255, 0).astype(np.uint8)
        seg = np.where(person > 0, cat, SEG_BG).astype(np.uint8)   # arkadaki başka kişiler atılır
        return person, head, face_skin, seg

    def _segment(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
        return self.segmenter.segment(mp_img).category_mask.numpy_view().reshape(h, w).copy()

    def _refine_head(self, img: np.ndarray, cat: np.ndarray) -> np.ndarray:
        """Baş kutusunu kare kırpıp yeniden segmente eder, sonucu yerine yapıştırır."""
        head = np.isin(cat, (SEG_HAIR, SEG_FACE)).astype(np.uint8) * 255
        if not head.any():
            return cat
        ys, xs = np.nonzero(_largest_component(head))
        H, W = cat.shape
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = HEAD_CROP_MARGIN * max(xs.max() - xs.min(), ys.max() - ys.min()) / 2
        x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
        if (x1 - x0) * (y1 - y0) > 0.8 * H * W:      # baş zaten kadrajı dolduruyorsa kazanç yok
            return cat
        cat[y0:y1, x0:x1] = self._segment(img[y0:y1, x0:x1])
        return cat

    @staticmethod
    def _facing_left(name: str, face_skin: np.ndarray, head: np.ndarray) -> bool:
        """Profilde burun görüntünün soluna mı bakıyor? Yüz derisi saça göre hangi taraftaysa o."""
        ys, xs = np.nonzero(face_skin)
        yh, xh = np.nonzero(head)
        if len(xs) > 100 and len(xh) > 100:
            return bool(xs.mean() < xh.mean())
        return name == "right90"   # right = burun görüntünün solunda

    @staticmethod
    def _profile(person: np.ndarray, head: np.ndarray, facing_left: bool) -> np.ndarray:
        H, W = person.shape
        prof = np.full(H, np.nan)
        rows = np.flatnonzero(head.any(1))
        if len(rows) == 0:
            return prof
        for y in range(rows[0], rows[-1] + 1):
            xs = np.flatnonzero(person[y])
            if len(xs):
                prof[y] = xs[0] if facing_left else xs[-1]
        return prof

    def _quality(self, vd: ViewData, face_skin: np.ndarray) -> None:
        H, W = vd.image.shape[:2]
        tr = VIEW_TR.get(vd.name, vd.name)
        is90 = vd.name.endswith("90")
        if vd.lmk_ok:
            x0, y0 = vd.landmarks[:, :2].min(0)
            x1, y1 = vd.landmarks[:, :2].max(0)
        elif vd.head_mask is not None and vd.head_mask.any():
            ys, xs = np.nonzero(vd.head_mask)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        else:
            vd.warnings.append(f"{tr} fotoğrafta yüz bulunamadı.")
            return
        if not vd.lmk_ok and not is90:
            vd.warnings.append(f"{tr} fotoğrafta yüz bulunamadı.")

        # keskinlik: yüz kutusu 300 px genişliğe küçültülüp Laplacian varyansı. Küçük yüz büyütülmez: büyütme kenarları
        # yumuşatıp varyansı düşürüyordu (640x480 arşiv fotoğraflarında ~210 px yüz, net olduğu halde "bulanık" uyarısı).
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1) + 1), min(H, int(y1) + 1)
        crop = cv2.cvtColor(vd.image[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        if crop.size:
            s = 300.0 / max(1, crop.shape[1])
            if s < 1:
                crop = cv2.resize(crop, (300, max(1, round(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
            vd.sharpness = float(cv2.Laplacian(crop, cv2.CV_64F).var())
            if vd.sharpness < SHARPNESS_MIN:
                vd.warnings.append(f"{tr} fotoğraf bulanık görünüyor, daha net bir fotoğraf önerilir.")
        vd.face_frac = float((y1 - y0) / H)
        if vd.face_frac < FACE_MIN_FRAC:
            vd.warnings.append(f"{tr} fotoğrafta yüz çok küçük, telefonu biraz daha yaklaştırın.")

        if not vd.lmk_ok:
            return
        bs = vd.blendshapes
        if not is90:
            if max(bs.get("mouthSmileLeft", 0), bs.get("mouthSmileRight", 0)) > EXPR_MAX:
                vd.warnings.append(f"{tr} fotoğrafta gülümseme algılandı, nötr ifade önerilir.")
            if bs.get("jawOpen", 0) > EXPR_MAX:
                vd.warnings.append(f"{tr} fotoğrafta ağız açık görünüyor, nötr ifade önerilir.")
        if vd.name == "alt" and vd.pitch > ALT_PITCH_MAX:
            vd.warnings.append("Alttan fotoğraf yeterince aşağıdan çekilmemiş (burun delikleri görünmüyor); "
                               "burun altı için kullanılmadı.")
        elif vd.name == "alt" and vd.nostril_mask is None:
            vd.warnings.append("Alttan fotoğrafta burun delikleri seçilemedi; yalnız doku için kullanıldı.")
        if vd.name == "front" and abs(vd.yaw) > YAW_TOL_FRONT:
            vd.warnings.append(f"Ön fotoğrafta baş düz karşıya bakmıyor (yaklaşık {vd.yaw:+.0f}°).")
        if vd.name.endswith("45"):
            a = abs(vd.yaw)
            if a < YAW_MIN_45:
                vd.warnings.append(f"{tr} fotoğrafta baş yeterince dönük değil (yaklaşık {a:.0f}°, beklenen 45°).")
            elif a > YAW_MAX_45:
                vd.warnings.append(f"{tr} fotoğrafta baş fazla dönük (yaklaşık {a:.0f}°, beklenen 45°).")

    # ------------------------------------------------------------ tüm görüşler
    def run(self, images: dict[str, str | Path], video_f_rel: float | None = None) -> PreprocessResult:
        """video_f_rel: görüntüler videodan çıkarılmış kareler (video.extract_views). Odak bu oranla alınır; görüş
        başına "… fotoğrafta" uyarıları yazılmaz (kareler zaten açı, netlik ve ifadeye göre seçildi, video.py kendi
        uyarılarını verir)."""
        views = {n: self.process_view(n, p, f_rel=video_f_rel)
                 for n, p in images.items() if n in VIEW_YAW or n in EXTRA_VIEWS}
        if video_f_rel is not None:
            for v in views.values():
                v.warnings = []
        warnings: list[str] = []
        _fix_labels(views, warnings)
        main = {n: v for n, v in views.items() if n not in EXTRA_VIEWS}   # alttan: odak ortak ölçekle, uyarı gereksiz
        where = lambda ns: "Fotoğraflarda" if len(ns) == len(main) else ", ".join(ns) + " fotoğrafında"
        no_exif = [VIEW_TR[n] for n, v in main.items() if v.focal_src == "none"]
        if no_exif:
            warnings.append(where(no_exif) + f" odak bilgisi (EXIF) yok, ör. WhatsApp'tan geçmiş; telefon ana kamerası "
                            f"({DEFAULT_F35_MM:.0f} mm) varsayıldı. En iyi sonuç için orijinal fotoğrafları yükleyin.")
        guessed = [n for n, v in main.items() if v.focal_src == "guess"]
        if guessed:
            v0 = main[guessed[0]]
            warnings.append(where([VIEW_TR[n] for n in guessed]) + f" kamera ({v0.camera or 'bilinmiyor'}) 35 mm karşılığını "
                            f"yazmıyor; odak küçük sensörlü kompakt kamera varsayımıyla ~{v0.f * 43.27 / np.hypot(*v0.image.shape[:2]):.0f} mm "
                            "alındı, yüz genişliği birkaç mm sapabilir.")
        for v in views.values():
            warnings.extend(v.warnings)
        # uygunsuz fotoğraf (yükleme ön kontrolüyle aynı kural): zorunluysa iş durur, isteğe bağlıysa kullanılmaz.
        # Videodan seçilen kareler zaten açıya göre seçildi (ve MediaPipe gerçek profilde saçma yüz bulabiliyor).
        rejected = []
        if video_f_rel is None:
            for n in list(views):
                why = reject_reason(views[n])
                if why is None:
                    continue
                if n in REQUIRED:
                    rejected.append(f"{VIEW_TR[n]}: {why[0]}")
                else:
                    warnings.append(f"{VIEW_TR[n]} fotoğrafı kullanılmadı: {why[0]}")
                    del views[n]
        fatal = None
        missing = [VIEW_TR[n] for n in REQUIRED if n not in views]
        if missing:
            fatal = "Eksik fotoğraf: " + ", ".join(missing) + "."
        elif not views["front"].lmk_ok:
            fatal = "Ön fotoğrafta yüz bulunamadı. Yüzün kadrajın büyük bölümünü kapladığı, iyi ışıklı bir fotoğraf yükleyin."
        elif rejected:
            fatal = "Uygun olmayan fotoğraf. " + " ".join(rejected)
        return PreprocessResult(views=views, warnings=warnings, fatal=fatal)


def _swap(views: dict, a: str, b: str) -> None:
    va, vb = views.pop(a, None), views.pop(b, None)
    if va is not None:
        va.name = b
        views[b] = va
    if vb is not None:
        vb.name = a
        views[a] = vb


def _fix_labels(views: dict, warnings: list) -> None:
    """Etiket ters girilmişse yaw tahminine güven (docs 3.3)."""
    r, l = views.get("right45"), views.get("left45")
    flipped = lambda v, sign: v is not None and v.yaw is not None and v.yaw * sign < -YAW_MIN_45
    fr, fl = flipped(r, +1), flipped(l, -1)
    if fr and (fl or l is None):
        _swap(views, "right45", "left45")
        warnings.append("Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyor, otomatik düzeltildi.")
    elif fl and r is None:
        _swap(views, "right45", "left45")
        warnings.append("Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyor, otomatik düzeltildi.")
    elif fr or fl:
        warnings.append("Sağ 45° ve sol 45° fotoğraflar aynı yöne bakıyor; biri yanlış çekilmiş olabilir.")

    # profiller: burun görüntünün solundaysa right90
    for n in ("right90", "left90"):
        v = views.get(n)
        if v is None or v.profile is None:
            continue
        fl_ = Preprocessor._facing_left(n, v.face_mask, v.head_mask)
        expect_left = n == "right90"
        if fl_ != expect_left:
            other = "left90" if n == "right90" else "right90"
            ov = views.get(other)
            if ov is None or Preprocessor._facing_left(other, ov.face_mask, ov.head_mask) != (other == "right90"):
                _swap(views, n, other)
                warnings.append("Sağ ve sol profil fotoğrafları yer değiştirmiş görünüyor, otomatik düzeltildi.")
            break


@lru_cache(maxsize=1)
def get_preprocessor() -> Preprocessor:
    return Preprocessor()


# ------------------------------------------------------------------- çıktılar
def save_views(result: PreprocessResult, out_dir: str | Path) -> dict[str, dict[str, str]]:
    """out_dir/views/<ad>.png, <ad>_mask.png (yüz derisi ∪ burun), <ad>_person.png, <ad>_seg.png (sınıf haritası,
    değerler SEG_*). Repo köküne göreli yollar."""
    vdir = Path(out_dir) / "views"
    vdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for n, v in result.views.items():
        p = {"image": vdir / f"{n}.png", "mask": vdir / f"{n}_mask.png", "person": vdir / f"{n}_person.png"}
        imwrite(p["image"], cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR))
        imwrite(p["mask"], v.face_mask)
        imwrite(p["person"], v.person_mask)
        if v.seg is not None:
            p["seg"] = vdir / f"{n}_seg.png"
            imwrite(p["seg"], v.seg)
        if v.nostril_mask is not None:                   # alttan: burun delikleri (0 / 1 / 2), doku okur
            p["nostril"] = vdir / f"{n}_nostril.png"
            imwrite(p["nostril"], v.nostril_mask)
        paths[n] = {k: _rel(x) for k, x in p.items()}
    return paths


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


_ASCII = str.maketrans("şŞğĞıİöÖüÜçÇ°", "sSgGiIoOuUcCd")


def debug_image(v: ViewData, embedded: np.ndarray, embedded_nose: np.ndarray) -> np.ndarray:
    """Landmark'lar (gri: tümü, camgöbeği: fit'te kullanılan 105, kırmızı: burun), maskeler, profil, yaw."""
    img = cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR).copy()
    over = img.copy()
    over[v.face_mask > 0] = (0, 200, 0)
    img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
    cs, _ = cv2.findContours(v.person_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (0, 220, 255), 2)
    cs, _ = cv2.findContours(v.nose_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (0, 0, 255), 2)
    if v.lmk_ok:
        for x, y, _ in v.landmarks:
            cv2.circle(img, (int(x), int(y)), 1, (160, 160, 160), -1)
        for i in embedded:
            x, y = v.landmarks[i, :2]
            cv2.circle(img, (int(x), int(y)), 3, (255, 255, 0), -1)
        for i in embedded_nose:
            x, y = v.landmarks[i, :2]
            cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)
    if v.profile is not None:
        ys = np.flatnonzero(~np.isnan(v.profile))
        pts = np.stack([v.profile[ys], ys], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, (255, 0, 255), 2)
    for k, (x, y) in v.profile_points.items():
        cv2.circle(img, (int(x), int(y)), 7, (0, 0, 255), -1)
        cv2.putText(img, k, (int(x) + (12 if not v.facing_left else -12 - 11 * len(k)), int(y) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    lines = [f"{v.name}  f={v.f:.0f}px"]
    if v.yaw is not None:
        lines.append(f"yaw {v.yaw:+.1f}  pitch {v.pitch:+.1f}")
    else:
        lines.append("landmark yok" + (" (profil: silüet kullanilacak)" if v.name.endswith("90") else ""))
    if v.sharpness is not None:
        lines.append(f"keskinlik {v.sharpness:.0f}  yuz {100 * (v.face_frac or 0):.0f}%")
    lines += [f"! {w}" for w in v.warnings]
    for k, t in enumerate(lines):
        t = t.translate(_ASCII)
        y = 40 + 34 * k
        cv2.putText(img, t, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, t, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main(argv=None) -> int:
    import time
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("kullanım: python -m backend.preprocess data/test-biz/<kisi> [...]")
        return 2
    pre = get_preprocessor()
    dbg = REPO_ROOT / "out" / "debug"
    dbg.mkdir(parents=True, exist_ok=True)
    for d in argv:
        d = Path(d)
        t = time.perf_counter()
        res = pre.run(find_views(d))
        dt = time.perf_counter() - t
        save_views(res, REPO_ROOT / "out" / d.name)
        print(f"\n== {d.name}  ({dt:.2f} sn)" + (f"  FATAL: {res.fatal}" if res.fatal else ""))
        for n, v in res.views.items():
            yaw = f"{v.yaw:+6.1f}" if v.yaw is not None else "   -  "
            sh = f"{v.sharpness:6.0f}" if v.sharpness is not None else "   -  "
            print(f"  {n:8s} yaw {yaw}  keskinlik {sh}  yüz {100 * (v.face_frac or 0):3.0f}%  "
                  f"landmark {'var' if v.lmk_ok else 'yok'}  profil {'var' if v.profile is not None else '-'}")
            imwrite(dbg / f"preprocess_{d.name}_{n}.jpg", debug_image(v, pre.mp_embedded, pre.mp_embedded_nose))
        for w in res.warnings:
            print("  uyarı:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
