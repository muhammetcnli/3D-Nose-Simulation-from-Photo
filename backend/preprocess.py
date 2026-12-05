"""Ön işleme: görüntü açma, odak, MediaPipe landmark + segmentasyon, maskeler, kalite uyarıları.

    python -m backend.preprocess data/test-biz/eren      # out/<kisi>/views + out/debug/preprocess_<kisi>_<view>.jpg

Çıktı (görüş başına ViewData):
- image (H, W, 3) RGB uint8, uzun kenar 1600 px, EXIF'e göre döndürülmüş
- K (3, 3): f EXIF'ten (docs 3.2), cx, cy görüntü merkezi
- landmarks (478, 3) piksel (x, y) + MediaPipe göreli z (piksel ölçeğinde); güvenilmezse None
- R_init (3, 3): model → kamera (OpenCV) dönüşümünün başlangıç tahmini, yaw / pitch (derece)
- person_mask, face_mask (yüz derisi ∪ burun), nose_mask, head_mask: uint8 0/255
- profile (H,): ±90° görüşlerde satır başına yüzün en dış x'i (burunun baktığı yön), yoksa NaN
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

from backend.flame import ASSETS, MP_NOSE, REPO_ROOT, get_flame

try:  # HEIC (iPhone) desteği
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    pass

MAX_SIDE = 1600
VIEW_YAW = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
VIEW_TR = {"front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°", "right90": "Sağ profil", "left90": "Sol profil"}
REQUIRED = ("front", "right45", "left45")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".heic", ".heif")

# Eşikler (data/test-biz üzerinde ayarlandı, bkz. __main__ çıktısı)
SHARPNESS_MIN = 25.0      # yüz bölgesinde Laplacian varyansı (yüz genişliği 300 px'e ölçeklenerek)
FACE_MIN_FRAC = 0.18      # yüz yüksekliği / görüntü yüksekliği
EXPR_MAX = 0.4            # mouthSmile*, jawOpen
YAW_TOL_FRONT = 20.0
YAW_MIN_45, YAW_MAX_45 = 15.0, 70.0
YAW_MIN_RELIABLE_90 = 55.0  # 90° görüşte bundan küçük yaw bulunursa landmark'lar yanlış yüze aittir

SEG_BG, SEG_HAIR, SEG_BODY, SEG_FACE, SEG_CLOTHES, SEG_OTHER = range(6)

# OpenGL (MediaPipe kamera) → OpenCV kamera
_GL2CV = np.diag([1.0, -1.0, -1.0])


def imwrite(path: str | Path, img: np.ndarray, params=()) -> None:
    """cv2.imwrite yerine: Windows'ta ASCII dışı yollarda (ör. "Canlı") cv2.imwrite sessizce hiçbir şey yazmaz."""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img, list(params))
    if not ok:
        raise IOError(f"kodlanamadı: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """cv2.imread yerine (aynı sebep). BGR döner, okunamazsa hata verir."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if img is None:
        raise IOError(f"okunamadı: {path}")
    return img


def focal_from_exif(img: Image.Image, w: int, h: int) -> float:
    """f = f35 · sqrt(W²+H²) / 43.27 (docs 3.2). EXIF yoksa 1.2 · max(W, H). w, h: orijinal boyut."""
    try:
        f35 = img.getexif().get_ifd(0x8769).get(41989)
    except Exception:
        f35 = None
    if f35:
        return float(f35) * float(np.hypot(w, h)) / 43.27
    return 1.2 * max(w, h)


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
    """Klasördeki front / right45 / left45 / right90 / left90 dosyaları (uzantı serbest)."""
    person_dir = Path(person_dir)
    out = {}
    for name in VIEW_YAW:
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
    profile: np.ndarray | None = None
    sharpness: float | None = None
    face_frac: float | None = None
    warnings: list = field(default_factory=list)
    source: str = ""

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    @property
    def lmk_ok(self) -> bool:
        return self.landmarks is not None


@dataclass
class PreprocessResult:
    views: dict            # name -> ViewData (etiketler gerekirse düzeltilmiş)
    warnings: list         # tüm kullanıcı uyarıları
    fatal: str | None = None   # boş değilse iş durmalı (ör. ön fotoğrafta yüz yok)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(lab == k, 255, 0).astype(np.uint8)


class Preprocessor:
    """MediaPipe modellerini bir kez yükler (sunucu açılışında)."""

    def __init__(self, assets_dir: str | Path = ASSETS):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        assets_dir = Path(assets_dir)
        self._mp = mp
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
        self.mp_nose = np.array(MP_NOSE)
        self.mp_embedded = fl.lmk_mp_index
        self.mp_embedded_nose = fl.lmk_mp_index[fl.lmk_is_nose]

    # --------------------------------------------------------------- tek görüş
    def process_view(self, name: str, path: str | Path) -> ViewData:
        img, f = load_image(path)
        H, W = img.shape[:2]
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)
        vd = ViewData(name=name, image=img, K=K, source=str(path))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))

        # segmentasyon
        cat = self.segmenter.segment(mp_img).category_mask.numpy_view().reshape(H, W)
        person = _largest_component(np.where(cat != SEG_BG, 255, 0).astype(np.uint8))
        head = np.where(np.isin(cat, (SEG_HAIR, SEG_FACE)) & (person > 0), 255, 0).astype(np.uint8)
        head = _largest_component(head) if head.any() else head
        face_skin = np.where((cat == SEG_FACE) & (person > 0), 255, 0).astype(np.uint8)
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
            reliable = not (name.endswith("90") and abs(yaw) < YAW_MIN_RELIABLE_90)
            if reliable:
                vd.landmarks = L
                vd.R_init = _GL2CV @ Rmp
                vd.yaw, vd.pitch = yaw, pitch
                vd.blendshapes = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}

        # burun maskesi (landmark varsa) ve yüz maskesi
        nose = np.zeros((H, W), np.uint8)
        if vd.lmk_ok:
            hull = cv2.convexHull(vd.landmarks[self.mp_nose, :2].astype(np.float32)).astype(np.int32)
            cv2.fillConvexPoly(nose, hull, 255)
            r = max(3, int(0.01 * max(H, W)))
            nose = cv2.dilate(nose, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        vd.nose_mask = nose
        vd.face_mask = np.maximum(face_skin, nose)

        # profil eğrisi (±90°): baş satırlarında kişi maskesinin burun yönündeki en dış x'i
        if name.endswith("90") and head.any():
            vd.profile = self._profile(person, head, facing_left=self._facing_left(name, face_skin, head))

        self._quality(vd, face_skin)
        return vd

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

        # keskinlik: yüz kutusu 300 px genişliğe ölçeklenip Laplacian varyansı
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1) + 1), min(H, int(y1) + 1)
        crop = cv2.cvtColor(vd.image[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        if crop.size:
            s = 300.0 / max(1, crop.shape[1])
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
        if vd.name == "front" and abs(vd.yaw) > YAW_TOL_FRONT:
            vd.warnings.append(f"Ön fotoğrafta baş düz karşıya bakmıyor (yaklaşık {vd.yaw:+.0f}°).")
        if vd.name.endswith("45"):
            a = abs(vd.yaw)
            if a < YAW_MIN_45:
                vd.warnings.append(f"{tr} fotoğrafta baş yeterince dönük değil (yaklaşık {a:.0f}°, beklenen 45°).")
            elif a > YAW_MAX_45:
                vd.warnings.append(f"{tr} fotoğrafta baş fazla dönük (yaklaşık {a:.0f}°, beklenen 45°).")

    # ------------------------------------------------------------ tüm görüşler
    def run(self, images: dict[str, str | Path]) -> PreprocessResult:
        views = {n: self.process_view(n, p) for n, p in images.items() if n in VIEW_YAW}
        warnings: list[str] = []
        _fix_labels(views, warnings)
        for v in views.values():
            warnings.extend(v.warnings)
        fatal = None
        missing = [VIEW_TR[n] for n in REQUIRED if n not in views]
        if missing:
            fatal = "Eksik fotoğraf: " + ", ".join(missing) + "."
        elif not views["front"].lmk_ok:
            fatal = "Ön fotoğrafta yüz bulunamadı. Yüzün kadrajın büyük bölümünü kapladığı, iyi ışıklı bir fotoğraf yükleyin."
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
    """out_dir/views/<ad>.png, <ad>_mask.png (yüz derisi ∪ burun), <ad>_person.png. Repo köküne göreli yollar."""
    vdir = Path(out_dir) / "views"
    vdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for n, v in result.views.items():
        p = {"image": vdir / f"{n}.png", "mask": vdir / f"{n}_mask.png", "person": vdir / f"{n}_person.png"}
        imwrite(p["image"], cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR))
        imwrite(p["mask"], v.face_mask)
        imwrite(p["person"], v.person_mask)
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
            imwrite(dbg / f"preprocess_{d.name}_{n}.jpg",
                        debug_image(v, pre.mp_embedded, pre.mp_embedded_nose), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for w in res.warnings:
            print("  uyarı:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
