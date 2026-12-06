"""Video (F13, isteğe bağlı): baş sağdan sola dönerken çekilmiş 5-10 sn video → fit'e ek landmark görüşleri.

Fotoğraflar 0°, ±45° ve ±90°'yi verir; arada kalan açılarda yanak ve burun sırtı hattı yalnız komşu iki görüşten
kestiriliyor. Videodan bu ara açılarda (BANDS) birer net kare seçilir, ön işlemden hafif yoldan geçer (MediaPipe
landmark; segmentasyon atlanır) ve fit'e düşük ağırlıkla (VIDEO_WEIGHT) ek görüş olarak girer, yanak/çene ovali
olmadan (fit.VIDEO_OVAL). Doku fotoğraflardan gelir: video karesi sıkıştırılmış, hareket bulanıklığı taşıyor.

Hiçbir eşik belirli bir videoya göre değil: kareler MediaPipe yaw'ına göre seçilir (dönüş yönü, süre, çözünürlük, fps
fark etmez), dönüş bilgisi okunamazsa yön örnek karelerden bulunur, uygun kare yoksa iş yalnız fotoğraflarla sürer.
Süre: çözme fotoğrafların ön işlemesiyle paralel (start), seçim + 4 kare ~0.6 sn, fit ~1 sn.

    frames, info = select_frames(pre, "video.mp4", photo_views)    # photo_views: preprocess.run(...).views

Odak: video EXIF taşımaz. Telefon videoyu sensörün uzun kenarı boyunca kaydeder (16:9, üst-alt kırpılır), bu yüzden
piksel cinsinden odak / uzun kenar oranı ön fotoğrafınkiyle aynı alınır; fit'teki ortak log_f ikisini birlikte ölçekler.

    python -m backend.video data/test-biz/eren/video.mp4 [...]     # tarama özeti + out/debug/video_<kisi>.jpg
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".webm")
SAMPLES = 40               # eşit aralıklı taranan kare sayısı (60 fps 7 sn'de her ~10. kare)
MAX_SECONDS = 20.0         # daha uzun videoda yalnız baştaki bu kadarı taranır (süre sınırı)
FRAME_SIDE = 1280          # taranan / seçilen karenin uzun kenarı (fit'te hata yüz boyutuna bölünür, ölçek fark etmez)
# |yaw| bantları (MediaPipe derecesi): (ad eki, hedef, alt, üst). Fotoğraflar 0 / 45 / 90'ı veriyor; MediaPipe büyük
# açıyı eksik okur (gerçek 90° profilde ~50°), "60" bandı gerçekte ~65-75°'e denk gelir.
BANDS = (("22", 22.0, 14.0, 32.0), ("60", 60.0, 52.0, 72.0))
SHARP_REL = 0.6            # bantta en net karenin bu oranından net olanlar arasından hedef açıya en yakını
SHARP_MIN = 25.0           # mutlak alt sınır (preprocess.SHARPNESS_MIN ile aynı ölçek)
PITCH_TOL = 15.0           # ön fotoğrafın eğiminden bu kadar farklı kare alınmaz (baş öne / arkaya eğilmiş)
EXPR_MAX = 0.4             # gülümseme / ağız açık kareler atılır (preprocess.EXPR_MAX)
VIDEO_WEIGHT = 0.5         # fit'te kayıp ağırlığı (fotoğraf görüşü 1)
HW_DECODE = True           # donanımlı çözme (D3D11 / VAAPI …) varsa: işlemciyi fotoğrafların ön işlemesine bırakır
# dönüş bilgisi okunamayan videoda kare yan gelir, MediaPipe yüz bulamaz: örnek karelerde bu dönüşler denenir
ROTATIONS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180)
ROT_TR = {None: 0, cv2.ROTATE_90_CLOCKWISE: 90, cv2.ROTATE_90_COUNTERCLOCKWISE: 270, cv2.ROTATE_180: 180}
SIDE_TR = {"r": "sağ", "l": "sol"}


def _pose(pre, rgb: np.ndarray):
    """MediaPipe: (landmark (478, 2) px, yaw, pitch, blendshape sözlüğü) ya da None."""
    mp = pre._mp
    res = pre.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return None
    H, W = rgb.shape[:2]
    L = np.array([(p.x * W, p.y * H) for p in res.face_landmarks[0]], dtype=np.float64)
    M = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
    R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
    yaw = float(np.degrees(np.arctan2(R[2, 0], R[0, 0])))
    pitch = float(np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1))))
    bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    return L, yaw, pitch, bs


def _sharpness(rgb: np.ndarray, box: np.ndarray) -> float:
    """preprocess._quality ile aynı ölçü: yüz kutusu 300 px genişliğe küçültülüp Laplacian varyansı."""
    H, W = rgb.shape[:2]
    x0, y0 = np.maximum(box[0], 0).astype(int)
    x1, y1 = np.minimum(box[1] + 1, (W, H)).astype(int)
    g = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    if g.size == 0:
        return 0.0
    s = 300.0 / max(1, g.shape[1])
    if s < 1:
        g = cv2.resize(g, (300, max(1, round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _resize(img: np.ndarray, side: int) -> np.ndarray:
    s = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def decode(path: str | Path) -> dict:
    """Videodan eşit aralıklı SAMPLES kare: {"frames": [(kare no, RGB uzun kenar FRAME_SIDE)], fps, ...}.

    H.264 kareleri sırayla çözülmek zorunda (atlama da ara kareleri çözer): 4K 60 fps 7 sn ~2 sn sürüyor. Bu yüzden
    start() ile fotoğrafların ön işlemesiyle paralel çalışır (OpenCV çözerken GIL'i bırakır)."""
    t0 = time.perf_counter()
    out: dict = {"file": Path(path).name, "frames": []}
    cap = None
    if HW_DECODE:
        try:
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        except Exception:                    # noqa: BLE001  (eski OpenCV: parametreli kurucu yok)
            cap = None
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        out["error"] = "açılamadı"
        return out
    out["hw"] = int(cap.get(cv2.CAP_PROP_HW_ACCELERATION) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n_max = int(MAX_SECONDS * fps)
    if n > 0:
        n_use = min(n, n_max)
        take = set(np.linspace(0, n_use - 1, min(SAMPLES, n_use)).round().astype(int).tolist())
        keep = take.__contains__
    else:                                   # kare sayısı bilinmiyor (bazı webm): ~SAMPLES / 7 sn sıklıkla
        n_use, step = n_max, max(1, round(fps * 7.0 / SAMPLES))
        keep = lambda i: i % step == 0
    i = 0
    while i < n_use and cap.grab():
        if keep(i):
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                out["frames"].append((i, cv2.cvtColor(_resize(bgr, FRAME_SIDE), cv2.COLOR_BGR2RGB)))
        i += 1
    cap.release()
    if not out["frames"]:
        out["error"] = "açılamadı"
    out.update(fps=round(fps, 2), frames_total=n or i, duration_s=round((n or i) / fps, 2),
               decode_s=round(time.perf_counter() - t0, 2))
    return out


def start(path: str | Path) -> Future:
    """decode(path) arka planda; select_frames bu Future'ı da kabul eder."""
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")
    fut = ex.submit(decode, path)
    ex.shutdown(wait=False)
    return fut


def _orientation(pre, frames: list):
    """Karelerin dik hali için gereken dönüş (ROTATIONS'tan): örnek karelerde en çok yüz bulunan, eşitlikte dönüşsüz.
    OpenCV dönüş bilgisini çoğu videoda kendisi uygular; bu yalnız uygulanmadığında (eksik / farklı metadata) devreye
    girer ve dik videoda yalnız üç MediaPipe çağrısına mal olur."""
    if not frames:
        return None
    probe = [frames[int(k * (len(frames) - 1))][1] for k in (0.25, 0.5, 0.75)]
    # MediaPipe yan duran yüzü de bulur (yaw'ı saçma çıkar): yön, yüzün dik ekseninden (çene 152 → alın 10) okunur.
    # Görüntüde yukarı = -y; açı 0 dik, -90 alın solda (saat yönünde çevirmeli), +90 alın sağda, ±180 ters.
    for rot in ROTATIONS:
        angs = []
        for f in probe:
            p = _pose(pre, f if rot is None else cv2.rotate(f, rot))
            if p is not None:
                up = p[0][10] - p[0][152]
                angs.append(float(np.degrees(np.arctan2(up[0], -up[1]))))
        if not angs:
            continue                         # bu yönde yüz yok: sıradaki dönüşü dene
        a = float(np.median(angs))
        fix = (None if abs(a) <= 45 else cv2.ROTATE_90_CLOCKWISE if -135 <= a < -45
               else cv2.ROTATE_90_COUNTERCLOCKWISE if 45 < a <= 135 else cv2.ROTATE_180)
        return _compose(rot, fix)
    return None


def _compose(a, b):
    """Önce a sonra b dönüşü (ROTATIONS öğeleri, None = yok) → tek dönüş."""
    deg = (ROT_TR[a] + ROT_TR[b]) % 360
    return {v: k for k, v in ROT_TR.items()}[deg]


def analyze(pre, dec: dict, right_sign: float = 1.0, front_pitch: float | None = None) -> tuple[dict, list]:
    """Çözülmüş karelerde MediaPipe; bant başına aday kareler {(yan, bant): [aday]} ve örnek özeti
    [(kare, yaw, pitch, keskinlik)]. right_sign: right45 fotoğrafının yaw işareti (sağ yan = bu işaretli yaw)."""
    fps = dec.get("fps") or 30.0
    cands: dict = {}
    samples = []
    rot = _orientation(pre, dec["frames"])
    dec["rotation"] = ROT_TR[rot]
    for i, rgb in dec["frames"]:
        if rot is not None:
            rgb = cv2.rotate(rgb, rot)
        p = _pose(pre, rgb)
        if p is None:
            samples.append((i, None, None, None))
            continue
        L, yaw, pitch, bs = p
        sharp = _sharpness(rgb, np.array([L.min(0), L.max(0)]))
        samples.append((i, yaw, pitch, sharp))
        expr = max(bs.get("mouthSmileLeft", 0), bs.get("mouthSmileRight", 0), bs.get("jawOpen", 0))
        tilt_ok = front_pitch is None or abs(pitch - front_pitch) <= PITCH_TOL
        side = "r" if yaw * right_sign > 0 else "l"
        for tag, target, lo, hi in BANDS:
            if not (lo <= abs(yaw) <= hi) or expr > EXPR_MAX or not tilt_ok or sharp < SHARP_MIN:
                continue
            lst = cands.setdefault((side, tag), [])
            lst.append({"frame": i, "time_s": round(i / fps, 2), "yaw": yaw, "pitch": pitch, "sharpness": sharp,
                        "target": target, "image": rgb})
            mx = max(c["sharpness"] for c in lst)
            lst[:] = [c for c in lst if c["sharpness"] >= SHARP_REL * mx]
    return cands, samples


def select_frames(pre, src, views: dict) -> tuple[dict, dict]:
    """Videodan ara açı kareleri → {ad: ViewData} (kind="video", weight=VIDEO_WEIGHT) ve rapor bilgisi.

    src: video yolu, start()'ın Future'ı ya da decode() sonucu. views: fotoğrafların ViewData'sı; ön görüş şart (odak
    ve eğim referansı). Kare bulunamazsa boş sözlük ve info["error"]."""
    t0 = time.perf_counter()
    dec = src.result() if isinstance(src, Future) else src if isinstance(src, dict) else decode(src)
    t_wait = time.perf_counter() - t0
    front = views.get("front")
    if "error" in dec or front is None or not front.lmk_ok:
        info = {k: v for k, v in dec.items() if k != "frames"}
        info.setdefault("error", "ön fotoğraf yok")
        return {}, info
    r45 = views.get("right45")
    right_sign = float(np.sign(r45.yaw)) if r45 is not None and r45.yaw is not None and abs(r45.yaw) > 10 else 1.0
    cands, samples = analyze(pre, dec, right_sign, front.pitch)
    info = {k: v for k, v in dec.items() if k != "frames"}
    yaws = [s[1] for s in samples if s[1] is not None]
    info.update(samples=len(samples), faces=len(yaws),
                yaw_range=[round(min(yaws), 1), round(max(yaws), 1)] if yaws else None)
    f_rel = front.f / max(front.image.shape[:2])          # odak / uzun kenar (bkz. modül notu)
    frames, sel = {}, []
    for side in ("r", "l"):
        for tag, target, _, _ in BANDS:
            lst = cands.get((side, tag))
            if not lst:
                continue
            c = min(lst, key=lambda c: abs(abs(c["yaw"]) - target))
            name = f"video_{side}{tag}"
            img = c["image"]
            label = f"Video {SIDE_TR[side]} {abs(c['yaw']):.0f}°"
            vd = pre.process_array(name, img, f_rel * max(img.shape[:2]), kind="video", weight=VIDEO_WEIGHT,
                                   label=label, source=f"{dec['file']}#{c['frame']}", focal_src="video",
                                   focal_exif=front.focal_exif, camera=front.camera)
            vd.warnings = []                   # kare başına kalite uyarısı kullanıcıya gitmez (kare zaten seçildi)
            if not vd.lmk_ok:
                continue
            frames[name] = vd
            sel.append({"name": name, "label": label, "frame": c["frame"], "time_s": c["time_s"],
                        "yaw": round(c["yaw"], 1), "pitch": round(c["pitch"], 1),
                        "sharpness": round(c["sharpness"], 1)})
    info.update(selected=sel, wait_s=round(t_wait, 2), select_s=round(time.perf_counter() - t0 - t_wait, 2))
    if not frames:
        info["error"] = "uygun kare yok"
    return frames, info


def find_video(person_dir: str | Path) -> Path | None:
    d = Path(person_dir)
    for ext in VIDEO_EXTS:
        for p in (d / f"video{ext}", d / f"video{ext.upper()}"):
            if p.exists():
                return p
    return None


def main(argv=None) -> int:
    from backend.flame import REPO_ROOT
    from backend.imio import imwrite
    from backend.preprocess import find_views, get_preprocessor
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("kullanım: python -m backend.video data/test-biz/<kisi>/video.mp4 [...]")
        return 2
    pre = get_preprocessor()
    for p in argv:
        p = Path(p)
        photos = {k: v for k, v in find_views(p.parent).items() if k in ("front", "right45", "left45")}
        views = pre.run(photos).views
        frames, info = select_frames(pre, p, views)
        print(f"== {p.parent.name}: {info}")
        if frames:
            tiles = [_resize(cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR), 640) for v in frames.values()]
            h = min(t.shape[0] for t in tiles)
            out = REPO_ROOT / "out" / "debug" / f"video_{p.parent.name}.jpg"
            imwrite(out, np.concatenate([t[:h] for t in tiles], 1))
            print("  ", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
