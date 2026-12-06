"""Video (F13): baş bir yandan öbür yana dönerken çekilmiş 5-10 sn video. İki kullanım:

1) Yalnız video (fotoğraf yok; arayüzde "Video" seçimi): extract_views videodan ön, sağ / sol 45° ve bulunursa iki
   profil karesini seçer, tam çözünürlükte JPEG yazar; pipeline bunları fotoğraf gibi işler (segmentasyon, fit,
   burun, doku). Ön ya da 45° karelerden biri bulunamazsa VideoError: iş kullanıcıya okunur mesajla durur.
2) Her iki durumda da ara açılardan birkaç kare fit'e ek landmark görüşü olarak girer (select_frames, aşağıda).

    dec = decode("video.mp4", keep_full=True)
    paths, warnings = extract_views(pre, dec, tmp_dir)               # yalnız video
    frames, info = select_frames(pre, dec, views)                    # ara açı kareleri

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

from backend.preprocess import (DEFAULT_F35_MM, FACE_MIN_FRAC, VIEW_TR, YAW_MIN_45, YAW_TOL_FRONT,
                                Preprocessor)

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

# ---- yalnız video: ana görüşlerin seçimi (extract_views). Açılar MediaPipe derecesi.
FRONT_YAW_MAX = 12.0       # ön kare adayları (yetmezse fotoğraf kontrolündeki YAW_TOL_FRONT)
# 45° hedefi: ekip fotoğraflarında gerçek 45° MediaPipe'ta 29-47° okunuyor (ortalama ~40)
YAW_45, YAW_45_MIN, YAW_45_MAX = 40.0, 28.0, 55.0
PROFILE_NEIGHBOR = 45.0    # yüzsüz kare, zaman sırasında yüzlü komşuları hep bu yanda ve bu kadar dönükse profil adayı
PROFILE_MIN = 55.0         # yüzsüz aday yoksa: yüzü bulunan en dönük kare bundan dönükse profil adayı (yarı profil
                           # kuralı, pipeline.SEMI_RATIO_MIN, profil mi yarı profil mi oturtulacağına karar verir)
PROFILE_PROBE = 6          # yan başına segmentasyonla bakılan en çok yüzsüz aday
PROFILE_HEAD_MIN = 0.02    # yüzsüz adayda baş maskesi görüntünün en az bu oranı (kişi kadrajda)
FULL_JPEG_Q = 95           # tam çözünürlüklü kareler bellekte bu kalitede JPEG (4K'da kare başı ~1 MB, ~22 ms)
# Odak / uzun kenar: video EXIF taşımaz. Telefon videoyu sensörün uzun kenarı boyunca kaydeder (üstteki odak notu):
# oran, ana kameranın 4:3 fotoğraftaki oranı (DEFAULT_F35_MM; 4:3'te köşegen = 1.25 · uzun kenar, 35 mm köşegeni
# 43.27 mm). Fit'teki ortak log_f görüşlerle birlikte ölçekler.
VIDEO_F_REL = DEFAULT_F35_MM * 1.25 / 43.27


class VideoError(RuntimeError):
    """Video tek başına kullanılamıyor (yalnız video yüklendiğinde iş durur): kullanıcıya gösterilecek mesaj."""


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


def decode(path: str | Path, keep_full: bool = False) -> dict:
    """Videodan eşit aralıklı SAMPLES kare: {"frames": [(kare no, RGB uzun kenar FRAME_SIDE)], fps, ...}.

    H.264 kareleri sırayla çözülmek zorunda (atlama da ara kareleri çözer): 4K 60 fps 7 sn ~2 sn sürüyor. Bu yüzden
    start() ile fotoğrafların ön işlemesiyle paralel çalışır (OpenCV çözerken GIL'i bırakır).
    keep_full (yalnız video): örnek karelerin tam çözünürlüklü hali de "full"da {kare no: JPEG baytları} (döndürülmemiş).
    Seçilen kareler için ikinci bir çözme geçişi gerekmez; 40 ham 4K kare (~1 GB) yerine ~40 MB."""
    t0 = time.perf_counter()
    out: dict = {"file": Path(path).name, "frames": []}
    if keep_full:
        out["full"] = {}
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
                if keep_full:
                    enc_ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, FULL_JPEG_Q])
                    if enc_ok:
                        out["full"][i] = buf.tobytes()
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


def scan(pre, dec: dict) -> list[dict]:
    """Çözülmüş karelerde MediaPipe, bir kez (dec["scan"]'de saklanır; extract_views ve select_frames paylaşır).
    Kare başına {frame, time_s, image (dik RGB), yaw, pitch, sharpness, expr, face_h}; yüz yoksa yaw None."""
    if "scan" in dec:
        return dec["scan"]
    fps = dec.get("fps") or 30.0
    rot = _orientation(pre, dec["frames"])
    dec["rotation"] = ROT_TR[rot]
    out = []
    for i, rgb in dec["frames"]:
        if rot is not None:
            rgb = cv2.rotate(rgb, rot)
        r = {"frame": i, "time_s": round(i / fps, 2), "image": rgb, "yaw": None}
        p = _pose(pre, rgb)
        if p is not None:
            L, yaw, pitch, bs = p
            r.update(yaw=yaw, pitch=pitch, sharpness=_sharpness(rgb, np.array([L.min(0), L.max(0)])),
                     expr=max(bs.get("mouthSmileLeft", 0), bs.get("mouthSmileRight", 0), bs.get("jawOpen", 0)),
                     face_h=float(np.ptp(L[:, 1]) / rgb.shape[0]))
        out.append(r)
    dec["scan"] = out
    return out


def _info(dec: dict) -> dict:
    """Rapora gidecek çözme bilgisi (görüntüler hariç)."""
    return {k: v for k, v in dec.items() if k not in ("frames", "full", "scan")}


def analyze(pre, dec: dict, right_sign: float = 1.0, front_pitch: float | None = None,
            skip=()) -> tuple[dict, list]:
    """Bant başına aday kareler {(yan, bant): [aday]} ve örnek özeti [(kare, yaw, pitch, keskinlik)].
    right_sign: right45 görüşünün yaw işareti (sağ yan = bu işaretli yaw). skip: aday olmayacak kare numaraları
    (yalnız videoda ana görüş olarak seçilmiş kareler)."""
    cands: dict = {}
    samples = []
    for r in scan(pre, dec):
        if r["yaw"] is None:
            samples.append((r["frame"], None, None, None))
            continue
        yaw, pitch, sharp = r["yaw"], r["pitch"], r["sharpness"]
        samples.append((r["frame"], yaw, pitch, sharp))
        if r["frame"] in skip:
            continue
        tilt_ok = front_pitch is None or abs(pitch - front_pitch) <= PITCH_TOL
        side = "r" if yaw * right_sign > 0 else "l"
        for tag, target, lo, hi in BANDS:
            if not (lo <= abs(yaw) <= hi) or r["expr"] > EXPR_MAX or not tilt_ok or sharp < SHARP_MIN:
                continue
            lst = cands.setdefault((side, tag), [])
            lst.append({"frame": r["frame"], "time_s": r["time_s"], "yaw": yaw, "pitch": pitch, "sharpness": sharp,
                        "target": target, "image": r["image"]})
            mx = max(c["sharpness"] for c in lst)
            lst[:] = [c for c in lst if c["sharpness"] >= SHARP_REL * mx]
    return cands, samples


def _pick(cands: list, target: float) -> dict:
    """Yeterince net adaylar (en netin SHARP_REL katı) arasından |yaw|'ı hedefe en yakın olan."""
    mx = max(c["sharpness"] for c in cands)
    return min((c for c in cands if c["sharpness"] >= SHARP_REL * mx), key=lambda c: abs(abs(c["yaw"]) - target))


def _profile_frame(pre, recs: list, s: int, used: set) -> dict | None:
    """s yanının (yaw · s > 0) profil karesi ya da None.

    a) Yüzsüz kareler: MediaPipe gerçek profilde çoğunlukla yüz bulamaz. Zaman sırasında yüzlü komşuları hep bu yanda
       ve en az PROFILE_NEIGHBOR dönükse aday. Segmentasyonla süzülür: kişi kadrajda, burun beklenen yöne bakıyor,
       kare net. Seçilen, yüz derisinin başa göre en çok kaydığı (en dönük) kare.
    b) Böyle kare yoksa yüzü bulunan en dönük kare, |yaw| ≥ PROFILE_MIN ise."""
    expect_left = s > 0                     # right90 (yaw > 0): burun görüntünün solunda (preprocess._facing_left)
    name = "right90" if s > 0 else "left90"
    face_k = [k for k, r in enumerate(recs) if r["yaw"] is not None]
    cands = []
    for k, r in enumerate(recs):
        if r["yaw"] is not None or r["frame"] in used:
            continue
        nb = [recs[j]["yaw"] * s for j in (max((j for j in face_k if j < k), default=None),
                                           min((j for j in face_k if j > k), default=None)) if j is not None]
        if nb and min(nb) >= PROFILE_NEIGHBOR:
            cands.append(r)
    if len(cands) > PROFILE_PROBE:
        cands = [cands[int(round(t))] for t in np.linspace(0, len(cands) - 1, PROFILE_PROBE)]
    ok = []
    for r in cands:
        img = r["image"]
        _, head, face, _ = pre.masks(img)
        if (head > 0).sum() < PROFILE_HEAD_MIN * head.size or (face > 0).sum() < 100:
            continue
        if Preprocessor._facing_left(name, face, head) != expect_left:
            continue
        ys, xs = np.nonzero(head)
        sharp = _sharpness(img, np.array([[xs.min(), ys.min()], [xs.max(), ys.max()]], dtype=np.float64))
        if sharp < SHARP_MIN:
            continue
        turn = abs(float(np.nonzero(face)[1].mean()) - float(xs.mean())) / max(1, int(xs.max() - xs.min()))
        ok.append({**r, "sharpness": sharp, "turn": turn})
    if ok:
        mx = max(c["sharpness"] for c in ok)
        return max((c for c in ok if c["sharpness"] >= SHARP_REL * mx), key=lambda c: c["turn"])
    det = [r for r in recs if r["yaw"] is not None and r["yaw"] * s >= PROFILE_MIN and r["frame"] not in used
           and r["sharpness"] >= SHARP_MIN]
    if det:
        mx = max(c["sharpness"] for c in det)
        return max((c for c in det if c["sharpness"] >= SHARP_REL * mx), key=lambda c: abs(c["yaw"]))
    return None


def extract_views(pre, dec: dict, out_dir: str | Path) -> tuple[dict, list]:
    """Yalnız video: ön, sağ / sol 45° ve bulunursa profil karelerini seçip tam çözünürlükte out_dir/<ad>.jpg yazar.

    Dönüş: ({ad: yol}, kullanıcı uyarıları). Ön ya da 45° karelerden biri yoksa VideoError. Seçim dec["main"]'e de
    yazılır (rapor için; select_frames aynı kareyi ara açı karesi olarak tekrar almaz). dec: decode(keep_full=True)."""
    if "error" in dec:
        raise VideoError("Video açılamadı (desteklenmeyen biçim ya da bozuk dosya). MP4 ya da MOV yükleyin.")
    recs = scan(pre, dec)
    faces = [r for r in recs if r["yaw"] is not None]
    if not faces:
        raise VideoError("Videoda yüz bulunamadı. Yüzün kadrajın büyük kısmını kapladığı, iyi ışıklı bir video yükleyin.")
    calm = {r["frame"] for r in faces if r["expr"] <= EXPR_MAX and r["sharpness"] >= SHARP_MIN}
    chosen: dict = {}
    fc = ([r for r in faces if r["frame"] in calm and abs(r["yaw"]) <= FRONT_YAW_MAX]
          or [r for r in faces if abs(r["yaw"]) <= YAW_TOL_FRONT])
    if not fc:
        raise VideoError("Videoda kameraya düz bakılan bir an bulunamadı. Baş bir yandan öbür yana dönerken ortada "
                         "kameraya düz bakmalı.")
    chosen["front"] = _pick(fc, 0.0)
    pitch0 = chosen["front"]["pitch"]
    used = {chosen["front"]["frame"]}
    for s, name in ((1, "right45"), (-1, "left45")):
        side = [r for r in faces if r["yaw"] * s > 0 and r["frame"] not in used]
        c = ([r for r in side if r["frame"] in calm and YAW_45_MIN <= abs(r["yaw"]) <= YAW_45_MAX
              and abs(r["pitch"] - pitch0) <= PITCH_TOL]
             or [r for r in side if abs(r["yaw"]) >= YAW_MIN_45])
        if not c:
            raise VideoError("Videoda baş iki yana da yeterince dönmüyor. Baş bir yanda profilden başlayıp kameraya "
                             "düz bakarak öbür yanda profile kadar yavaşça dönmeli.")
        chosen[name] = _pick(c, YAW_45)
        used.add(chosen[name]["frame"])
    for s, name in ((1, "right90"), (-1, "left90")):
        r = _profile_frame(pre, recs, s, used)
        if r is not None:
            chosen[name] = r
            used.add(r["frame"])

    warnings = []
    for name in ("right45", "left45"):
        a = abs(chosen[name]["yaw"])
        if abs(a - YAW_45) > 15:
            warnings.append(f"Videoda {VIEW_TR[name]} görünüm için en uygun kare ~{a:.0f}° dönük (beklenen 45°).")
    main = [chosen[n] for n in ("front", "right45", "left45")]
    if min(r["sharpness"] for r in main) < SHARP_MIN:
        warnings.append("Video kareleri bulanık; telefonu sabit tutup başı daha yavaş çevirin.")
    if min(r["face_h"] for r in main) < FACE_MIN_FRAC:
        warnings.append("Videoda yüz küçük; telefonu biraz yaklaştırın.")
    if chosen["front"]["expr"] > EXPR_MAX:
        warnings.append("Videoda ifade nötr değil (gülümseme ya da açık ağız); nötr ifade önerilir.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rot = {v: k for k, v in ROT_TR.items()}[dec.get("rotation", 0)]
    full = dec.get("full") or {}
    paths = {}
    from backend.imio import imwrite
    for name, r in chosen.items():
        p = out_dir / f"{name}.jpg"
        buf = full.get(r["frame"])
        if buf is not None and rot is None:
            p.write_bytes(buf)                       # çözülen kare olduğu gibi (yeniden sıkıştırma yok)
        elif buf is not None:
            imwrite(p, cv2.rotate(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), rot),
                    [cv2.IMWRITE_JPEG_QUALITY, FULL_JPEG_Q])
        else:                                        # keep_full olmadan çözülmüş: taranan kare (uzun kenar FRAME_SIDE)
            imwrite(p, cv2.cvtColor(r["image"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, FULL_JPEG_Q])
        paths[name] = str(p)
    dec.pop("full", None)                            # bellek: seçilmeyen tam kareler artık gereksiz
    dec["main"] = [{"name": n, "frame": r["frame"], "time_s": r["time_s"],
                    "yaw": None if r["yaw"] is None else round(r["yaw"], 1),
                    "pitch": None if r["yaw"] is None else round(r["pitch"], 1),
                    "sharpness": round(r["sharpness"], 1)} for n, r in chosen.items()]
    return paths, warnings


def select_frames(pre, src, views: dict) -> tuple[dict, dict]:
    """Videodan ara açı kareleri → {ad: ViewData} (kind="video", weight=VIDEO_WEIGHT) ve rapor bilgisi.

    src: video yolu, start()'ın Future'ı ya da decode() sonucu. views: ön işlenmiş görüşler; ön görüş şart (odak
    ve eğim referansı). Kare bulunamazsa boş sözlük ve info["error"]."""
    t0 = time.perf_counter()
    dec = src.result() if isinstance(src, Future) else src if isinstance(src, dict) else decode(src)
    t_wait = time.perf_counter() - t0
    front = views.get("front")
    if "error" in dec or front is None or not front.lmk_ok:
        info = _info(dec)
        info.setdefault("error", "ön fotoğraf yok")
        return {}, info
    r45 = views.get("right45")
    right_sign = float(np.sign(r45.yaw)) if r45 is not None and r45.yaw is not None and abs(r45.yaw) > 10 else 1.0
    cands, samples = analyze(pre, dec, right_sign, front.pitch, skip={m["frame"] for m in dec.get("main", [])})
    info = _info(dec)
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
