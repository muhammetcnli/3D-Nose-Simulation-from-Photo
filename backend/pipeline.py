"""Uçtan uca boru hattı: fotoğraflar → model.glb + tools.json + report.json (docs/ARCHITECTURE.md 5, 6).

    run(job_dir: str, images: dict[str, str], progress_cb) -> dict
    progress_cb(step: str, progress: float, warning: str | dict | None = None)

Sunucu (server.py) bu modülü bulursa sahte pipeline yerine bunu kullanır; bu yüzden her adım
"Kişi 1 asla çökmez" kuralıyla yedeğe düşer (bölüm 6), yalnız ön fotoğraf kullanılamazsa iş durur.

job_dir'e yazılanlar:
    views/<ad>.png, <ad>_mask.png, <ad>_person.png   preprocess çıktısı (fit.npz'deki yollar, repo köküne göreli)
    views/<ad>.jpg                                    ön yüzün bindirmesi için (report.json → views ile aynı boyut)
    fit.npz                                           docs 3.3
    model.glb, tools.json, report.json

Doku, GLB ve tools.json: Eren'in `export.run(job_dir)` çağrısı (fit.npz'den okur; doku hatasında düz tene
düşer). export.run tamamen çökerse (ör. open3d yok) buradaki basit projeksiyon (ön + 45° görüşler, görünürlük
testi yok), o da olmazsa düz ten rengi. export.run'ın report.json'u buradaki raporla birleştirilip üzerine yazılır.
"""
from __future__ import annotations

import importlib
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

STEPS = ("preprocess", "fit", "nose", "texture", "tools", "export")
STEP_TR = {"preprocess": "Ön işleme", "fit": "Yüz oturtma", "nose": "Burun ince ayarı", "texture": "Doku",
           "tools": "Araçlar", "export": "Dışa aktarma"}


class PipelineError(RuntimeError):
    """Kullanıcıya gösterilecek kısa mesajla durma (server.py `user_message`'ı okur)."""

    def __init__(self, message: str):
        super().__init__(message)
        self.user_message = message


_pre = None


def _preprocessor():
    global _pre                      # MediaPipe modelleri bir kez yüklensin (sunucu işleri sırayla çalıştırır)
    if _pre is None:
        from backend.preprocess import get_preprocessor
        _pre = get_preprocessor()
    return _pre


# "90°" diye yüklenen ama yarı dönük fotoğraf: MediaPipe gerçek profilde yüz bulamaz (ekip fotoğrafları), yarı
# profilde bulur (FEI "90°" setleri: MediaPipe yaw 36-56°). Böyle bir görüş profil noktalarıyla ve ±90° önseliyle
# oturtulursa poz ~30° yanlış çıkar: siluet tutar ama yanak / şakak dokusu fotoğraftaki göz ve dudaktan örneklenir
# ("hayalet göz"). Yüz bulunan ve |yaw| bu sınırın altında kalan "90°" görüş, 45°'ler gibi landmark'larla oturtulur.
SEMI_PROFILE_MAX_YAW = 65.0


def promote_semi_profiles(pr) -> list[str]:
    """Yüzü bulunan yarı profil "90°" görüşlerine landmark ver (fit onları landmark görüşü sayar). Değişen adlar."""
    from backend.preprocess import _GL2CV
    pre = _preprocessor()
    done = []
    for n, vd in pr.views.items():
        if not n.endswith("90") or vd.landmarks is not None:
            continue
        try:
            H, W = vd.image.shape[:2]
            res = pre.landmarker.detect(pre._mp.Image(image_format=pre._mp.ImageFormat.SRGB,
                                                      data=np.ascontiguousarray(vd.image)))
            if not res.face_landmarks:
                continue
            M = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            Rmp = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
            yaw = float(np.degrees(np.arctan2(Rmp[2, 0], Rmp[0, 0])))
            if abs(yaw) > SEMI_PROFILE_MAX_YAW or (yaw > 0) != (n == "right90"):   # yön tutmuyorsa dokunma
                continue
            vd.landmarks = np.array([(p.x * W, p.y * H, p.z * W) for p in res.face_landmarks[0]], dtype=np.float64)
            vd.R_init = _GL2CV @ Rmp
            vd.yaw = yaw
            vd.pitch = float(np.degrees(np.arcsin(np.clip(-Rmp[1, 2], -1, 1))))
            vd.blendshapes = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
            done.append(f"{n} (yaw {yaw:.0f}°)")
        except Exception as e:                               # noqa: BLE001  profil olarak kalsın
            print(f"[pipeline] {n}: yarı profil kontrolü atlandı ({type(e).__name__}: {e})")
    return done


def save_full_res(pr, job_dir: Path) -> None:
    """views/<ad>_full.jpg: fotografin EXIF'e gore dondurulmus tam cozunurluklu hali (doku rengi buradan
    orneklenir; fit ve maskeler 1600 px'lik kopyada kalir). Yalniz kucultulmus gorusler icin; hata isi durdurmaz."""
    from backend import config
    from backend.imio import imwrite
    from backend.preprocess import load_image
    for n, v in pr.views.items():
        if getattr(v, "kind", "photo") == "video":         # video karesi dokuya girmez, dosyası da yok
            continue
        try:
            full, _ = load_image(v.source, max_side=10 ** 6)
            if full.shape[1] > 1.05 * v.image.shape[1]:
                imwrite(job_dir / "views" / f"{n}_full.jpg", cv2.cvtColor(full, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, config.FULL_RES_JPEG_Q])
        except Exception as e:                               # noqa: BLE001
            print(f"[pipeline] {n}: tam cozunurluklu kopya yazilamadi ({type(e).__name__}: {e})")


def run(job_dir: str, images: dict[str, str], progress_cb) -> dict:
    from backend import export
    from backend.fit import fit, save_fit
    from backend.imio import imwrite
    from backend.preprocess import save_views

    t_start = time.perf_counter()
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    warnings: list = []
    fallbacks: list[dict] = []
    step_t = {"name": None, "t": t_start}

    def step(name: str):
        now = time.perf_counter()
        if step_t["name"]:
            timings[step_t["name"]] = round(now - step_t["t"], 3)
        step_t.update(name=name, t=now)
        progress_cb(name, STEPS.index(name) / len(STEPS))

    def warn(msg):
        warnings.append(msg)
        progress_cb(step_t["name"], STEPS.index(step_t["name"]) / len(STEPS), msg)

    def fallback(name: str, err: Exception, used: str, msg: str | None = None):
        """Her yedek kullanıcıya uyarı olarak da gider: sessiz yedek hatayı gizler."""
        fallbacks.append({"step": name, "error": f"{type(err).__name__}: {err}", "used": used})
        detail = "" if isinstance(err, ModuleNotFoundError) else "\n" + traceback.format_exc()
        print(f"[pipeline] {name} yedeğe düştü ({used}): {err}{detail}")
        warn(msg or f"{STEP_TR.get(name, name)} adımı tam çalışmadı; yedek kullanıldı ({used}).")

    # ---- 1) preprocess
    step("preprocess")
    photos = {k: v for k, v in images.items() if k != "video"}
    vjob = None
    if images.get("video"):           # video çözme arka planda, fotoğrafların ön işlemesiyle paralel (bkz. video.py)
        try:
            from backend import video
            vjob = video.start(images["video"])
        except Exception as e:
            vjob = e
    pr = _preprocessor().run(photos)
    if pr.fatal:
        raise PipelineError(pr.fatal)
    for w in pr.warnings:
        warn(w)
    # video (isteğe bağlı, F13): ara açılardan birkaç kare fit'e ek görüş olarak girer (bkz. video.py)
    vinfo = None
    if vjob is not None:
        try:
            if isinstance(vjob, Exception):
                raise vjob
            frames, vinfo = video.select_frames(_preprocessor(), vjob, pr.views)
            pr.views.update(frames)
            if vinfo.get("error") == "açılamadı":
                warn("Video açılamadı (desteklenmeyen biçim ya da bozuk dosya); model yalnız fotoğraflardan kuruldu.")
            elif not frames:
                warn("Videoda kullanılabilir kare bulunamadı (yüz görünmüyor, baş yeterince dönmüyor ya da kareler "
                     "bulanık); model yalnız fotoğraflardan kuruldu.")
        except Exception as e:
            vinfo = {"error": f"{type(e).__name__}: {e}"}
            fallback("preprocess", e, "yalnız fotoğraflar", "Video işlenemedi; model yalnız fotoğraflardan kuruldu.")
    paths = save_views(pr, job_dir)
    for n, v in pr.views.items():
        imwrite(job_dir / "views" / f"{n}.jpg", cv2.cvtColor(v.image, cv2.COLOR_RGB2BGR))
    save_full_res(pr, job_dir)

    # ---- 2) fit
    step("fit")
    semi = promote_semi_profiles(pr)
    if semi:
        print(f"[pipeline] yarı profil, landmark ile oturtulacak: {', '.join(semi)}")
    res = None
    try:
        res = fit(pr.views)
    except Exception as e:
        try:
            res = fit(pr.views, steps_shape=0)
            fallback("fit", e, "rijit fit, β = 0", "Yüz şekli oturtulamadı; ortalama baş şekli kullanıldı.")
        except Exception as e2:
            raise PipelineError("Fotoğraflardan baş pozu bulunamadı. Yüzün net göründüğü fotoğraflarla "
                                "tekrar deneyin.") from e2
    for w in res.warnings:
        warn(w)
    vertices_flame = res.vertices.copy()

    # ---- 3) nose: burun bölgesine serbest ofset (profil siluet + landmark)
    step("nose")
    nres = None
    try:
        from backend import nose
        nres = nose.refine(pr.views, res)
        res.vertices = nres.vertices
    except Exception as e:
        res.vertices = vertices_flame
        fallback("nose", e, "vertices_flame", "Burun ince ayarı yapılamadı; FLAME burnu kullanıldı.")
    if nres is not None and not nres.silhouette_err_mm:
        warn("Profil (90°) fotoğrafı olmadığı için burun profili yalnız 45° fotoğraflardan tahmin edildi.")
    save_fit(job_dir / "fit.npz", res, paths, vertices_flame=vertices_flame)

    # ---- 4–6) doku + GLB + tools.json: Eren'in export.run(job_dir) tek çağrısı (doku hatasında kendi içinde
    # düz tene düşer). Tamamen çökerse (ör. open3d yok) burada basit projeksiyonla aynı dosyalar yazılır.
    step("texture")
    erep: dict = {}
    try:
        erep = export.run(job_dir)
        for f in erep.get("fallbacks", []):
            fallbacks.append({"step": f, "used": "düz ten rengi"} if isinstance(f, str) else f)
        for w in erep.get("warnings", []):
            if w not in warnings and not ("göz köşeleri" in w and any("göz köşeleri" in x for x in warnings)):
                warn(w)
        step("tools")
        step("export")
    except Exception as e:
        fallback("texture", e, "basit projeksiyon", "Doku tam üretilemedi; basit projeksiyon kullanıldı.")
        _export_simple(job_dir, res, pr.views, step, fallback)
    timings[step_t["name"]] = round(time.perf_counter() - step_t["t"], 3)
    timings["total"] = round(time.perf_counter() - t_start, 3)

    from backend.preprocess import EXTRA_VIEWS
    is_video = lambda n: getattr(pr.views.get(n), "kind", "photo") == "video"
    vid_err = [float(e) for n, e in zip(res.view_names, res.reproj_px) if is_video(n)]
    oval = [None if res.oval_px is None or not np.isfinite(e) else round(float(e), 2)
            for e in (res.oval_px if res.oval_px is not None else [np.nan] * len(res.view_names))]
    oval_ok = [e for e in oval if e is not None]
    report = {
        "version": 1,
        "timings": timings,
        "fit_timings": {k: round(v, 3) for k, v in res.timings.items()},
        "export_timings": erep.get("timings", {}),
        "texture": erep.get("texture"),
        "vertex_count": erep.get("vertex_count"),
        "warnings": warnings,
        "fallbacks": fallbacks,
        "reproj_px": {n: round(float(e), 2) for n, e in zip(res.view_names, res.reproj_px)},
        "intercanthal_mm": round(res.intercanthal_mm, 1),
        "views": [{"name": n, "width": int(pr.views[n].image.shape[1]), "height": int(pr.views[n].image.shape[0]),
                   "K": res.K[k].round(3).tolist(), "R": res.R[k].round(6).tolist(), "t": res.t[k].round(6).tolist(),
                   "reproj_px": round(float(res.reproj_px[k]), 2),
                   "oval_px": oval[k],
                   "kind": getattr(pr.views[n], "kind", "photo"),
                   "label": getattr(pr.views[n], "label", "") or None,
                   # ±90°: kulak arka kenarı farkı (fotoğraf − model, mm), kafa derinliği düzeltmesinden önce / sonra
                   "ear": _jsonable(getattr(res, "ear", {}).get(n))} for k, n in enumerate(res.view_names)],
        # ortalama yalnız fotoğraf fit görüşlerinde (alttan görüşün PnP hatası ve video kareleri ayrı)
        "accuracy": {"reproj_px_mean": round(float(np.mean([e for n, e in zip(res.view_names, res.reproj_px)
                                                            if n not in EXTRA_VIEWS and not is_video(n)])), 2),
                     "reproj_px_video_mean": round(float(np.mean(vid_err)), 2) if vid_err else None,
                     # yanak/çene ovali noktalarının model yüz sınırına ortalama uzaklığı (ön / 45° görüşler)
                     "oval_px_mean": round(float(np.mean(oval_ok)), 2) if oval_ok else None,
                     # burun profil siluetinin fotoğraftan ortalama farkı (±90° görüşler, nasion → subnasale)
                     "silhouette_err_mm": (round(nres.silhouette_err_mm_mean, 2)
                                           if nres is not None and nres.silhouette_err_mm else None),
                     "intercanthal_mm": round(res.intercanthal_mm, 1),
                     # kulak ve kafanın arkası bu kadar geriye kaydırıldı (fit.HEAD_DEPTH_*; 0 = düzeltme yok)
                     "head_depth_mm": round(float(getattr(res, "head_depth_mm", 0.0)), 1),
                     "head_depth_req_mm": round(float(getattr(res, "head_depth_req_mm", 0.0)), 1),
                     "scalp_mm": round(float(getattr(res, "scalp_mm", 0.0)), 1)},
        # video: dosya, süre, taranan kare, yaw aralığı ve fit'e giren kareler (yoksa None)
        "video": _jsonable(vinfo),
        "nose": None if nres is None else {
            "silhouette_err_mm": {n: {"flame": round(a, 2), "nose": round(b, 2)}
                                  for n, (a, b) in nres.silhouette_err_mm.items()},
            "landmark_err_px": {n: {"flame": round(a, 2), "nose": round(b, 2)}
                                for n, (a, b) in nres.landmark_err_px.items()},
            # alttan görüş: burun deliği konturu ile model delik halkası arası (px, iki yönlü chamfer ortalaması)
            "nostril_err_px": {n: {"flame": round(a, 2), "nose": round(b, 2)}
                               for n, (a, b) in getattr(nres, "nostril_err_px", {}).items()},
            "max_delta_mm": round(nres.max_delta_mm, 2),
            "timings": {k: round(v, 3) for k, v in nres.timings.items()},
        },
    }
    (job_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    progress_cb("export", 1.0)
    return {"warnings": warnings, "timings": timings}


# ------------------------------------------------------------------ yedek dışa aktarma
def _jsonable(x):
    """numpy sayıları / iç içe sözlükler → JSON'a yazılabilir."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _export_simple(job_dir: Path, res, views: dict, step, fallback) -> None:
    """export.run çökerse: basit projeksiyon dokusu (open3d gerekmez), GLB ve tools.json."""
    from backend import export, tools
    from backend.flame import get_flame
    fl = get_flame()
    uvd = export.load_uv()
    verts = res.vertices.astype(np.float64)
    try:
        tex = simple_texture(verts, fl.faces, uvd, views, res)
    except Exception as e:
        tex = flat_texture(uvd, views["front"])
        fallback("texture", e, "düz ten rengi", "Doku üretilemedi; düz ten rengi kullanıldı.")
    step("tools")
    refs = tools.load_refs()
    try:
        tj = export.tools_json(verts, fl.faces, fl.masks, refs, uvd)
    except Exception as e:
        tj = export.tools_json(fl.v_template.astype(np.float64), fl.faces, fl.masks, refs, uvd)
        fallback("tools", e, "şablon baş üzerinde araçlar",
                 "Düzenleme araçları kişinin yüzünde kurulamadı; ortalama baş üzerinden kuruldu.")
    step("export")
    export.write_glb(job_dir / "model.glb", verts, uvd, tex)
    (job_dir / "tools.json").write_text(json.dumps(tj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# ------------------------------------------------------------------ doku yedekleri
def _skin_color(view) -> np.ndarray:
    m = view.face_mask > 127
    px = view.image[m] if m.any() else view.image.reshape(-1, 3)
    return np.median(px, axis=0).astype(np.float32)


def flat_texture(uvd: dict, front_view) -> np.ndarray:
    S = int(uvd["tex_size"])
    return np.broadcast_to(_skin_color(front_view).astype(np.uint8), (S, S, 3)).copy()


def _sample(img: np.ndarray, uv: np.ndarray, border: int) -> np.ndarray:
    """cv2.remap ile (N, 2) noktada bilinear örnekleme; remap 32767'den uzun haritayı kabul etmez, ızgaraya katla."""
    n, cols = len(uv), 4096
    rows = -(-n // cols)
    m = np.zeros((rows * cols, 2), np.float32)
    m[:n] = uv
    out = cv2.remap(img, m[:, 0].reshape(rows, cols), m[:, 1].reshape(rows, cols), cv2.INTER_LINEAR,
                    borderMode=border, borderValue=0)
    return out.reshape(rows * cols, -1)[:n]


def simple_texture(verts: np.ndarray, faces: np.ndarray, uvd: dict, views: dict, res) -> np.ndarray:
    """Texel'leri landmark'lı görüşlere projekte et, cos^3 ağırlıkla ortala; görünmeyen yerler ten rengi.
    Görünürlük testi yok (burnun arkasındaki yanak 45°'de buruna boyanabilir): yalnız yedek."""
    S = int(uvd["tex_size"])
    fid = uvd["face_id"]
    ok = fid >= 0
    tri = faces[fid[ok]]
    b = uvd["bary"][ok].astype(np.float32)
    v = verts.astype(np.float32)
    P = (v[tri] * b[..., None]).sum(1)
    from backend.fit import _vertex_normals
    N = (_vertex_normals(v, faces)[tri] * b[..., None]).sum(1)     # yumuşak normal: üçgen lekesi olmasın
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    skin = _skin_color(views["front"])
    acc = np.zeros((len(P), 3), np.float32)
    wsum = np.zeros(len(P), np.float32)
    for k, n in enumerate(res.view_names):
        vw = views[n]
        if not vw.lmk_ok or getattr(vw, "kind", "photo") == "video":
            continue
        K, R, t = res.K[k].astype(np.float32), res.R[k].astype(np.float32), res.t[k].astype(np.float32)
        pc = P @ R.T + t
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
        cos = ((N @ R.T) * (-pc / np.linalg.norm(pc, axis=1, keepdims=True))).sum(1)
        w = np.clip(cos, 0, 1) ** 3 * (3.0 if n == "front" else 1.0)
        H, W = vw.image.shape[:2]
        col = _sample(vw.image, uv, cv2.BORDER_REPLICATE).reshape(-1, 3)
        pm = _sample(vw.person_mask, uv, cv2.BORDER_CONSTANT).reshape(-1).astype(np.float32) / 255
        w = w * pm * ((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H))
        acc += w[:, None] * col.astype(np.float32)
        wsum += w
    a = np.clip(wsum / 0.3, 0, 1)[:, None]                  # az görülen texel'ler ten rengine geçsin
    col = acc / np.maximum(wsum, 1e-6)[:, None] * a + skin * (1 - a)
    img = np.empty((S, S, 3), np.float32)
    img[:] = skin
    img[ok] = col
    # UV adası kenarlarından dışarı taşır (bilinear örneklemede dikiş görünmesin)
    m = ok.astype(np.float32)
    for _ in range(3):
        num = cv2.GaussianBlur(img * m[..., None], (0, 0), 3)
        den = cv2.GaussianBlur(m, (0, 0), 3)[..., None]
        fill = (den[..., 0] > 1e-3) & (m == 0)
        img[fill] = (num / np.maximum(den, 1e-6))[fill]
        m = np.maximum(m, fill.astype(np.float32))
    return img.clip(0, 255).astype(np.uint8)
