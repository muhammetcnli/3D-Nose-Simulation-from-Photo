"""Fotoğrafta sonrası (ARCHITECTURE 10.2): araçlarla düzenlenen modelin yer değiştirmesi kişinin kendi fotoğrafına aktarılır.

    warp(job_dir, view, values) -> BGR uint8, views/<view>.jpg ile aynı boyut
    python -m backend.photo_warp out/jobs/<id> right90 tip_rotation=10 dorsal_hump=-3   # out/debug/photo_warp_*.jpg

1. Yer değiştirme: fit.npz mesh'i GLB sırasına (tools.json → flame_index) çevrilir, Eren'in tools.apply_tools'u uygulanır
   (araç matematiği burada tekrar yazılmaz), fark FLAME vertex'lerine geri yazılır.
2. Yoğun ileri alan: değişen bölgeyi saran kutuda her piksele (yarım çözünürlükte) fit kamerasından ışın atılır (Open3D,
   orijinal mesh). Çarpılan üçgen + barycentric → 3B yer değiştirme → yeni izdüşüm − eski izdüşüm. Görünürlük ışınla
   kendiliğinden doğru: 45°'de görünmeyen kanat yanağı çekmez.
3. Mesh dışı (arka plan): en yakın mesh pikselinin yer değiştirmesi, uzaklıkla sönerek. Profilde burun küçülünce açılan
   yere arka plan, büyüyünce siluetin dışına burun gelir. Alan Gauss ile yumuşatılır, kutu kenarında sıfıra iner.
4. Geri bükme: hedef pikselin kaynağı s, s + d(s) = x'in çözümü (Newton, J = I + ∇d), cv2.remap.

Uç değerlerde (uç ±15°, çıkıklık ±4 mm) yüzeyin bir kısmı 45°/90°'de kendi arkasına geçer ve ileri alan katlanır;
_unfold oralarda alanı yerel yumuşatır. 3 kişi x 5 görüş x 7 uç durumda katlanan piksel 0, ters çözüm artığı < 0.07 px.
Sınır: kapanan yüzeyin arkası fotoğrafta yok, o şerit esneyerek kapanır (yeni doku uydurulmaz).
Süre: işin ilk isteği ~1 sn (Open3D yükleme + sahne), sonra 10–60 ms (hedef < 300 ms).
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FIELD_STEP = 2          # alan bu kadar piksel aralıkla hesaplanır (yer değiştirme yumuşak), sonra büyütülür
MARGIN_PX = 40          # değişen bölgenin izdüşüm kutusuna eklenen pay (px)
FALLOFF = (1.5, 12.0)   # mesh dışında sönme yarıçapı: FALLOFF[0] · en büyük yer değiştirme + FALLOFF[1] (px)
SMOOTH_PX = 3.0         # alanın Gauss yumuşatması (px, tam çözünürlükte)
ITERS = 5               # geri bükme Newton adımı
DET_MIN = 0.05          # Newton'da J determinantının alt sınırı (ileri alan bu kadar sıkışırsa adım kırpılır)
STEP_MAX = 6.0          # bir Newton adımının en büyük boyu (px)
UNFOLD_DET = 0.15       # ileri alanın determinantı bunun altındaysa (katlanma / aşırı sıkışma) alan yerel yumuşatılır
UNFOLD_SIGMAS = (4.0, 8.0, 16.0, 16.0)
MIN_MOVE_M = 1e-6       # bundan az kayan vertex değişmemiş sayılır


@lru_cache(maxsize=4)
def _load(job_dir: str, stamp: float) -> dict:
    """İş klasörünü bir kez okur (aynı iş için ardışık isteklerde yalnız ışın + bükme kalır)."""
    import open3d as o3d
    d = Path(job_dir)
    fit = np.load(d / "fit.npz")
    V = fit["vertices"].astype(np.float64)
    F = fit["faces"].astype(np.int64)
    tj = json.loads((d / "tools.json").read_text(encoding="utf-8"))
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return {"V": V, "F": F, "tools": tj["tools"], "fi": np.asarray(tj["flame_index"], np.int64),
            "views": {v["name"]: v for v in rep.get("views", []) if v.get("K") and v.get("R") and v.get("t")},
            "scene": scene, "dir": d, "img": {}}


def _job(job_dir: str) -> dict:
    p = Path(job_dir) / "fit.npz"
    if not p.exists():
        raise ValueError("Bu iş için fit sonucu yok (fit.npz).")
    return _load(str(Path(job_dir).resolve()), p.stat().st_mtime)


def _image(job: dict, view: str) -> np.ndarray:
    if view not in job["img"]:
        from backend.imio import imread
        p = job["dir"] / "views" / f"{view}.jpg"
        if not p.exists():
            p = p.with_suffix(".png")
        img = imread(p) if p.exists() else None
        if img is None:
            raise ValueError(f"{view} görüşünün fotoğrafı bulunamadı.")
        job["img"][view] = img
    return job["img"][view]


def displacement(job: dict, values: dict) -> np.ndarray:
    """FLAME vertex'lerinin yer değiştirmesi (5023, 3), metre: tools.apply_tools GLB sırasında, geri FLAME'e."""
    from backend.tools import apply_tools
    vals = {}
    for k, v in (values if isinstance(values, dict) else {}).items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v != 0.0:
            vals[str(k)] = v
    dF = np.zeros_like(job["V"])
    if not vals:
        return dF
    Vg = job["V"][job["fi"]]
    dF[job["fi"]] = apply_tools(Vg, job["tools"], vals) - Vg    # aynı FLAME vertex'inin kopyaları aynı farkı alır
    return dF


def _project(X: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    xc = X @ R.T + t
    return (xc @ K.T)[..., :2] / xc[..., 2:3]


def _taper(n: int, lo: bool, hi: bool) -> np.ndarray:
    """Kutu kenarında 1 → 0 rampası (yalnız görüntünün içinde kalan kenarlarda; görüntü kenarı serbest)."""
    i = np.arange(n, dtype=np.float32)
    ramp = MARGIN_PX / 2.0
    w = np.ones(n, np.float32)
    if lo:
        w = np.minimum(w, i / ramp)
    if hi:
        w = np.minimum(w, (n - 1 - i) / ramp)
    return np.clip(w, 0.0, 1.0)


def _fwd_det(field: np.ndarray) -> np.ndarray:
    """İleri haritanın (x → x + d(x)) Jacobian determinantı; <= 0 olan yerde görüntü kendi üstüne katlanır."""
    dx, dy = field[..., 0], field[..., 1]
    return ((1 + np.gradient(dx, axis=1)) * (1 + np.gradient(dy, axis=0))
            - np.gradient(dx, axis=0) * np.gradient(dy, axis=1))


def _unfold(field: np.ndarray) -> np.ndarray:
    """Uç değerlerde (uç ±15°, çıkıklık ±4 mm) yüzeyin bir kısmı 45°/90°'de kendi arkasına geçer ve alan katlanır;
    tersi tek değil, kenarda çift görüntü olur. Yalnız oralarda alanı giderek daha yumuşak haline çeker."""
    for sig in UNFOLD_SIGMAS:
        bad = (_fwd_det(field) < UNFOLD_DET).astype(np.float32)
        if not bad.any():
            break
        w = np.clip(cv2.GaussianBlur(bad, (0, 0), sig) * 4.0, 0.0, 1.0)[..., None]
        field = field + (cv2.GaussianBlur(field, (0, 0), sig) - field) * w
    return field


def warp(job_dir: str, view: str, values: dict, info: dict | None = None) -> np.ndarray:
    """Görüş fotoğrafının düzenleme sonrası hali (BGR uint8, views/<view>.jpg boyutunda)."""
    import open3d as o3d
    t0 = time.perf_counter()
    job = _job(job_dir)
    v = job["views"].get(view)
    if v is None:
        raise ValueError(f"{view} görüşü için kamera yok.")
    img = _image(job, view)
    H, W = img.shape[:2]
    K, R, t = (np.asarray(v[k], np.float64) for k in ("K", "R", "t"))
    if (v.get("width"), v.get("height")) != (W, H):          # görüntü başka boyutta yazılmışsa kamerayı ölçekle
        s = W / float(v.get("width") or W)
        K = K.copy()
        K[:2] *= s
    dF = displacement(job, values)
    moved = np.linalg.norm(dF, axis=1) > MIN_MOVE_M
    if not moved.any():
        return img.copy()
    V = job["V"]

    # ---- değişen bölgenin kutusu (önce / sonra izdüşümleri), pay ile
    p0 = _project(V[moved], K, R, t)
    p1 = _project(V[moved] + dF[moved], K, R, t)
    dmax = float(np.linalg.norm(p1 - p0, axis=1).max())
    rfall = FALLOFF[0] * dmax + FALLOFF[1]
    pad = MARGIN_PX + rfall
    lo = np.floor(np.minimum(p0.min(0), p1.min(0)) - pad).astype(int)
    hi = np.ceil(np.maximum(p0.max(0), p1.max(0)) + pad).astype(int)
    x0, y0 = max(int(lo[0]), 0), max(int(lo[1]), 0)
    x1, y1 = min(int(hi[0]), W), min(int(hi[1]), H)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return img.copy()

    # ---- yoğun ileri alan, FIELD_STEP aralıklı ızgarada: ışın → üçgen, barycentric → 3B fark → izdüşüm farkı
    st = FIELD_STEP
    gx, gy = np.meshgrid(np.arange(x0, x1, st, dtype=np.float64), np.arange(y0, y1, st, dtype=np.float64))
    h, w = gx.shape
    Rt = R.T
    C = -Rt @ t                                                  # kamera merkezi, model uzayında
    pix = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1)
    dirs = (pix @ np.linalg.inv(K).T) @ R                        # (Rᵀ K⁻¹ x)ᵀ
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(C, dirs.shape), dirs], 1).astype(np.float32)
    hit = job["scene"].cast_rays(o3d.core.Tensor(rays))
    fid = hit["primitive_ids"].numpy().astype(np.int64)
    ok = fid != o3d.t.geometry.RaycastingScene.INVALID_ID
    field = np.zeros((h * w, 2), np.float32)
    if ok.any():
        uv = hit["primitive_uvs"].numpy()[ok].astype(np.float64)
        b = np.stack([1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)   # Open3D: a(1-u-v) + b·u + c·v
        tri = job["F"][fid[ok]]
        X0 = (V[tri] * b[..., None]).sum(1)
        dX = (dF[tri] * b[..., None]).sum(1)
        field[ok] = (_project(X0 + dX, K, R, t) - _project(X0, K, R, t)).astype(np.float32)
    field = field.reshape(h, w, 2)
    m = ok.reshape(h, w)

    # ---- mesh dışı: en yakın mesh pikselinin alanı, uzaklıkla doğrusal sönme
    if m.any() and not m.all():
        dist, lab = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        src = np.zeros(int(lab.max()) + 1, np.int64)
        ys, xs = np.nonzero(m)
        src[lab[ys, xs]] = ys * w + xs                           # etiket → o sıfır pikselin düz indeksi
        near = field.reshape(-1, 2)[src[lab.ravel()]].reshape(h, w, 2)
        fade = np.clip(1.0 - dist * st / max(rfall, 1.0), 0.0, 1.0)[..., None]
        field = np.where(m[..., None], field, near * fade)
    elif not m.any():
        return img.copy()

    # ---- tam çözünürlüğe büyüt, yumuşat, kutu kenarında sıfıra indir
    bw, bh = x1 - x0, y1 - y0
    field = cv2.resize(field, (bw, bh), interpolation=cv2.INTER_LINEAR)
    field = cv2.GaussianBlur(field, (0, 0), SMOOTH_PX)
    field *= (_taper(bh, y0 > 0, y1 < H)[:, None] * _taper(bw, x0 > 0, x1 < W)[None, :])[..., None]
    field = _unfold(field)

    # ---- geri bükme: s + d(s) = x'i Newton ile çöz. Düz sabit nokta (s = x − d(s)) yalnız |∇d| < 1'de yakınsar;
    # uç dönerken ucun kenarında |∇d| ~2 olur ve harita katlanır (dalgalı çift görüntü). Newton J = I + ∇d ile çözer.
    X, Y = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
    jac = np.dstack([np.gradient(field[..., 0], axis=1), np.gradient(field[..., 0], axis=0),
                     np.gradient(field[..., 1], axis=1), np.gradient(field[..., 1], axis=0)]).astype(np.float32)
    sx, sy = X - field[..., 0], Y - field[..., 1]
    for _ in range(ITERS):
        d = cv2.remap(field, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        g = cv2.remap(jac, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rx, ry = sx + d[..., 0] - X, sy + d[..., 1] - Y
        a, b, c, e = 1.0 + g[..., 0], g[..., 1], g[..., 2], 1.0 + g[..., 3]
        det = np.maximum(a * e - b * c, DET_MIN)
        stx, sty = (e * rx - b * ry) / det, (a * ry - c * rx) / det
        n = np.maximum(np.hypot(stx, sty) / STEP_MAX, 1.0)        # uzak tahminde aşırı adımı kırp
        sx, sy = sx - stx / n, sy - sty / n
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.remap(img, sx + np.float32(x0), sy + np.float32(y0), cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)
    if info is not None:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        # geri haritanın Jacobian determinantı: <= 0 olan yerde görüntü katlanır (yırtılma / çift görüntü)
        jx, jy = np.gradient(sx, axis=1), np.gradient(sy, axis=0)
        det = jx * jy - np.gradient(sx, axis=0) * np.gradient(sy, axis=1)
        d = cv2.remap(field, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        res = np.hypot(sx + d[..., 0] - X, sy + d[..., 1] - Y)    # ters çözümün artığı (px)
        info.update(box=[int(x0), int(y0), int(x1), int(y1)], max_px=round(dmax, 1), ms=ms,
                    det_min=round(float(det.min()), 3), fold_px=int((det <= 0).sum()),
                    res_max=round(float(res.max()), 3))
    return out


def main(argv=None) -> int:
    from backend.flame import REPO_ROOT
    from backend.imio import imwrite
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print("kullanım: python -m backend.photo_warp out/jobs/<id> <görüş> arac=deger ...")
        return 2
    job_dir, view = argv[0], argv[1]
    values = {k: float(v) for k, v in (a.split("=", 1) for a in argv[2:])}
    warp(job_dir, view, values)                           # ilk çağrı: yükleme
    info: dict = {}
    out = warp(job_dir, view, values, info)
    before = _image(_job(job_dir), view)
    x0, y0, x1, y1 = info.get("box", [0, 0, before.shape[1], before.shape[0]])
    pad = 60
    crop = lambda im: im[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    tile = np.concatenate([crop(before), crop(out)], 1)
    name = "_".join(f"{k}{v:+g}" for k, v in values.items()) or "sifir"
    p = REPO_ROOT / "out" / "debug" / f"photo_warp_{Path(job_dir).name}_{view}_{name}.jpg"
    imwrite(p, tile)
    print(info, p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
