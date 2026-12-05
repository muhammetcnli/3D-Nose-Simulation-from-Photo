"""FLAME sablonu icin UV atlasi ve texel rasteri (bir kez calisir).

FLAME 2023 Open pkl'inde UV yok, bu yuzden xatlas ile uretilir.
Cikti: assets/flame/uv.npz
  uv          (Ng, 2) float32   OpenGL duzeni: u saga, v YUKARI (glTF'e yazarken trimesh cevirir)
  faces_uv    (F, 3)  int32     bolunmus vertex indeksleri, ucgen sirasi FLAME 'f' ile ayni
  flame_index (Ng,)   int32     bolunmus vertex -> FLAME vertex
  tex_size    ()      int32
  face_id     (S, S)  int32     texel -> ucgen (-1 = bos). Satir 0 = goruntunun ustu = v=1
  bary        (S, S, 3) float32 texel merkezinin barycentric koordinatlari

Texel (r, c) merkezi: u = (c + 0.5) / S, v = 1 - (r + 0.5) / S.

Kullanim:  python -m backend.uv [--size 2048]
"""
from __future__ import annotations

import argparse
import pickle
import time

import cv2
import numpy as np
import xatlas

from backend import config
from backend.imio import imwrite


def load_template() -> tuple[np.ndarray, np.ndarray, dict]:
    """FLAME sablonu (v_template, f) ve bolge maskeleri. 2023 Open'da chumpy yok, duz pickle yeterli."""
    with open(config.FLAME_PKL, "rb") as fh:
        model = pickle.load(fh, encoding="latin1")
    with open(config.FLAME_MASKS, "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    v = np.asarray(model["v_template"], np.float64)
    f = np.asarray(model["f"], np.int64)
    return v, f, {k: np.asarray(m, np.int64) for k, m in masks.items()}


FACE_SCALE = 2.0      # yuz parcasinin dogrusal doku yogunlugu (kafanin geri kalanina gore)
NOSE_SCALE = 3.0      # burun parcasi: araclar burnu gerdiginde de doku yeterli kalsin


def lscm(v: np.ndarray, f: np.ndarray, pins: tuple[int, int], pin_uv: np.ndarray) -> np.ndarray:
    """Least Squares Conformal Map (Levy 2002). v (n,3), f (m,3) yerel indeksler. Donus: uv (n,2)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n, m = len(v), len(f)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1 = p1 - p0
    nrm = np.cross(e1, p2 - p0)
    area2 = np.linalg.norm(nrm, axis=1)                       # 2 * alan
    ex = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    ey = np.cross(nrm / area2[:, None], ex)
    # ucgenin kendi duzlemindeki 2D koordinatlari (saat yonu tersi, normal disari)
    q = np.stack([np.zeros((m, 2)),
                  np.stack([(e1 * ex).sum(1), np.zeros(m)], 1),
                  np.stack([((p2 - p0) * ex).sum(1), ((p2 - p0) * ey).sum(1)], 1)], 1)
    s = 1.0 / np.sqrt(area2)
    # W_j = q_{j+2} - q_{j+1} (karmasik), satir: sum_j W_j * U_j = 0
    rows, cols, vre, vim = [], [], [], []
    for j in range(3):
        w = q[:, (j + 2) % 3] - q[:, (j + 1) % 3]
        rows.append(np.arange(m))
        cols.append(f[:, j])
        vre.append(w[:, 0] * s)
        vim.append(w[:, 1] * s)
    r, c = np.concatenate(rows), np.concatenate(cols)
    Mre = sp.csr_matrix((np.concatenate(vre), (r, c)), shape=(m, n))
    Mim = sp.csr_matrix((np.concatenate(vim), (r, c)), shape=(m, n))
    A = sp.bmat([[Mre, -Mim], [Mim, Mre]]).tocsc()            # [Re; Im] = A [u; v]
    free = np.setdiff1d(np.arange(n), pins)
    idx_free = np.concatenate([free, free + n])
    idx_pin = np.concatenate([np.asarray(pins), np.asarray(pins) + n])
    x_pin = np.concatenate([pin_uv[:, 0], pin_uv[:, 1]])
    Af, Ap = A[:, idx_free], A[:, idx_pin]
    x = spsolve((Af.T @ Af).tocsc(), -(Af.T @ (Ap @ x_pin)))
    uv = np.zeros((n, 2))
    uv[free, 0], uv[free, 1] = x[:len(free)], x[len(free):]
    uv[list(pins)] = pin_uv
    return uv


def _signed_area(uv: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = uv[f[:, 0]], uv[f[:, 1]], uv[f[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def _area3d(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


def lscm_chart(v: np.ndarray, f: np.ndarray, sel: np.ndarray, density: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Secili ucgenleri tek LSCM parcasi yapar. Ters donen ucgenler (ve 1 halka komsulari) parcadan cikarilir.

    Olcek: parca alaninin %90'inda dogrusal yogunluk >= density (LSCM cikintilari, ornegin burun ucunu, sikistirir).
    Donus: sel (guncel), parca vertex'leri (FLAME), yerel ucgenler, uv.
    """
    sel = sel.copy()
    for _ in range(5):
        fid = np.nonzero(sel)[0]
        fv = np.unique(f[fid])
        loc = np.full(len(v), -1)
        loc[fv] = np.arange(len(fv))
        ff = loc[f[fid]]
        pa, pb = int(np.argmin(v[fv, 0])), int(np.argmax(v[fv, 0]))   # onden gorunuste en sol / en sag
        uvc = lscm(v[fv], ff, (pa, pb), v[fv][[pa, pb]][:, :2])
        bad = _signed_area(uvc, ff) <= 0
        if not bad.any():
            break
        bad_v = np.zeros(len(v), bool)
        bad_v[f[fid[bad]]] = True
        sel &= ~bad_v[f].any(1)
    else:
        raise RuntimeError("LSCM: ters ucgenler giderilemedi")
    a3, auv = _area3d(v[fv], ff), _signed_area(uvc, ff)
    ratio = auv / a3                                          # uv alani / 3D alan
    order = np.argsort(ratio)
    cum = np.cumsum(a3[order]) / a3.sum()
    r10 = ratio[order][np.searchsorted(cum, 0.10)]            # alanin %10'u bu orandan seyrek
    uvc *= density / np.sqrt(r10)
    return sel, fv, ff, uvc


def parametrize_face(v: np.ndarray, f: np.ndarray, masks: dict, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Yuz ve burun ayri LSCM parcalari + kafanin geri kalani xatlas; hepsi xatlas ile tek dokuya paketlenir.

    Yuz FACE_SCALE, burun NOSE_SCALE kat dogrusal yogunluk alir. Dikis burnun ustunden degil tabanindan gecer.
    Donus parametrize() ile ayni.
    """
    def inmask(k):
        m = np.zeros(len(v), bool)
        m[masks[k]] = True
        return m[f].all(1)
    is_nose = inmask("face") & inmask("nose")
    is_face = inmask("face") & ~is_nose
    charts = []
    for sel, dens in ((is_face, FACE_SCALE), (is_nose, NOSE_SCALE)):
        sel, fv, ff, uvc = lscm_chart(v, f, sel, dens)
        charts.append((np.nonzero(sel)[0], fv, ff, uvc))
    in_chart = np.zeros(len(f), bool)
    for fid, *_ in charts:
        in_chart[fid] = True

    # 2) geri kalan: xatlas parcalari (goz kureleri yuz yogunlugunda), dunya olcegine getirilir
    eye = np.zeros(len(v), bool)
    eye[masks["left_eyeball"]] = True
    eye[masks["right_eyeball"]] = True
    is_eye = eye[f].all(1) & ~in_chart
    for fid_x, dens in ((np.nonzero(is_eye)[0], FACE_SCALE), (np.nonzero(~in_chart & ~is_eye)[0], 1.0)):
        rv = np.unique(f[fid_x])
        loc_r = np.full(len(v), -1)
        loc_r[rv] = np.arange(len(rv))
        fr = loc_r[f[fid_x]]
        vmap_r, idx_r, uv_r = xatlas.parametrize(v[rv].astype(np.float32), fr.astype(np.uint32))
        # xatlas ucgen sirasini korumali: idx_r ucgenleri fr ile ayni sirada
        assert np.array_equal(vmap_r[idx_r], fr), "xatlas (geri kalan) ucgen sirasini degistirdi"
        uv_r = uv_r.astype(np.float64)
        uv_r *= dens * np.sqrt(_area3d(v[rv][vmap_r], idx_r).sum() / np.abs(_signed_area(uv_r, idx_r)).sum())
        charts.append((fid_x, rv[vmap_r], idx_r, uv_r))

    # 3) birlesik UV mesh'i (ucgen sirasi FLAME 'f' ile ayni) ve xatlas ile tek dokuya paketleme
    uv_parts, fidx_parts, off = [], [], 0
    faces_all = np.zeros_like(f)
    for fid, fv, ff, uvc in charts:
        faces_all[fid] = ff + off
        uv_parts.append(uvc)
        fidx_parts.append(fv)                                 # bolunmus vertex -> FLAME
        off += len(fv)
    uv_all = np.concatenate(uv_parts)
    fidx_all = np.concatenate(fidx_parts)
    uv_all = (uv_all - uv_all.min(0)) / (uv_all.max() - uv_all.min())      # xatlas'a [0,1] civari ver
    atlas = xatlas.Atlas()
    atlas.add_uv_mesh(uv_all.astype(np.float32), faces_all.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = max(1, round(config.UV_PADDING * size / 2048))
    pack.bilinear = True
    atlas.generate(pack_options=pack)
    vmapping, indices, uvs = atlas[0]
    flame_index = fidx_all[vmapping].astype(np.int32)
    faces_uv = indices.astype(np.int32)
    assert np.array_equal(flame_index[faces_uv], f), "paketleme ucgen sirasini degistirdi"
    # float32 UV'de cok kucuk ucgenler (< 0.1 mm^2, goz / dudak kenari) sifir alana yuvarlanabilir; eski xatlas
    # duzeninde de 12 tane var ve zararsiz. Gorunur boyutta bir ucgen kaybolursa hata.
    degen = _signed_area(uvs.astype(np.float64), faces_uv) == 0
    if (_area3d(v, f)[degen] > 1e-6).any():
        raise RuntimeError("paketlemede 1 mm^2'den buyuk dejenere ucgen")
    return uvs.astype(np.float32), faces_uv, flame_index, atlas.chart_count


def parametrize(v: np.ndarray, f: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """xatlas ile UV atlasi. Donus: uv (Ng,2), faces_uv (F,3), flame_index (Ng,), chart sayisi."""
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = max(1, round(config.UV_PADDING * size / 2048))
    pack.bilinear = True
    pack.bruteForce = False
    atlas.generate(xatlas.ChartOptions(), pack)
    vmapping, indices, uvs = atlas[0]
    flame_index = vmapping.astype(np.int32)
    faces_uv = indices.astype(np.int32)
    # Ucgen sirasi ve topoloji korunmus olmali: araclar ve doku FLAME ucgen indeksini kullanir.
    assert np.array_equal(flame_index[faces_uv], f), "xatlas ucgen sirasini degistirdi"
    return uvs.astype(np.float32), faces_uv, flame_index, atlas.chart_count


def rasterize(uv: np.ndarray, faces_uv: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Her texel merkezi icin ucgen ve barycentric. Ucgen basina bounding box (bir kez calisir)."""
    face_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    # Piksel uzayi: x = u*S, y = (1-v)*S (satir asagi)
    P = np.stack([uv[:, 0] * size, (1.0 - uv[:, 1]) * size], 1).astype(np.float64)
    eps = -1e-7
    for fi, (a, b, c) in enumerate(faces_uv):
        pa, pb, pc = P[a], P[b], P[c]
        x0 = max(int(np.floor(min(pa[0], pb[0], pc[0]) - 0.5)), 0)
        x1 = min(int(np.ceil(max(pa[0], pb[0], pc[0]) - 0.5)), size - 1)
        y0 = max(int(np.floor(min(pa[1], pb[1], pc[1]) - 0.5)), 0)
        y1 = min(int(np.ceil(max(pa[1], pb[1], pc[1]) - 0.5)), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        v0, v1 = pb - pa, pc - pa
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        dx, dy = xs - pa[0], ys - pa[1]
        l1 = (dx * v1[1] - v1[0] * dy) / den
        l2 = (v0[0] * dy - dx * v0[1]) / den
        l0 = 1.0 - l1 - l2
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        if not inside.any():
            continue
        rr, cc = np.nonzero(inside)
        rr += y0
        cc += x0
        free = face_id[rr, cc] < 0
        rr, cc = rr[free], cc[free]
        face_id[rr, cc] = fi
        sel = inside.nonzero()
        bary[rr, cc] = np.stack([l0[sel], l1[sel], l2[sel]], 1)[free]
    return face_id, bary


def face_regions(f: np.ndarray, masks: dict) -> np.ndarray:
    """Ucgen basina bolge etiketi: 0 diger, 1 yuz, 2 burun, 3 goz kuresi."""
    lab = np.zeros(len(f), np.int8)
    for key, val in (("face", 1), ("nose", 2)):
        inm = np.zeros(f.max() + 1, bool)
        inm[masks[key]] = True
        lab[inm[f].all(1)] = val
    eye = np.zeros(f.max() + 1, bool)
    eye[masks["left_eyeball"]] = True
    eye[masks["right_eyeball"]] = True
    lab[eye[f].all(1)] = 3
    return lab


REGION_BGR = {0: (170, 170, 170), 1: (150, 190, 230), 2: (40, 40, 220), 3: (220, 150, 60)}


def draw_layout(uv: np.ndarray, faces_uv: np.ndarray, regions: np.ndarray, size: int) -> np.ndarray:
    """UV adalari: bolgeye gore dolgu + ince kenar cizgileri."""
    img = np.full((size, size, 3), 255, np.uint8)
    P = np.stack([uv[:, 0] * size, (1.0 - uv[:, 1]) * size], 1)
    pts = np.round(P[faces_uv] * 16).astype(np.int32)  # 4 bit alt piksel hassasiyeti
    for lab, col in REGION_BGR.items():
        sel = pts[regions == lab]
        if len(sel):
            cv2.fillPoly(img, list(sel), col, lineType=cv2.LINE_AA, shift=4)
    cv2.polylines(img, list(pts), True, (60, 60, 60), 1, lineType=cv2.LINE_AA, shift=4)
    return img


def render_checker(v: np.ndarray, f: np.ndarray, uv: np.ndarray, faces_uv: np.ndarray,
                   views=("front", "right45", "right90", "bottom"), n_checks: int = 48, size: int = 512) -> np.ndarray:
    """Dama tahtasi dokulu mesh render'lari (yan yana). UV bozulmasini gozle kontrol icin."""
    from backend import render
    tiles = []
    for name in views:
        hit = render.raycast(v, f, render.camera(name, size))
        fid = hit["face_id"]
        ok = fid >= 0
        tuv = np.zeros(fid.shape + (2,))
        corners = uv[faces_uv[fid[ok]]]                      # (N,3,2)
        tuv[ok] = (corners * hit["bary"][ok][:, :, None]).sum(1)
        chk = ((np.floor(tuv[..., 0] * n_checks) + np.floor(tuv[..., 1] * n_checks)) % 2).astype(np.float64)
        base = np.where(chk[..., None] > 0, (235, 235, 235), (70, 110, 200)) / 255.0
        img = base * render.shade(hit)[..., None]
        img[~ok] = 1.0
        tile = (img * 255).astype(np.uint8)
        cv2.putText(tile, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        tiles.append(tile)
    return np.concatenate(tiles, 1)


def texel_density(v: np.ndarray, f: np.ndarray, face_id: np.ndarray, regions: np.ndarray) -> dict:
    """Bolge basina mm^2 basina texel sayisi."""
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) * 1e6
    counts = np.bincount(face_id[face_id >= 0], minlength=len(f))
    out = {}
    for name, lab in (("yuz", 1), ("burun", 2), ("goz", 3), ("diger", 0)):
        sel = regions == lab
        out[name] = counts[sel].sum() / max(area[sel].sum(), 1e-9)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", type=int, default=config.TEX_SIZE)
    ap.add_argument("--xatlas-only", action="store_true", help="yuz parcasi olmadan (eski duzen)")
    args = ap.parse_args()
    S = args.size
    config.DEBUG.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    v, f, masks = load_template()
    if args.xatlas_only:
        uv, faces_uv, flame_index, charts = parametrize(v, f, S)
    else:
        try:
            uv, faces_uv, flame_index, charts = parametrize_face(v, f, masks, S)
        except Exception as e:                                # bir onceki yonteme don
            print(f"yuz parcasi basarisiz ({e}); sadece xatlas")
            uv, faces_uv, flame_index, charts = parametrize(v, f, S)
    t1 = time.perf_counter()
    face_id, bary = rasterize(uv, faces_uv, S)
    t2 = time.perf_counter()
    np.savez(config.UV_NPZ, uv=uv, faces_uv=faces_uv, flame_index=flame_index,
             tex_size=np.int32(S), face_id=face_id, bary=bary)
    t3 = time.perf_counter()

    regions = face_regions(f, masks)
    imwrite(config.DEBUG / "uv_layout.png", draw_layout(uv, faces_uv, regions, S))
    imwrite(config.DEBUG / "uv_checker.png", render_checker(v, f, uv, faces_uv))
    t4 = time.perf_counter()

    dens = texel_density(v, f, face_id, regions)
    print(f"Ng={len(uv)} (FLAME 5023, +{len(uv) - len(v)} dikis kopyasi), ucgen={len(faces_uv)}, chart={charts}")
    print(f"doku {S}^2, dolu texel %{100 * (face_id >= 0).mean():.1f}")
    print("texel/mm^2: " + ", ".join(f"{k} {d:.1f}" for k, d in dens.items()))
    print(f"sure: xatlas {t1 - t0:.1f} sn, raster {t2 - t1:.1f} sn, kayit {t3 - t2:.1f} sn, debug {t4 - t3:.1f} sn")
    print(f"yazildi: {config.UV_NPZ}, {config.DEBUG / 'uv_layout.png'}, {config.DEBUG / 'uv_checker.png'}")


if __name__ == "__main__":
    main()
