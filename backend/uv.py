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
    args = ap.parse_args()
    S = args.size
    config.DEBUG.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    v, f, masks = load_template()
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
