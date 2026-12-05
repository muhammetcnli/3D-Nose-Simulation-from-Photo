"""Kişiye özgü burun: FLAME fit'inin burun bölgesine serbest ofset δ (docs/ARCHITECTURE.md 5 nose.py, roadmap M3).

    python -m backend.nose data/test-biz/<kisi>     # preprocess + fit + nose, out/debug/nose_<kisi>_<görüş>.jpg

FLAME'in şekil uzayı (β, 100 boyut) burnun profilini tam veremiyor (ör. Eren'de 90°'de 14–16 px fark).
Burada yalnız burun bölgesi serbest bırakılır:
- bölge: FLAME burun maskesi ∪ nasion–subnasale orta hat şeridi (maske ikisine de ulaşmıyor), çevresinde
  3 halkalık yumuşak geçiş (ağırlık 0.75 / 0.5 / 0.25, dışı sabit: dikiş olmaz)
- ±90° profil kaybı: burun yüzeyinden yoğun örnekler kameraya projekte edilir, her satırda yumuşak max
  (logsumexp) fotoğraftaki siluetin en dış x'i ile karşılaştırılır (nasion → subnasale satırları)
- ön / 45° landmark kaybı: fit ile aynı Huber, burun noktaları ×3 (45° görüşler burun derinliğini üçgenler)
- düzenlileştirme: δ'nın Laplacian'ı (pürüzsüz), ‖δ‖² (görülmeyen yerde FLAME'de kal), sol-sağ simetri
Kameralar fit'teki gibi sabit kalır.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from backend.flame import get_flame

# ------------------------------------------------------------------ ayarlar
STEPS = 100
LR = 2e-4                     # m / adım (Adam)
FALLOFF = (0.75, 0.5, 0.25)   # çekirdeğin dışındaki halkaların ağırlığı
SAMPLE_LEVEL = 4              # üçgen başına barycentric ızgara: (n+1)(n+2)/2 = 15 nokta
STRIP_HALF_WIDTH = 0.006      # m: orta hat şeridinin yarı genişliği
ROW_STEP = 2                  # px: profil satır aralığı
TAU = 0.5                     # px: soft-max sıcaklığı
ROW_SIGMA = 1.5               # px: satır çekirdeği
CAND_MARGIN = 30.0            # px: siluete bu kadar yakın örnekler aday (δ birkaç mm, ~15 px)
SIGMA_PROF = 1.5              # px: profil gürültüsü (segmentasyon ~1 px)
PROF_WEIGHT = 1.0
SIGMA_LMK = 4.0               # fit.SIGMA ile aynı ölçek (1000 px'lik yüzde px)
NOSE_WEIGHT = 3.0
LAMBDA_LAP = 10.0             # mm cinsinden δ Laplacian'ı
LAMBDA_DELTA = 0.02           # mm² başına
LAMBDA_SYM = 1.0


@dataclass
class NoseResult:
    vertices: np.ndarray                         # (5023, 3) δ eklenmiş
    delta: np.ndarray                            # (5023, 3) m
    silhouette_err_px: dict = field(default_factory=dict)      # görüş → (önce, sonra) ortalama |fark|
    silhouette_err_mm: dict = field(default_factory=dict)      # görüş → (önce, sonra), burun ucu derinliğinde
    landmark_err_px: dict = field(default_factory=dict)        # görüş → (önce, sonra) burun landmark'ları
    max_delta_mm: float = 0.0
    timings: dict = field(default_factory=dict)

    @property
    def silhouette_err_mm_mean(self) -> float | None:
        v = [b for _, b in self.silhouette_err_mm.values()]
        return float(np.mean(v)) if v else None


def _region(fl, refs) -> tuple[np.ndarray, np.ndarray]:
    """Serbest vertex'ler ve ağırlıkları (5023,) 0..1."""
    v = fl.v_template
    y_top = v[refs["nasion"], 1] + 0.003
    y_bot = v[refs["subnasale"], 1] - 0.002
    strip = (np.abs(v[:, 0]) < STRIP_HALF_WIDTH) & (v[:, 1] < y_top) & (v[:, 1] > y_bot) & (v[:, 2] > 0.03)
    core = np.zeros(len(v), bool)
    core[fl.masks["nose"]] = True
    core |= strip
    w = core.astype(np.float64)
    sel = core.copy()
    for a in FALLOFF:
        ring = np.zeros(len(v), bool)
        ring[fl.dilate(np.flatnonzero(sel), 1)] = True
        ring &= ~sel
        w[ring] = a
        sel |= ring
    return np.flatnonzero(sel), w


def _mirror_map(v: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """idx'teki her vertex için şablonda (−x, y, z)'ye en yakın vertex; 1 mm'den uzaksa eşsiz."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(v).query(v[idx] * np.array([-1.0, 1, 1]))
    return j, d < 1e-3


def _laplacian(fl, idx: np.ndarray):
    """Uniform graf Laplacian'ı, idx satırları (komşular bölge dışındaysa δ = 0 sayılır)."""
    import scipy.sparse as sp
    A = fl.vertex_adjacency()[idx]                              # (n, 5023)
    deg = np.asarray(A.sum(1)).ravel()
    L = sp.diags(1.0 / np.maximum(deg, 1)) @ A
    return L.tocoo()


def _sample_faces(fl, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bölge (+2 sabit halka) üçgenlerinde barycentric ızgara: (üçgen indeksi, ağırlık)."""
    big = np.zeros(len(fl.v_template), bool)
    big[fl.dilate(sel, 2)] = True
    fidx = np.flatnonzero(big[fl.faces].all(1))
    n = SAMPLE_LEVEL
    bc = np.array([(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)])
    return np.repeat(fidx, len(bc)), np.tile(bc, (len(fidx), 1))


def _profile_rows(view) -> tuple[np.ndarray, np.ndarray] | None:
    """nasion → subnasale satırları ve gözlenen "dışarı" koordinatı (büyük = burun yönü)."""
    pp = view.profile_points or {}
    if view.profile is None or not {"nasion", "subnasale"} <= pp.keys():
        return None
    y0, y1 = int(round(pp["nasion"][1])), int(round(pp["subnasale"][1]))
    ys = np.arange(y0, y1 + 1, ROW_STEP)
    x = view.profile[ys]
    ok = ~np.isnan(x)
    if ok.sum() < 10:
        return None
    o = -x[ok] if view.facing_left else x[ok]
    return ys[ok].astype(np.float64), o.astype(np.float64)


def refine(views: dict, res, steps: int = STEPS, verbose: bool = False) -> NoseResult:
    """views: preprocess görüşleri, res: fit.FitResult. Kameralar res'teki gibi kalır."""
    import torch
    from backend.fit import _Adam, _load_refs

    t0 = time.perf_counter()
    fl = get_flame()
    refs = _load_refs()
    dt = torch.float32
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)

    sel, w = _region(fl, refs)
    V0 = T(res.vertices.astype(np.float64))
    W = T(w[sel])[:, None]
    sel_t = torch.as_tensor(sel)
    mir, mir_ok = _mirror_map(fl.v_template, sel)
    pos = -np.ones(len(fl.v_template), np.int64)
    pos[sel] = np.arange(len(sel))
    mir_loc = pos[mir]
    mir_ok &= mir_loc >= 0
    S = T([-1.0, 1.0, 1.0])
    Lc = _laplacian(fl, sel)
    L_rows, L_cols, L_vals = torch.as_tensor(Lc.row).long(), torch.as_tensor(Lc.col).long(), T(Lc.data)
    f_idx, f_bc = _sample_faces(fl, sel)
    tri = torch.as_tensor(fl.faces[f_idx])
    bc = T(f_bc)

    d = torch.zeros(len(sel), 3, dtype=dt, requires_grad=True)

    def verts():
        return V0.index_add(0, sel_t, W * d)

    cams = {n: (T(res.K[k]), T(res.R[k]), T(res.t[k])) for k, n in enumerate(res.view_names)}

    def project(n, X):
        K, R, t = cams[n]
        xc = X @ R.T + t
        return xc[..., :2] / xc[..., 2:3] * torch.stack([K[0, 0], K[1, 1]]) + K[:2, 2]

    # landmark gözlemleri: yalnız üçgeni bölgeye değen noktalar (diğerleri δ'dan etkilenmez)
    in_sel = np.zeros(len(fl.v_template), bool)
    in_sel[sel] = True
    lmk_use = in_sel[fl.lmk_vert_idx].any(1)
    lmk_tri = torch.as_tensor(fl.lmk_vert_idx[lmk_use])
    lmk_b = T(fl.lmk_b_coords[lmk_use])
    lmk_w = T(np.where(fl.lmk_is_nose[lmk_use], NOSE_WEIGHT, 1.0))
    lmk_obs, lmk_scale = {}, {}
    for n in res.view_names:
        v = views[n]
        if v.lmk_ok:
            L = v.landmarks[fl.lmk_mp_index, :2]
            lmk_obs[n] = T(L[lmk_use])
            lmk_scale[n] = 1000.0 / float(np.linalg.norm(L.max(0) - L.min(0))) / SIGMA_LMK

    prof, cand = {}, {}
    with torch.no_grad():
        P0 = (V0[tri] * bc[..., None]).sum(1)
    for n in res.view_names:
        r = _profile_rows(views[n])
        if r is None:
            continue
        sgn = -1.0 if views[n].facing_left else 1.0
        prof[n] = (T(r[0]), T(r[1]), sgn)
        # aday örnekler: satır aralığında ve o satırın siluetine CAND_MARGIN'den yakın (hız: 30 bin → birkaç bin)
        with torch.no_grad():
            uv = project(n, P0).numpy()
        o, y = sgn * uv[:, 0], uv[:, 1]
        ys = r[0]
        inband = (y > ys.min() - 4 * ROW_SIGMA) & (y < ys.max() + 4 * ROW_SIGMA)
        row = np.clip(np.searchsorted(ys, y), 0, len(ys) - 1)
        rmax = np.full(len(ys), -np.inf)
        np.maximum.at(rmax, row[inband], o[inband])
        keep = inband & (o > rmax[row] - CAND_MARGIN)
        cand[n] = (tri[torch.as_tensor(keep)], bc[torch.as_tensor(keep)])

    def silhouette(n, V):
        ys, _, sgn = prof[n]
        ctri, cbc = cand[n]
        P = (V[ctri] * cbc[..., None]).sum(1)
        uv = project(n, P)
        o, y = sgn * uv[:, 0], uv[:, 1]
        z = o[None, :] / TAU - (y[None, :] - ys[:, None]) ** 2 / (2 * ROW_SIGMA ** 2)
        return TAU * torch.logsumexp(z, dim=1)

    def huber(e):
        return torch.nn.functional.huber_loss(e, torch.zeros_like(e), reduction="none", delta=1.0)

    def loss_fn():
        V = verts()
        total = 0.0
        for n, o in lmk_obs.items():
            X = (V[lmk_tri] * lmk_b[..., None]).sum(-2)
            e = (project(n, X) - o) * lmk_scale[n]
            total = total + 0.5 * (huber(e).sum(-1) * lmk_w).sum()
        for n, (ys, obs, _) in prof.items():
            total = total + PROF_WEIGHT * 0.5 * huber((silhouette(n, V) - obs) / SIGMA_PROF).sum()
        dmm = W * d * 1000.0
        lap = dmm - torch.zeros_like(dmm).index_add(0, L_rows, L_vals[:, None] * _gather(dmm, L_cols, pos))
        total = total + 0.5 * LAMBDA_LAP * (lap ** 2).sum() + 0.5 * LAMBDA_DELTA * (dmm ** 2).sum()
        ok = torch.as_tensor(mir_ok)
        sym = dmm[ok] - dmm[torch.as_tensor(mir_loc[mir_ok])] * S
        total = total + 0.5 * LAMBDA_SYM * (sym ** 2).sum()
        return total

    pos_t = torch.as_tensor(pos)

    def _gather(dmm, cols, _pos):
        loc = pos_t[cols]
        out = torch.zeros(len(cols), 3, dtype=dt)
        m = loc >= 0
        out[m] = dmm[loc[m]]
        return out

    def errors(V):
        sil, lmk = {}, {}
        with torch.no_grad():
            for n, (ys, obs, _) in prof.items():
                sil[n] = float((silhouette(n, V) - obs).abs().mean())
            for n, o in lmk_obs.items():
                X = (V[lmk_tri] * lmk_b[..., None]).sum(-2)
                e = (project(n, X) - o).norm(dim=-1)
                lmk[n] = float(e[torch.as_tensor(fl.lmk_is_nose[lmk_use])].mean())
        return sil, lmk

    sil0, lmk0 = errors(V0)
    t1 = time.perf_counter()
    opt = _Adam([{"params": [d], "lr": LR}])
    for i in range(steps):
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        opt.step()
        if verbose and (i % 50 == 0 or i == steps - 1):
            print(f"  burun {i:4d} kayıp {loss.item():10.2f}")
    t2 = time.perf_counter()

    with torch.no_grad():
        V = verts()
        delta = (V - V0).numpy()
    sil1, lmk1 = errors(V)
    mm = {}
    for n in prof:
        K, R, t = res.K[res.view_names.index(n)], res.R[res.view_names.index(n)], res.t[res.view_names.index(n)]
        z = float((res.vertices[refs["pronasale"]] @ R.T + t)[2])
        mm[n] = (sil0[n] * z / K[0, 0] * 1000, sil1[n] * z / K[0, 0] * 1000)
    return NoseResult(
        vertices=V.numpy().astype(np.float32), delta=delta.astype(np.float32),
        silhouette_err_px={n: (sil0[n], sil1[n]) for n in prof}, silhouette_err_mm=mm,
        landmark_err_px={n: (lmk0[n], lmk1[n]) for n in lmk0},
        max_delta_mm=float(np.linalg.norm(delta, axis=1).max() * 1000),
        timings={"setup": t1 - t0, "optimize": t2 - t1})


# ------------------------------------------------------------------ debug
def debug_overlay(view, res, k: int, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Profil görüşü: gözlenen siluet (yeşil), FLAME (mavi), burun sonrası (kırmızı). Diğerleri: burun landmark'ları."""
    import cv2
    from backend.fit import _load_refs
    fl = get_flame()
    img = cv2.cvtColor(view.image, cv2.COLOR_RGB2BGR).copy()
    K, R, t = res.K[k].astype(np.float64), res.R[k].astype(np.float64), res.t[k].astype(np.float64)

    def proj(X):
        p = X @ R.T + t
        return (p @ K.T)[:, :2] / p[:, 2:3]

    rows = _profile_rows(view)
    if rows is not None:
        ys, _ = rows
        sel, _w = _region(fl, _load_refs())
        f_idx, f_bc = _sample_faces(fl, sel)
        for V, col in ((before, (255, 120, 0)), (after, (0, 0, 255))):
            P = (V.astype(np.float64)[fl.faces[f_idx]] * f_bc[..., None]).sum(1)
            uv = proj(P)
            sgn = -1.0 if view.facing_left else 1.0
            pts = []
            for y in ys:
                m = np.abs(uv[:, 1] - y) < 1.5
                if m.any():
                    pts.append((sgn * (sgn * uv[m, 0]).max(), y))
            cv2.polylines(img, [np.int32(pts)], False, col, 2, cv2.LINE_AA)
        obs = np.stack([view.profile[ys.astype(int)], ys], 1)
        cv2.polylines(img, [np.int32(obs)], False, (0, 220, 0), 2, cv2.LINE_AA)
        c = obs.mean(0)
    else:
        L = view.landmarks[fl.lmk_mp_index, :2][fl.lmk_is_nose]
        for V, col in ((before, (255, 120, 0)), (after, (0, 0, 255))):
            P = proj(fl.landmarks_3d(V.astype(np.float64))[fl.lmk_is_nose])
            for p in P:
                cv2.circle(img, tuple(np.int32(p)), 3, col, -1)
        for p in L:
            cv2.circle(img, tuple(np.int32(p)), 3, (0, 220, 0), -1)
        c = L.mean(0)
    h = 260
    x0, y0 = int(max(c[0] - h, 0)), int(max(c[1] - h, 0))
    crop = img[y0:y0 + 2 * h, x0:x0 + 2 * h]
    return cv2.resize(crop, (2 * h, 2 * h)) if crop.size else img


def main(argv=None) -> int:
    import sys
    from pathlib import Path

    import cv2
    from backend.fit import fit
    from backend.imio import imwrite
    from backend.preprocess import find_views, get_preprocessor
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = sys.argv[1:] if argv is None else argv
    verbose = "-v" in argv
    dirs = [a for a in argv if not a.startswith("-")]
    if not dirs:
        print("kullanım: python -m backend.nose data/test-biz/<kisi> [...] [-v]")
        return 2
    pre = get_preprocessor()
    for dname in dirs:
        dname = Path(dname)
        pr = pre.run(find_views(dname))
        if pr.fatal:
            print(f"== {dname.name}: {pr.fatal}")
            continue
        res = fit(pr.views)
        nr = refine(pr.views, res, verbose=verbose)
        print(f"\n== {dname.name}: burun {nr.timings['setup']:.2f} + {nr.timings['optimize']:.2f} sn, "
              f"en büyük ofset {nr.max_delta_mm:.1f} mm")
        for n, (a, b) in nr.silhouette_err_px.items():
            ma, mb = nr.silhouette_err_mm[n]
            print(f"   {n:8s} profil siluet farkı {a:5.2f} → {b:5.2f} px  ({ma:.2f} → {mb:.2f} mm)")
        for n, (a, b) in nr.landmark_err_px.items():
            print(f"   {n:8s} burun landmark hatası {a:5.2f} → {b:5.2f} px")
        tiles = [debug_overlay(pr.views[n], res, k, res.vertices, nr.vertices) for k, n in enumerate(res.view_names)]
        imwrite(Path("out/debug") / f"nose_{dname.name}.jpg", np.hstack(tiles))
        _ = cv2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
