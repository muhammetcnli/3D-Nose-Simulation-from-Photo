"""FLAME'i çok görüşlü fotoğraflara oturtma (docs/ARCHITECTURE.md 5, roadmap M1).

    python -m backend.fit data/test-biz/eren      # preprocess + fit, out/<kisi>/fit.npz + out/debug/fit_<kisi>_<view>.jpg

Akış:
1. Ön / 45° görüşler: MediaPipe'ın embedding'deki 105 noktası ile PnP (OpenCV) → R_i, t_i başlangıcı.
2. Rijit aşama: görüş başına dönüş (başlangıca göre axis-angle), öteleme ve ortak odak düzeltmesi.
3. ±90° görüşler: MediaPipe tam profilde çalışmaz; preprocess'in profil noktaları (pronasale, nasion,
   subnasale, labrale_sup, glabella) FLAME orta hat vertex'leriyle eşlenir. Bu 5 nokta neredeyse bir doğru
   üzerinde olduğundan kameranın eğimini (başın öne/arkaya eğilmesi) iyi belirlemez; bıyık, kaş gibi
   ayrıntılar onu ~25° saptırıyordu (kulak yanlış yere düşüyordu). Bu yüzden kamera "ön kameraya göre
   yalnız dikey eksen etrafında dönmüş" önseliyle başlar ve öyle kalmaya zorlanır (45° görüşler de böyle).
4. Şekil aşaması: β (100), ψ (50) + tüm kameralar birlikte. Burun noktaları x3, görünmeyen taraftaki
   noktalar düşük ağırlık, profil noktaları ayrıca. Önseller: standart normal β, daha sıkı ψ.
   Yanak/çene hattı: MediaPipe'ın oval noktaları FLAME yüz maskesinin dış sınır eğrisine kayan nokta-eğri
   mesafesiyle bağlanır (ön görüşte hepsi; 45°'de yakın taraf + çene, uzak taraf kapalı olduğundan yok).
   Bu olmadan çene altı serbest kalıyor, gerçek çene kenarı dokuda modelin boynuna düşüyordu.

Kayıp, MAP biçiminde: 0.5·Σ huber(e/σ) + 0.5·λβ‖β‖² + 0.5·λψ‖ψ‖² + odak önseli.
e = piksel hatası × 1000 / yüz boyutu (px), yani "1000 px'lik yüzde piksel" cinsinden.
Mesh hep kanonik kalır (metre, +Y yukarı, +Z ileri, +X kişinin solu); baş pozu kameralara yazılır.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from backend.flame import ASSETS, N_EXPR, N_SHAPE, REPO_ROOT, get_flame

# ------------------------------------------------------------------ ayarlar
STEPS_RIGID = 150
STEPS_SHAPE = 300
SIGMA = 4.0                 # landmark gürültüsü, 1000 px'lik yüzde px (1600 px fotoğrafta ~2 px)
NOSE_WEIGHT = 3.0
LAMBDA_BETA = 1.0           # β ~ N(0, 1)
LAMBDA_PSI = 4.0            # nötr ifade beklenir
LAMBDA_FOCAL = 100.0        # log f düzeltmesi ~ N(0, 0.1²): EXIF güvenilir
PROFILE_WEIGHTS = {"pronasale": 1.0, "subnasale": 1.0, "nasion": 0.7, "labrale_sup": 0.3, "glabella": 0.3}
PROFILE_POINT_SCALE = 3.0   # bir profil noktası kaç landmark değerinde (5 nokta, 105'e karşı)
PROFILE_TILT_SIGMA_DEG = 8.0  # ±90° kamerası: ön kameraya göre dikey eksen dışındaki dönüş ~ N(0, 8°)
PROFILE_YAW_SIGMA_DEG = 10.0  # ve dikey eksen etrafındaki dönüş ~ N(±90°, 10°): orta hat noktaları yaw'ı
                              # neredeyse hiç belirlemez; serbest kalınca burun çıkıntısı farkını emiyordu
INTERCANTHAL_RANGE_MM = (28.0, 38.0)
# Yüz ovali (yanak + çene hattı): MediaPipe'ın oval noktaları FLAME gömmesinde yok. Bunlar FLAME yüz maskesinin
# dış sınırına (kulak önünden çene altına giden eğri) eşlenir; nokta eğri boyunca kayabilir (en yakın parça).
OVAL_PAIRS = ((234, 454), (93, 323), (132, 361), (58, 288), (172, 397), (136, 365), (150, 379), (149, 378),
              (176, 400), (148, 377))   # (kişinin sağı, solu), elmacık hizasından çeneye; alın/şakak saç yüzünden yok
OVAL_CHIN = 152
OVAL_FAR_VISIBLE = 2        # 45°'de uzak taraftan yalnız çeneye en yakın 2 nokta görünür, gerisi kapalı (tahmin)
OVAL_OBLIQUE_SIN = 0.34     # kamera yönü orta düzlemden ~20°'den fazla ayrılınca görüş "eğik" sayılır
OVAL_Y_TOP = 0.03           # eğrinin üst ucu (m, şablonda): göz hizası; 234/454 bunun altında kalır
SIGMA_OVAL = 6.0            # oval noktaları iç landmark'lardan gürültülü (sakal, gölge)
OVAL_WEIGHT = 1.0


def _rodrigues(r):
    """axis-angle (..., 3) → dönüş matrisi (..., 3, 3), torch, türevlenebilir."""
    import torch
    theta = torch.sqrt((r * r).sum(-1, keepdim=True) + 1e-12)
    k = r / theta
    kx, ky, kz = k.unbind(-1)
    z = torch.zeros_like(kx)
    Kx = torch.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], -1).reshape(*r.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand_as(Kx)
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return eye + s * Kx + (1 - c) * (Kx @ Kx)


def _rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _scale_shift_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
    """En küçük kareler, dönüşsüz: dst ≈ s·src + m."""
    ms, md = src.mean(0), dst.mean(0)
    s = float(((src - ms) * (dst - md)).sum() / ((src - ms) ** 2).sum())
    return s, md - s * ms


class _Adam:
    """torch.optim.Adam ile aynı güncelleme. torch.optim ilk kurulumda torch._dynamo'yu yüklüyor (~4 sn)."""

    def __init__(self, groups, betas=(0.9, 0.999), eps=1e-8):
        self.groups = [(list(g["params"]), g["lr"]) for g in groups]
        self.b1, self.b2, self.eps, self.k = betas[0], betas[1], eps, 0
        self.state = {}

    def zero_grad(self):
        for ps, _ in self.groups:
            for p in ps:
                p.grad = None

    def step(self):
        import torch
        self.k += 1
        c1, c2 = 1 - self.b1 ** self.k, 1 - self.b2 ** self.k
        with torch.no_grad():
            for ps, lr in self.groups:
                for p in ps:
                    if p.grad is None:
                        continue
                    if id(p) not in self.state:
                        self.state[id(p)] = (torch.zeros_like(p), torch.zeros_like(p))
                    m, v = self.state[id(p)]
                    m.mul_(self.b1).add_(p.grad, alpha=1 - self.b1)
                    v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
                    p.sub_(lr / c1 * m / ((v / c2).sqrt() + self.eps))


_OVAL_CURVE = None


def _oval_curve() -> tuple[np.ndarray, int]:
    """FLAME yüz maskesinin dış sınır halkasının y < OVAL_Y_TOP kısmı, sıralı (kişinin sağ şakağından çeneden
    geçip sol şakağına). İkinci değer çene ortasındaki vertex'in eğrideki sırası."""
    global _OVAL_CURVE
    if _OVAL_CURVE is not None:
        return _OVAL_CURVE
    fl = get_flame()
    v = fl.v_template
    inside = np.zeros(len(v), bool)
    inside[fl.masks["face"]] = True
    F = fl.faces[inside[fl.faces].all(1)]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    nb: dict[int, list] = {}
    for a, b in u[c == 1]:                       # tek üçgene ait kenar = sınır (dış halka + göz, burun, ağız delikleri)
        nb.setdefault(int(a), []).append(int(b))
        nb.setdefault(int(b), []).append(int(a))
    loops, seen = [], set()
    for s in nb:
        if s in seen:
            continue
        loop, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = [x for x in nb[cur] if x != prev and x not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    loop = np.array(max(loops, key=lambda l: np.ptp(v[l, 0])))         # dış halka en geniş olan
    loop = np.roll(loop, -int(np.argmax(v[loop, 1])))                   # tepeden başla
    if v[loop[len(loop) // 4], 0] > 0:                                  # önce kişinin sağına (x < 0) in
        loop = np.concatenate([loop[:1], loop[1:][::-1]])
    keep = np.flatnonzero(v[loop, 1] < OVAL_Y_TOP)
    curve = loop[keep[0]: keep[-1] + 1]
    low = np.flatnonzero(v[curve, 1] < v[curve, 1].min() + 0.02)       # çene altı; orta hatta en yakını
    chin = int(low[np.argmin(np.abs(v[curve[low], 0]))])
    _OVAL_CURVE = (curve, chin)
    return _OVAL_CURVE


def _oval_points(R: np.ndarray, t: np.ndarray, front: bool) -> list[tuple[int, str]]:
    """Görüşte kullanılacak oval noktaları: (MediaPipe indeksi, eğri yarısı 'r' / 'l' / 'c').
    Ön görüş: hepsi. Eğik görüş: yakın taraf + çene ucu + uzak taraftan çeneye en yakın OVAL_FAR_VISIBLE nokta."""
    C = -R.T @ t                                                        # kamera merkezi, model ekseninde
    oblique = not front and abs(C[0]) / (np.linalg.norm(C) + 1e-12) > OVAL_OBLIQUE_SIN
    pts = [(OVAL_CHIN, "c")]
    for i, (a, b) in enumerate(OVAL_PAIRS):
        far_ok = i >= len(OVAL_PAIRS) - OVAL_FAR_VISIBLE
        if not oblique or C[0] < 0 or far_ok:        # kamera kişinin sağında (x < 0) ise sağ taraf yakın
            pts.append((a, "r"))
        if not oblique or C[0] > 0 or far_ok:
            pts.append((b, "l"))
    return pts


def _load_refs() -> dict[str, int]:
    p = ASSETS / "nose_refs.json"
    if p.exists():
        return {k: int(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
    from backend import tools  # Eren: şablonda referansları bulur
    fl = get_flame()
    return tools.find_refs_template(fl.v_template, fl.masks, tools.template_landmarks(fl.v_template, fl.faces))


@dataclass
class FitResult:
    vertices: np.ndarray                 # (5023, 3) β, ψ ile; nose.py burun offset'ini ekler
    beta: np.ndarray
    psi: np.ndarray
    view_names: list
    K: np.ndarray                        # (V, 3, 3)
    R: np.ndarray                        # (V, 3, 3) model → kamera
    t: np.ndarray                        # (V, 3)
    reproj_px: np.ndarray                # (V,) ortalama landmark / profil noktası hatası, piksel
    intercanthal_mm: float
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    oval_px: np.ndarray | None = None    # (V,) yanak/çene ovali noktalarının model eğrisine ortalama uzaklığı (px), profilde nan


def fit(views: dict, steps_rigid: int = STEPS_RIGID, steps_shape: int = STEPS_SHAPE,
        device: str = "cpu", verbose: bool = False) -> FitResult:
    """views: preprocess.PreprocessResult.views (ad → ViewData)."""
    import torch

    t_start = time.perf_counter()
    timings = {}
    warnings: list[str] = []
    fl = get_flame()
    refs = _load_refs()
    dt = torch.float32

    lmk_views = [n for n, v in views.items() if v.lmk_ok]
    prof_views = [n for n, v in views.items() if not v.lmk_ok and len(getattr(v, "profile_points", {}) or {}) >= 3]
    if "front" not in lmk_views:
        raise ValueError("fit: ön görüşte landmark yok")
    names = lmk_views + prof_views

    # ---- yalnız gereken vertex'ler (hız): landmark üçgenleri + profil referansları + göz köşeleri + oval eğrisi
    prof_keys = [k for k in PROFILE_WEIGHTS if k in refs]
    curve, chin = _oval_curve()
    need = np.unique(np.concatenate([fl.lmk_vert_idx.ravel(),
                                     [refs[k] for k in prof_keys], [refs["en_l"], refs["en_r"]], curve]))
    loc = {int(g): i for i, g in enumerate(need)}
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
    v0 = T(fl.v_template[need])
    S = T(fl.shapedirs[need])
    E = T(fl.exprdirs[need])
    lmk_tri = torch.as_tensor(np.vectorize(loc.get)(fl.lmk_vert_idx), device=device)
    lmk_b = T(fl.lmk_b_coords)
    prof_loc = {k: loc[refs[k]] for k in prof_keys}
    curve_loc = torch.as_tensor([loc[int(g)] for g in curve], device=device)
    halves = {"r": np.arange(0, min(chin + 3, len(curve))),            # çene ucunu biraz aşar: nokta kayabilsin
              "l": np.arange(max(chin - 2, 0), len(curve)),
              "c": np.arange(max(chin - 6, 0), min(chin + 7, len(curve)))}

    beta = torch.zeros(N_SHAPE, dtype=dt, device=device, requires_grad=True)
    psi = torch.zeros(N_EXPR, dtype=dt, device=device, requires_grad=True)

    def verts_sub():
        return v0 + torch.einsum("vck,k->vc", S, beta) + torch.einsum("vck,k->vc", E, psi)

    def lmk3d(vs):
        return (vs[lmk_tri] * lmk_b[..., None]).sum(-2)                       # (105, 3)

    # ---- gözlemler
    is_nose = torch.as_tensor(fl.lmk_is_nose, device=device)
    obs, scale = {}, {}
    for n in lmk_views:
        L = views[n].landmarks[fl.lmk_mp_index, :2]
        obs[n] = T(L)
        scale[n] = float(np.linalg.norm(L.max(0) - L.min(0)))                 # yüz boyutu (px)
    for n in prof_views:
        pp = views[n].profile_points
        ks = [k for k in prof_keys if k in pp]
        if "glabella" in ks and "nasion" in ks and abs(pp["glabella"][1] - pp["nasion"][1]) < 8:
            ks.remove("glabella")    # alın eğikse glabella nasion'a düşer, ayrı bilgi taşımaz
        obs[n] = (ks, T([pp[k] for k in ks]))
        ys = [pp[k][1] for k in ks]
        scale[n] = 2.5 * float(max(ys) - min(ys))                              # ~ yüz boyutu (px)

    f0 = {n: float(views[n].K[0, 0]) for n in names}
    c0 = {n: views[n].K[:2, 2].astype(np.float64) for n in names}

    # ---- 1) PnP başlangıcı (β = 0)
    t0 = time.perf_counter()
    X0 = fl.landmarks_3d(fl.v_template).astype(np.float64)
    R_init, t_init = {}, {}
    for n in lmk_views:
        K = views[n].K.astype(np.float64)
        Rg = views[n].R_init if views[n].R_init is not None else np.diag([1.0, -1, -1])
        rvec, _ = cv2.Rodrigues(Rg)
        ok, rvec, tvec = cv2.solvePnP(X0, views[n].landmarks[fl.lmk_mp_index, :2].astype(np.float64), K, None,
                                      rvec, np.array([0, 0, 0.5]), useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2] <= 0:
            ok, rvec, tvec = cv2.solvePnP(X0, views[n].landmarks[fl.lmk_mp_index, :2].astype(np.float64), K, None,
                                          flags=cv2.SOLVEPNP_SQPNP)
        R_init[n] = cv2.Rodrigues(rvec)[0]
        t_init[n] = tvec.ravel()
    timings["pnp"] = time.perf_counter() - t0

    # ---- kamera parametreleri
    dr = {n: torch.zeros(3, dtype=dt, device=device, requires_grad=True) for n in names}
    tt = {n: torch.zeros(3, dtype=dt, device=device, requires_grad=True) for n in names}
    log_f = torch.zeros(1, dtype=dt, device=device, requires_grad=True)
    Rb = {}

    def set_cam(n, R, t):
        Rb[n] = T(R)
        with torch.no_grad():
            dr[n].zero_()
            tt[n].copy_(T(t))

    for n in lmk_views:
        set_cam(n, R_init[n], t_init[n])

    def project(n, X):
        R = _rodrigues(dr[n]) @ Rb[n]
        xc = X @ R.T + tt[n]
        f = f0[n] * torch.exp(log_f)
        return f * xc[..., :2] / xc[..., 2:3] + T(c0[n])

    vis_w = {n: torch.ones(len(fl.lmk_mp_index), dtype=dt, device=device) for n in lmk_views}
    oval_obs: dict = {}         # görüş → ((P, 2) gözlem, (P, S) izinli eğri parçaları); rijit aşamadan sonra kurulur

    def oval_d2(n, Q):
        """Oval noktalarının izdüşen eğriye (Q: eğri vertex'lerinin izdüşümü) uzaklığının karesi (px²), (P,):
        kendi yarısındaki en yakın parçaya."""
        o, allowed = oval_obs[n]
        A, AB = Q[:-1], Q[1:] - Q[:-1]
        AP = o[:, None, :] - A[None]
        s = ((AP * AB).sum(-1) / ((AB * AB).sum(-1) + 1e-9)).clamp(0.0, 1.0)
        d2 = ((AP - s[..., None] * AB) ** 2).sum(-1)
        return torch.where(allowed, d2, torch.full_like(d2, 1e12)).min(1).values

    ey = T([0.0, 1.0, 0.0])
    tilt_w = 1.0 / np.deg2rad(PROFILE_TILT_SIGMA_DEG) ** 2
    yaw_w = 1.0 / np.deg2rad(PROFILE_YAW_SIGMA_DEG) ** 2
    yaw_nom = {n: np.deg2rad(-90.0 if n == "right90" else 90.0) for n in prof_views}

    def loss_fn(use_prof: bool, shape: bool):
        vs = verts_sub()
        L3 = lmk3d(vs)
        total = 0.0
        oval = shape and OVAL_WEIGHT > 0
        if oval:
            X = torch.cat([L3, vs[curve_loc]])                 # landmark + oval eğrisi tek izdüşümde
        for n in lmk_views:
            P = project(n, X if oval else L3)
            e = (P[:len(L3)] - obs[n]) * (1000.0 / scale[n]) / SIGMA
            w = vis_w[n] * torch.where(is_nose, NOSE_WEIGHT, 1.0)
            total = total + 0.5 * (torch.nn.functional.huber_loss(e, torch.zeros_like(e), reduction="none",
                                                                  delta=1.0).sum(-1) * w).sum()
            if oval and n in oval_obs:
                e2 = oval_d2(n, P[len(L3):]) * (1000.0 / scale[n] / SIGMA_OVAL) ** 2
                hub = torch.where(e2 < 1.0, 0.5 * e2, torch.sqrt(e2.clamp_min(1.0)) - 0.5)   # huber, δ = 1
                total = total + 0.5 * OVAL_WEIGHT * hub.sum()
        if use_prof:
            for n in prof_views:
                ks, o = obs[n]
                P = vs[[prof_loc[k] for k in ks]]
                e = (project(n, P) - o) * (1000.0 / scale[n]) / SIGMA
                w = T([PROFILE_WEIGHTS[k] * PROFILE_POINT_SCALE for k in ks])
                total = total + 0.5 * (torch.nn.functional.huber_loss(e, torch.zeros_like(e), reduction="none",
                                                                      delta=1.0).sum(-1) * w).sum()
            if prof_views:
                Rf = _rodrigues(dr["front"]) @ Rb["front"]
                for n in prof_views:
                    M = Rf.T @ (_rodrigues(dr[n]) @ Rb[n])     # ön kameraya göre bağıl dönüş (model ekseninde)
                    total = total + 0.5 * tilt_w * ((M[:, 1] - ey) ** 2).sum()
                    total = total + 0.5 * yaw_w * (torch.atan2(M[0, 2], M[2, 2]) - yaw_nom[n]) ** 2
        total = total + 0.5 * LAMBDA_FOCAL * (log_f ** 2).sum()
        if shape:
            total = total + 0.5 * LAMBDA_BETA * (beta ** 2).sum() + 0.5 * LAMBDA_PSI * (psi ** 2).sum()
        return total

    def run(params, steps, use_prof, shape, tag):
        opt = _Adam(params)
        for i in range(steps):
            opt.zero_grad()
            loss = loss_fn(use_prof, shape)
            loss.backward()
            opt.step()
            if verbose and (i % 50 == 0 or i == steps - 1):
                print(f"  {tag} {i:4d} kayıp {loss.item():10.2f}")

    # ---- 2) rijit aşama (ön / 45°)
    t0 = time.perf_counter()
    cam_params = lambda ns: [{"params": [dr[n] for n in ns], "lr": 1e-2},
                             {"params": [tt[n] for n in ns], "lr": 2e-3}]
    run(cam_params(lmk_views) + [{"params": [log_f], "lr": 1e-2}], steps_rigid, False, False, "rijit")
    timings["rigid"] = time.perf_counter() - t0

    # görünürlük ağırlıkları: landmark normali kameraya dönük mü (şablon normalleri, sabit)
    vn = _vertex_normals(fl.v_template, fl.faces)
    ln = (vn[fl.lmk_vert_idx] * fl.lmk_b_coords[..., None]).sum(1)
    ln /= np.linalg.norm(ln, axis=1, keepdims=True) + 1e-12
    with torch.no_grad():
        for n in lmk_views:
            R = (_rodrigues(dr[n]) @ Rb[n]).cpu().numpy()
            t = tt[n].cpu().numpy()
            pc = X0 @ R.T + t
            cosv = ((ln @ R.T) * (-pc / np.linalg.norm(pc, axis=1, keepdims=True))).sum(1)
            vis_w[n] = T(np.clip((cosv + 0.1) / 0.35, 0.05, 1.0))
            pts = _oval_points(R.astype(np.float64), t.astype(np.float64), n == "front")
            allowed = np.zeros((len(pts), len(curve) - 1), bool)
            for i, (_, key) in enumerate(pts):
                h = halves[key]
                allowed[i, h[0]: h[-1]] = True                  # yarının vertex'leri arasındaki parçalar
            oval_obs[n] = (T(views[n].landmarks[[p[0] for p in pts], :2]),
                           torch.as_tensor(allowed, device=device))

    # ---- 3) ±90° kameraları: ön kamera · Ry(∓90°), ölçek ve öteleme profil noktalarından
    with torch.no_grad():
        Rf = (_rodrigues(dr["front"]) @ Rb["front"]).cpu().numpy().astype(np.float64)
    for n in prof_views:
        ks, o = obs[n]
        yaw = 90.0 if n == "right90" else -90.0
        R = Rf @ _rot_y(yaw).T                                  # cli.look_camera ile aynı işaret
        with torch.no_grad():
            P = verts_sub()[[prof_loc[k] for k in ks]].cpu().numpy().astype(np.float64)
        q = (P @ R.T)[:, :2]                                    # derinliğe bölmeden (yakın-ortografik)
        uv = o.cpu().numpy().astype(np.float64) - c0[n]
        s, m = _scale_shift_2d(q, uv)                           # u - c ≈ (f/tz)·(q + t_xy)
        if not np.isfinite(s) or s <= 0:
            warnings.append(f"{n}: profil kamerası kurulamadı, görüş atlandı")
            names.remove(n)
            continue
        set_cam(n, R, np.array([m[0] / s, m[1] / s, f0[n] / s]))
    prof_views = [n for n in prof_views if n in names]

    # ---- 4) şekil aşaması (tüm görüşler)
    t0 = time.perf_counter()
    run(cam_params(names) + [{"params": [log_f], "lr": 5e-3},
                             {"params": [beta], "lr": 5e-2}, {"params": [psi], "lr": 3e-2}],
        steps_shape, True, True, "şekil")
    timings["shape"] = time.perf_counter() - t0

    # ---- sonuç
    with torch.no_grad():
        b = beta.cpu().numpy().copy()
        p = psi.cpu().numpy().copy()
        verts = fl.forward(b, p).astype(np.float32)
        Ks, Rs, ts, err, oerr = [], [], [], [], []
        vs = verts_sub()
        L3 = lmk3d(vs)
        for n in names:
            R = (_rodrigues(dr[n]) @ Rb[n]).cpu().numpy()
            f = f0[n] * float(torch.exp(log_f))
            K = np.array([[f, 0, c0[n][0]], [0, f, c0[n][1]], [0, 0, 1]])
            Ks.append(K); Rs.append(R); ts.append(tt[n].cpu().numpy().astype(np.float64))
            if n in lmk_views:
                d = (project(n, L3) - obs[n]).norm(dim=-1)
            else:
                ks, o = obs[n]
                d = (project(n, vs[[prof_loc[k] for k in ks]]) - o).norm(dim=-1)
            err.append(float(d.mean()))
            oerr.append(float(oval_d2(n, project(n, vs[curve_loc])).sqrt().mean()) if n in oval_obs else float("nan"))

    ic = float(np.linalg.norm(verts[refs["en_l"]] - verts[refs["en_r"]]) * 1000)
    if not INTERCANTHAL_RANGE_MM[0] <= ic <= INTERCANTHAL_RANGE_MM[1]:
        warnings.append(f"Ölçek şüpheli: iç göz köşeleri arası {ic:.1f} mm (beklenen 28–38 mm).")
    timings["total"] = time.perf_counter() - t_start
    return FitResult(vertices=verts, beta=b, psi=p, view_names=list(names), K=np.array(Ks), R=np.array(Rs),
                     t=np.array(ts), reproj_px=np.array(err, dtype=np.float32), intercanthal_mm=ic,
                     timings=timings, warnings=warnings, oval_px=np.array(oerr, dtype=np.float32))


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ kayıt
def save_fit(path: str | Path, res: FitResult, view_paths: dict, vertices_flame: np.ndarray | None = None) -> Path:
    """docs 3.3 FitResult → fit.npz. view_paths: preprocess.save_views çıktısı (ad → {image, mask, person})."""
    fl = get_flame()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = res.view_names
    np.savez(
        path,
        vertices=res.vertices.astype(np.float32),
        vertices_flame=(vertices_flame if vertices_flame is not None else res.vertices).astype(np.float32),
        faces=fl.faces.astype(np.int32),
        view_names=np.array(names),
        K=res.K.astype(np.float32), R=res.R.astype(np.float32), t=res.t.astype(np.float32),
        image_paths=np.array([view_paths[n]["image"] for n in names]),
        face_masks=np.array([view_paths[n]["mask"] for n in names]),
        person_masks=np.array([view_paths[n]["person"] for n in names]),
        seg_masks=np.array([view_paths[n].get("seg", "") for n in names]),   # sınıf haritası (preprocess.SEG_*)
        reproj_px=res.reproj_px.astype(np.float32),
        beta=res.beta.astype(np.float32), psi=res.psi.astype(np.float32),
        intercanthal_mm=np.float32(res.intercanthal_mm),
    )
    return path


# ------------------------------------------------------------------ debug
def debug_overlay(view, res: FitResult, k: int) -> np.ndarray:
    """Mesh'in kameraya dönük üçgen kenarları fotoğrafın üstünde; landmark gözlem (yeşil) / tahmin (kırmızı)."""
    fl = get_flame()
    img = cv2.cvtColor(view.image, cv2.COLOR_RGB2BGR).copy()
    K, R, t = res.K[k], res.R[k], res.t[k]
    v = res.vertices.astype(np.float64)
    pc = v @ R.T + t
    uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    f = fl.faces
    fn = np.cross(pc[f[:, 1]] - pc[f[:, 0]], pc[f[:, 2]] - pc[f[:, 0]])
    front = (fn * pc[f].mean(1)).sum(1) < 0                       # kameraya dönük
    lines = np.round(uv[f[front]]).astype(np.int32)
    over = img.copy()
    cv2.polylines(over, list(lines), True, (255, 255, 255), 1, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    nose = np.zeros(len(v), bool)
    nose[fl.masks["nose"]] = True
    nf = front & nose[f].all(1)
    cv2.polylines(img, list(np.round(uv[f[nf]]).astype(np.int32)), True, (0, 140, 255), 1, cv2.LINE_AA)
    if view.lmk_ok:
        curve, _ = _oval_curve()                                  # oval eğrisi (camgöbeği) ve oval noktaları (mor)
        cv2.polylines(img, [np.round(uv[curve]).astype(np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
        for a, b in OVAL_PAIRS + ((OVAL_CHIN, OVAL_CHIN),):
            for j in (a, b):
                cv2.circle(img, tuple(np.int32(view.landmarks[j, :2])), 5, (255, 0, 255), -1)
        L = view.landmarks[fl.lmk_mp_index, :2]
        P = fl.landmarks_3d(v) @ R.T + t
        P = (P @ K.T)[:, :2] / P[:, 2:3]
        for a, b in zip(L, P):
            cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (0, 255, 255), 1)
            cv2.circle(img, tuple(np.int32(a)), 3, (0, 255, 0), -1)
            cv2.circle(img, tuple(np.int32(b)), 3, (0, 0, 255), -1)
    else:
        refs = _load_refs()
        for name, (x, y) in view.profile_points.items():
            cv2.circle(img, (int(x), int(y)), 6, (0, 255, 0), -1)
            if name in refs:
                p = v[refs[name]] @ R.T + t
                p = (K @ p)[:2] / p[2]
                cv2.circle(img, tuple(np.int32(p)), 6, (0, 0, 255), -1)
                cv2.line(img, (int(x), int(y)), tuple(np.int32(p)), (0, 255, 255), 2)
    txt = f"{res.view_names[k]}  hata {res.reproj_px[k]:.1f} px  f={K[0, 0]:.0f}"
    cv2.putText(img, txt, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, txt, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main(argv=None) -> int:
    import sys
    from backend.flame import write_ply
    from backend.imio import imwrite
    from backend.preprocess import find_views, get_preprocessor, save_views

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # cp1254 konsolda β, ψ çökmesin
    argv = sys.argv[1:] if argv is None else argv
    verbose = "-v" in argv
    dirs = [a for a in argv if not a.startswith("-")]
    if not dirs:
        print("kullanım: python -m backend.fit data/test-biz/<kisi> [...] [-v]")
        return 2
    pre = get_preprocessor()
    for d in dirs:
        d = Path(d)
        out = REPO_ROOT / "out" / d.name
        t0 = time.perf_counter()
        pr = pre.run(find_views(d))
        t_pre = time.perf_counter() - t0
        if pr.fatal:
            print(f"== {d.name}: {pr.fatal}")
            continue
        paths = save_views(pr, out)
        res = fit(pr.views, verbose=verbose)
        save_fit(out / "fit.npz", res, paths)
        fl = get_flame()
        col = np.full((len(res.vertices), 3), 200, np.uint8)
        col[fl.masks["nose"]] = (220, 30, 30)
        write_ply(out / "fit.ply", res.vertices, fl.faces, col)
        tm = ", ".join(f"{k} {v:.2f}" for k, v in res.timings.items())
        print(f"\n== {d.name}: preprocess {t_pre:.2f} sn | fit: {tm} sn")
        print(f"   |β| {np.linalg.norm(res.beta):.2f}  |ψ| {np.linalg.norm(res.psi):.2f}  "
              f"iç göz köşeleri {res.intercanthal_mm:.1f} mm")
        for k, n in enumerate(res.view_names):
            ov = "" if res.oval_px is None or not np.isfinite(res.oval_px[k]) else f"  oval {res.oval_px[k]:5.2f} px"
            print(f"   {n:8s} hata {res.reproj_px[k]:5.2f} px{ov}")
            imwrite(REPO_ROOT / "out" / "debug" / f"fit_{d.name}_{n}.jpg", debug_overlay(pr.views[n], res, k))
        for w in pr.warnings + res.warnings:
            print("   uyarı:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
