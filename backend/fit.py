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
PROFILE_OUT_SIGMA_DEG = 3.0   # None değilse yukarıdaki iki önsel yerine: ±90° kamerasının nominalden (ön kamera ·
                              # Ry(∓90°)) sapması kamera ekseninde ayrıştırılır. Görüntü düzlemindeki dönüş (baş
                              # kaldırma) profil noktalarınca belirlenir, ~N(0, PROFILE_TILT_SIGMA_DEG). Görüntü dışı
                              # iki dönüş (sağa-sola, yukarı-aşağı) orta hattaki noktaları kaydırmaz, profili yalnız
                              # yatayda / dikeyde basar: serbest kalınca burnun boy / çıkıntı oranını burun şekli yerine
                              # kamerayı yatırarak tutturuyordu (Salih −25°: profil %10 basık, 3B burun ~5 mm uzun,
                              # kulak saçta; Muhammet ±12°). Bunlar ~N(0, 3°): burun profile uymak zorunda kalır.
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
# video karelerinde (video.py) oval terimi: büyük açıda MediaPipe yanak/çene konturu güvenilmez, fotoğraf ovalleriyle
# çekişiyordu (bkz. video.py notu)
VIDEO_OVAL = False
# Kafa derinliği (burun ucu → kulak): hiçbir gözlem belirlemiyor, β önseli ortalama kafayı tutuyor. Test kişilerinde
# model kulağı 90° fotoğrafta gerçek kulağın 1.5–4 cm önüne (yanağa, favoriye) düşüyor, doku orada hayalet kulak
# bırakıyordu; göz ve dudak noktaları doğru yerde, kamera mesafesi makul (perspektif ±%40 kulağı ≤ 13 mm kaydırır):
# kamera değil şekil eksik. Kamerayı çevirmek de β'yı kulağa göre zorlamak da burnu ve yüz ölçeğini bozuyordu; bu
# yüzden fit'ten sonra yalnız kulak ve kafanın arka-yan kısmı model ekseninde geriye/öne kaydırılır (_head_back_weights):
# yüz maskesi (burun, landmark'lar, çene hattı / oval eğrisi), yüzün önü ve kulak memesinin altındaki boyun birebir
# aynı kalır; geçiş yüz sınırı ile kulak arasındaki şeritte (kafanın yanı z boyunca düz, kayma onu bozmaz).
# Gözlem: 90° fotoğrafta yüz derisinin (kulak dahil, preprocess.SEG_FACE) kulak hizasında arkaya en çok uzandığı nokta
# = kulak kepçesinin arka kenarı; model: görünen kulağın en arkaya izdüşen vertex'i; yalnız yatay fark.
EAR_BAND = 0.8              # kulak satırları: nasion − 0.8·d … subnasale + 0.8·d (d = subnasale − nasion, px); baş eğikse kayar
EAR_TOP_FRAC = 0.05         # banttaki satırların en arkaya uzanan %5'i (helix arka kenarı), medyanı
EAR_SPAN = 1.3              # burun ucundan en fazla bu kadar yüz boyu (scale) geride ara (başka ten parçası olmasın)
EAR_GATE_MM = (-20.0, 45.0) # fark (fotoğraf − model, arkaya +) bu aralıkta değilse kulak saçla örtülü / segmentasyon
                            # şüpheli sayılır, o görüş kullanılmaz
EAR_AGREE_MM = 10.0         # iki yan bundan fazla ayrışırsa (kafa derinliği tek sayı) fark poz hatasından gelir
                            # (Salih: 23 / 34 mm, model kulağı saçta): düzeltme yapılmaz
EAR_TAU_PX = 2.0            # modelin en arka noktası: yumuşak maksimum sıcaklığı
HEAD_DEPTH_RAMP_Z = (0.0, -0.035)     # m, şablon z: önünde kaydırma yok (landmark'lar z ≥ 0.018), arkasında tam (kulak önü)
HEAD_DEPTH_RAMP_Y = (-0.075, -0.04)   # m, şablon y: altında yok (çene açısı hizası), üstünde tam (kulak memesi -0.037)
HEAD_DEPTH_RAMP_FACE = 0.015          # m: yüz maskesinden bu uzaklıkta tam, arası doğrusal (kulağın %90'ı ≥ 0.77 ağırlık;
                                      # smoothstep 10 mm'de 19 mm kaydırma kenarı ×3.7 geriyordu, bu ×2.3)
HEAD_DEPTH_MAX_STRETCH = 2.5
# Sac hacmi (kafatasi kabugu): FLAME sacsiz kafatasidir, doku saci yuzeye boyar; fotografta sac tepede / arkada 2-3 cm
# daha disarida, model basik ve uzun gorunuyordu. 90° fotograflarda bas maskesi (sac ∪ yuz derisi) ile modelin siluet
# yaricapi, kulak merkezinden cikan isinlarla aci aci karsilastirilir; fark kafatasi yuzeyine (sagital duzlemde, kulak
# merkezinden disari) yumusatilarak uygulanir. Yuz, kulak, boyun ve kulak hizasinin alti degismez.
SCALP_BIN_DEG = 3.0                 # aci kutusu
SCALP_ANGLES = (-10.0, 165.0)       # derece: 0 = tam arka (yatay), 90 = tepe, 180 = on
SCALP_RANGE_M = (-0.03, 0.045)      # kaydirma siniri (iceri, disari)
SCALP_VIEW_MAX_M = 0.04             # bir gorusun medyan |farki| bunu asarsa (poz / maske suphesi) kullanilmaz
SCALP_SMOOTH_ITERS = 20             # yuzey uzerinde Laplace yumusatma          # kaydırmadan sonra en uzun / en kısa kenar oranı bunu geçerse kaydırma küçültülür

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


_EAR_BACK = None
_HEAD_BACK_W = None
_SCALP_W = None


def _scalp_weights() -> np.ndarray:
    """(5023,) sac kabugu agirligi: yuz maskesinden 2 cm, kulaklardan 1.5 cm uzakta, kulak merkezi hizasinin ustunde 1."""
    global _SCALP_W
    if _SCALP_W is None:
        fl = get_flame()
        v = fl.v_template
        from scipy.spatial import cKDTree
        sm = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0.0, 1.0))
        ears = np.concatenate([fl.masks["left_ear"], fl.masks["right_ear"]])
        d_face = cKDTree(v[fl.masks["face"]]).query(v)[0]
        d_ear = cKDTree(v[ears]).query(v)[0]
        d_neck = cKDTree(v[fl.masks["neck"]]).query(v)[0]
        cy = float(v[ears, 1].mean())
        _SCALP_W = (sm(d_face / 0.02) * sm(d_ear / 0.015) * sm(d_neck / 0.015)
                    * sm((v[:, 1] - (cy - 0.03)) / 0.03))
    return _SCALP_W


def _vertex_adjacency(faces: np.ndarray, n: int):
    from scipy.sparse import coo_matrix
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return A, np.maximum(deg, 1.0)


def scalp_gap(view, verts: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, c3: np.ndarray):
    """90° fotografta bas (sac ∪ yuz derisi) siluet yaricapi − modelinki (m), aci kutusu basina; vertex acilari.

    Donus (gap_m (B,) nan = yok, vertex basina kutu indeksi (V,) -1 = aralik disi) ya da None."""
    from backend.preprocess import SEG_FACE, SEG_HAIR
    if getattr(view, "seg", None) is None or view.facing_left is None:
        return None
    mask = np.isin(view.seg, (SEG_HAIR, SEG_FACE))
    H, W = mask.shape
    back = 1.0 if view.facing_left else -1.0                   # burun solda ise kafanin arkasi +x
    P = verts.astype(np.float64) @ R.T + t
    u = K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]
    y = K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]
    c = R @ c3 + t
    cu, cv, zc = K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2], c[2]
    phi = np.degrees(np.arctan2(-(y - cv), back * (u - cu)))
    r_v = np.hypot(u - cu, y - cv)
    a0, a1 = SCALP_ANGLES
    B = int(np.ceil((a1 - a0) / SCALP_BIN_DEG))
    k = np.floor((phi - a0) / SCALP_BIN_DEG).astype(int)
    k[(k < 0) | (k >= B)] = -1
    r_m = np.full(B, np.nan)
    for b in range(B):
        sel = k == b
        if sel.any():
            r_m[b] = r_v[sel].max()
    ang = np.radians(a0 + (np.arange(B) + 0.5) * SCALP_BIN_DEG)
    rs = np.arange(0.0, 2.0 * np.nanmax(r_m), 1.0)
    px = cu + back * np.cos(ang)[:, None] * rs[None]
    py = cv - np.sin(ang)[:, None] * rs[None]
    ins = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    hit = np.zeros_like(ins)
    hit[ins] = mask[py[ins].astype(int), px[ins].astype(int)]
    r_p = np.where(hit.any(1), np.where(hit, rs[None], -1.0).max(1), np.nan)
    g = r_p - r_m
    gm = np.array([np.nanmedian(g[max(0, b - 2):b + 3]) if np.isfinite(g[b]) else np.nan for b in range(B)])
    return gm * zc / K[0, 0], k


def _head_back_weights() -> np.ndarray:
    """(5023,) kafa derinliği kaydırma ağırlığı 0…1 (bkz. HEAD_DEPTH_*): yüz maskesinde, yüzün önünde ve boyunun
    alt kısmında 0, kulakta ve kafanın arka-yan kısmında 1, aralarda smoothstep."""
    global _HEAD_BACK_W
    if _HEAD_BACK_W is None:
        fl = get_flame()
        v = fl.v_template
        from scipy.spatial import cKDTree
        d = cKDTree(v[fl.masks["face"]]).query(v)[0]                    # yüz maskesine uzaklık (m)
        sm = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0.0, 1.0))
        (z0, z1), (y0, y1) = HEAD_DEPTH_RAMP_Z, HEAD_DEPTH_RAMP_Y
        _HEAD_BACK_W = (np.clip(d / HEAD_DEPTH_RAMP_FACE, 0.0, 1.0) * sm((z0 - v[:, 2]) / (z0 - z1))
                        * sm((v[:, 1] - y0) / (y1 - y0)))
    return _HEAD_BACK_W


def _cap_head_shift(V: np.ndarray, w: np.ndarray, shift_mm: float) -> float:
    """Kaydırmayı (mm) kenar gerilmesi HEAD_DEPTH_MAX_STRETCH'i geçmeyecek kadar küçült (aynı yön, ikiye bölme)."""
    f = get_flame().faces
    E = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    E = E[w[E[:, 0]] != w[E[:, 1]]]                                     # yalnız ağırlığı değişen kenarlar gerilir
    e = V[E[:, 1]] - V[E[:, 0]]
    L = np.linalg.norm(e, axis=1)
    dz = -(w[E[:, 1]] - w[E[:, 0]]) / 1000.0                            # mm başına z değişimi

    def worst(s):
        e2 = e.copy()
        e2[:, 2] += s * dz
        r = np.linalg.norm(e2, axis=1) / np.maximum(L, 1e-12)
        return max(r.max(), (1.0 / np.maximum(r, 1e-12)).max())

    if len(E) == 0 or worst(shift_mm) <= HEAD_DEPTH_MAX_STRETCH:
        return shift_mm
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if worst(shift_mm * mid) <= HEAD_DEPTH_MAX_STRETCH else (lo, mid)
    return shift_mm * lo


def _ear_back_verts() -> dict[str, np.ndarray]:
    """Her kulağın arka yarısı (şablonda en arkadaki %40 vertex): kulak kepçesinin arka kenarını içerir.
    Anahtar: "+" kişinin solu (x > 0), "-" sağı."""
    global _EAR_BACK
    if _EAR_BACK is None:
        fl = get_flame()
        v = fl.v_template
        out = {}
        for k in ("left_ear", "right_ear"):
            idx = np.asarray(fl.masks[k])
            z = v[idx, 2]
            out["+" if v[idx, 0].mean() > 0 else "-"] = idx[z <= np.quantile(z, 0.4)]
        _EAR_BACK = out
    return _EAR_BACK


def photo_ear_back(view, span_px: float) -> tuple[float, float] | None:
    """90° fotoğrafta kulak kepçesinin arka kenarı (x, y) px: kulak hizası bandında yüz derisinin (SEG_FACE) her
    satırda burun ucundan en uzak pikseli, bunların en arkadaki EAR_TOP_FRAC'ının medyanı. Bulunamazsa None."""
    from backend.preprocess import SEG_FACE
    pp = view.profile_points or {}
    if view.seg is None or view.facing_left is None or not {"nasion", "subnasale", "pronasale"} <= pp.keys():
        return None
    H, W = view.seg.shape
    yn, ys = pp["nasion"][1], pp["subnasale"][1]
    d = ys - yn
    if d <= 0:
        return None
    y0, y1 = int(max(yn - EAR_BAND * d, 0)), int(min(ys + EAR_BAND * d, H))
    back = 1.0 if view.facing_left else -1.0                    # burun solda ise kafanın arkası +x
    rel = back * (np.arange(W) - pp["pronasale"][0])            # burun ucunun ne kadar gerisinde (px)
    ok = (view.seg[y0:y1] == SEG_FACE) & (rel >= 0)[None] & (rel <= span_px)[None]
    has = ok.any(1)
    if has.sum() < 10:
        return None
    far = np.where(ok, rel[None], -1.0).max(1)[has]
    rows = np.arange(y0, y1)[has]
    top = np.argsort(far)[-max(3, int(len(far) * EAR_TOP_FRAC)):]
    return float(pp["pronasale"][0] + back * np.median(far[top])), float(np.median(rows[top]))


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
    ear: dict = field(default_factory=dict)   # ±90°: {ad: {photo_px, d0_mm, d_mm, used}} kulak arka kenarı farkı
                                              # (fotoğraf − model, + : fotoğraftaki kulak daha geride), önce / sonra
    head_depth_mm: float = 0.0                # kulak ve kafanın arkasının geriye kaydırılma miktarı (_head_back_weights)
    head_depth_req_mm: float = 0.0            # kulak farkının istediği; gerilme sınırı (HEAD_DEPTH_MAX_STRETCH) küçültmüş olabilir
    scalp_mm: float = 0.0                     # sac kabugunun en buyuk kaydirmasi (mm, SCALP_*)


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

    from backend.preprocess import EXTRA_VIEWS
    extra = {n: v for n, v in views.items() if n in EXTRA_VIEWS}       # alttan: fit'e girmez, poz en sonda (PnP)
    views = {n: v for n, v in views.items() if n not in EXTRA_VIEWS}
    lmk_views = [n for n, v in views.items() if v.lmk_ok]
    prof_views = [n for n, v in views.items() if not v.lmk_ok and len(getattr(v, "profile_points", {}) or {}) >= 3]
    if "front" not in lmk_views:
        raise ValueError("fit: ön görüşte landmark yok")
    names = lmk_views + prof_views

    # ---- yalnız gereken vertex'ler (hız): landmark üçgenleri + profil referansları + göz köşeleri + oval eğrisi
    prof_keys = [k for k in PROFILE_WEIGHTS if k in refs]
    curve, chin = _oval_curve()
    ear_back = _ear_back_verts()
    need = np.unique(np.concatenate([fl.lmk_vert_idx.ravel(), [refs[k] for k in prof_keys],
                                     [refs["en_l"], refs["en_r"]], curve, *ear_back.values()]))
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
    view_w = {n: float(getattr(views[n], "weight", 1.0)) for n in names}   # video kareleri < 1 (video.VIDEO_WEIGHT)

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
    out_w = None if PROFILE_OUT_SIGMA_DEG is None else 1.0 / np.sin(np.deg2rad(PROFILE_OUT_SIGMA_DEG)) ** 2
    in_w = 1.0 / np.sin(np.deg2rad(PROFILE_TILT_SIGMA_DEG)) ** 2
    Ry_nom = {n: T(_rot_y(90.0 if n == "right90" else -90.0).T) for n in prof_views}   # 3. adımdaki başlangıçla aynı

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
            total = total + 0.5 * view_w[n] * (torch.nn.functional.huber_loss(
                e, torch.zeros_like(e), reduction="none", delta=1.0).sum(-1) * w).sum()
            if oval and n in oval_obs:
                e2 = oval_d2(n, P[len(L3):]) * (1000.0 / scale[n] / SIGMA_OVAL) ** 2
                hub = torch.where(e2 < 1.0, 0.5 * e2, torch.sqrt(e2.clamp_min(1.0)) - 0.5)   # huber, δ = 1
                total = total + 0.5 * view_w[n] * OVAL_WEIGHT * hub.sum()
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
                    R = _rodrigues(dr[n]) @ Rb[n]
                    if out_w is not None:
                        D = R @ (Rf @ Ry_nom[n]).T             # nominalden sapma, kamera ekseninde
                        w = torch.stack([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2   # sin(açı)·eksen
                        total = total + 0.5 * (out_w * (w[0] ** 2 + w[1] ** 2) + in_w * w[2] ** 2)
                        continue
                    M = Rf.T @ R                               # ön kameraya göre bağıl dönüş (model ekseninde)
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
            if getattr(views[n], "kind", "photo") == "video" and not VIDEO_OVAL:
                continue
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

    # ---- 5) kafa derinliği (bkz. HEAD_DEPTH_*, EAR_*): 90° fotoğraflardaki kulak arka kenarına göre kafanın arkası
    ear_sel: dict = {}          # ±90°: (görünen kulağın arka vertex'leri, arka yön ±1, gözlenen arka kenar x px)
    ear_info: dict = {}

    def ear_gap_mm(n, vs) -> float:
        """Fotoğraftaki kulak arka kenarı − modelinki, arka yönde (mm, kulak derinliğinde)."""
        li, bk, xo = ear_sel[n]
        u = project(n, vs[li])[:, 0] * bk
        m = EAR_TAU_PX * torch.logsumexp(u / EAR_TAU_PX, 0)                  # en arka nokta (yumuşak maksimum)
        R = _rodrigues(dr[n]) @ Rb[n]
        z = (vs[li] @ R.T + tt[n])[:, 2].mean()
        return float((bk * xo - m) * z / (f0[n] * torch.exp(log_f)) * 1000.0)

    w_back = _head_back_weights()
    shift = shift_req = 0.0
    with torch.no_grad():
        vs = verts_sub()
        gaps = []
        for n in prof_views:
            v = views[n]
            ph = photo_ear_back(v, EAR_SPAN * scale[n]) if getattr(v, "seg", None) is not None else None
            if ph is None:
                continue
            R = (_rodrigues(dr[n]) @ Rb[n]).cpu().numpy().astype(np.float64)
            C = -R.T @ tt[n].cpu().numpy().astype(np.float64)                 # görünen kulak: kamera hangi yanda
            li = torch.as_tensor([loc[int(g)] for g in ear_back["+" if C[0] > 0 else "-"]], device=device)
            ear_sel[n] = (li, 1.0 if v.facing_left else -1.0, ph[0])
            d0 = ear_gap_mm(n, vs)
            used = EAR_GATE_MM[0] <= d0 <= EAR_GATE_MM[1]
            ear_info[n] = {"photo_px": [round(ph[0], 1), round(ph[1], 1)], "d0_mm": round(d0, 1), "used": used}
            if used:
                gaps.append(d0)
            else:
                ear_info[n]["note"] = "fark aralık dışı (saç kulağı örtüyor olabilir)"
        if len(gaps) == 2 and abs(gaps[0] - gaps[1]) > EAR_AGREE_MM:
            for i in ear_info.values():                      # kullanıcı uyarısı değil: rapora (report.json) yazılır
                i.update(used=False, note="iki yan tutarsız (profil kamera duruşu şüpheli)")
            gaps = []
        if gaps:
            shift_req = float(np.mean(gaps))
            Vf = fl.forward(beta.cpu().numpy(), psi.cpu().numpy()).astype(np.float64)
            shift = _cap_head_shift(Vf, w_back, shift_req)
            v0 -= T(w_back[need, None] * np.array([0.0, 0.0, shift / 1000.0]))   # verts_sub() artık kaydırılmış

    # ---- sonuç
    with torch.no_grad():
        b = beta.cpu().numpy().copy()
        p = psi.cpu().numpy().copy()
        verts = fl.forward(b, p)
        verts[:, 2] -= w_back * shift / 1000.0
        verts = verts.astype(np.float32)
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
        for n in ear_sel:
            ear_info[n]["d_mm"] = round(ear_gap_mm(n, vs), 1)

    # ---- 6) sac hacmi (bkz. SCALP_*): kafatasi kabugu 90° fotograflardaki bas siluetine
    scalp_info = {}
    w_s = _scalp_weights()
    ears = np.concatenate([fl.masks["left_ear"], fl.masks["right_ear"]])
    c3 = np.array([0.0, float(verts[ears, 1].mean()), float(verts[ears, 2].mean())])
    per = []
    for i, n in enumerate(names):
        if n not in prof_views:
            continue
        r = scalp_gap(views[n], verts, Ks[i], Rs[i], ts[i], c3)
        if r is None:
            continue
        gm, k = r
        med = float(np.nanmedian(np.abs(gm))) if np.isfinite(gm).any() else np.inf
        scalp_info[n] = {"median_mm": round(med * 1000, 1), "used": med <= SCALP_VIEW_MAX_M}
        if med <= SCALP_VIEW_MAX_M:
            per.append(np.where(k >= 0, gm[np.clip(k, 0, len(gm) - 1)], np.nan))
    scalp_mm = 0.0
    if per:
        import warnings as _pywarn                          # 'warnings' bu fonksiyonda kullanici uyari listesi
        with _pywarn.catch_warnings():                       # hicbir gorusun kapsamadigi vertex: nan -> 0
            _pywarn.simplefilter("ignore", RuntimeWarning)
            d = np.nanmean(np.stack(per), 0)
        d = np.clip(np.nan_to_num(d, nan=0.0), *SCALP_RANGE_M) * w_s
        A, deg = _vertex_adjacency(np.asarray(fl.faces), len(verts))
        for _ in range(SCALP_SMOOTH_ITERS):
            d = (0.5 * d + 0.5 * (A @ d) / deg) * (w_s > 0)
        d *= w_s
        dirv = verts.astype(np.float64) - c3
        dirv[:, 0] = 0.0                                     # sagital duzlemde: kafa genisligi degismez
        dirv /= np.maximum(np.linalg.norm(dirv, axis=1, keepdims=True), 1e-9)
        verts += (d[:, None] * dirv).astype(np.float32)
        scalp_mm = float(np.abs(d).max() * 1000)
        for i, n in enumerate(names):
            if n in scalp_info:
                r = scalp_gap(views[n], verts, Ks[i], Rs[i], ts[i], c3)
                if r is not None and np.isfinite(r[0]).any():
                    scalp_info[n]["after_median_mm"] = round(float(np.nanmedian(np.abs(r[0]))) * 1000, 1)
    for n, si in scalp_info.items():
        ear_info.setdefault(n, {})["scalp"] = si

    names = list(names)
    for n, v in extra.items():
        cam = _pose_extra(fl, verts, v, float(torch.exp(log_f.detach())))
        if cam is None:
            if v.lmk_ok:                                   # yüz bulunamadıysa preprocess zaten uyardı
                warnings.append(f"{_tr(n)} fotoğraf modele oturtulamadı, kullanılmadı.")
            continue
        names.append(n); Ks.append(cam[0]); Rs.append(cam[1]); ts.append(cam[2]); err.append(cam[3])
        oerr.append(float("nan"))

    ic = float(np.linalg.norm(verts[refs["en_l"]] - verts[refs["en_r"]]) * 1000)
    if not INTERCANTHAL_RANGE_MM[0] <= ic <= INTERCANTHAL_RANGE_MM[1]:
        warnings.append(f"Ölçek şüpheli: iç göz köşeleri arası {ic:.1f} mm (beklenen 28–38 mm).")
    timings["total"] = time.perf_counter() - t_start
    return FitResult(vertices=verts, beta=b, psi=p, view_names=list(names), K=np.array(Ks), R=np.array(Rs),
                     t=np.array(ts), reproj_px=np.array(err, dtype=np.float32), intercanthal_mm=ic,
                     timings=timings, warnings=warnings, oval_px=np.array(oerr, dtype=np.float32), ear=ear_info,
                     head_depth_mm=shift, head_depth_req_mm=shift_req, scalp_mm=scalp_mm)


EXTRA_REPROJ_MAX = 20.0   # px @1600: ek görüşte (alttan) burun dışı landmark'ların PnP hatası bundan büyükse kullanılmaz


def _tr(n: str) -> str:
    from backend.preprocess import VIEW_TR
    return VIEW_TR.get(n, n)


def _pose_extra(fl, verts: np.ndarray, v, f_scale: float):
    """Ek görüşün (alttan) kamerası: son mesh sabit, burun dışı landmark'larla PnP (EPnP + Levenberg–Marquardt).
    Odak diğer görüşlerle aynı ölçekte (fit'teki ortak log_f). (K, R, t, ortalama hata px) ya da None."""
    if not v.lmk_ok:
        return None
    X = fl.landmarks_3d(verts.astype(np.float64))
    obs = v.landmarks[fl.lmk_mp_index, :2].astype(np.float64)
    rig = ~fl.lmk_is_nose                                  # burun şekli henüz bu görüşe göre değil: pozu bozmasın
    K = v.K.astype(np.float64).copy()
    K[0, 0] *= f_scale
    K[1, 1] *= f_scale
    ok, rv, tv = cv2.solvePnP(X[rig], obs[rig], K, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    ok, rv, tv = cv2.solvePnP(X[rig], obs[rig], K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    R, t = cv2.Rodrigues(rv)[0], tv.ravel()
    xc = X[rig] @ R.T + t
    if not ok or (xc[:, 2] <= 0).any():
        return None
    e = float(np.linalg.norm((xc @ K.T)[:, :2] / xc[:, 2:3] - obs[rig], axis=1).mean())
    if e * 1600.0 / max(v.image.shape[:2]) > EXTRA_REPROJ_MAX:
        return None
    return K, R, t, e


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
            e = res.ear.get(n)
            ov += "" if e is None else f"  kulak arka kenarı {e['d0_mm']:+.0f} → {e['d_mm']:+.0f} mm" + (
                "" if e["used"] else f" (kullanılmadı: {e.get('note', '')})")
            print(f"   {n:8s} hata {res.reproj_px[k]:5.2f} px{ov}")
        if res.ear:
            print(f"   kafa derinliği {res.head_depth_mm:+.1f} mm (kafanın arkası geriye; istenen {res.head_depth_req_mm:+.1f})")
            imwrite(REPO_ROOT / "out" / "debug" / f"fit_{d.name}_{n}.jpg", debug_overlay(pr.views[n], res, k))
        for w in pr.warnings + res.warnings:
            print("   uyarı:", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
