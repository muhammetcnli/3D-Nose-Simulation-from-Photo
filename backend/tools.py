"""Burun araclari: referans noktalari, vertex agirliklari ve Python referans deformasyonu.

Matematik ARCHITECTURE.md bolum 4'e birebir uyar; frontend/src/tools.js ayni formulleri kullanir.
Agirliklar ve referanslar FLAME indeksinde hesaplanir, sonra flame_index ile bolunmus (GLB) vertex'lere kopyalanir.

Kullanim:
  python -m backend.tools --refs      sablonda referanslari bulur -> assets/flame/nose_refs.json + debug gorselleri
  python -m backend.tools --test      sablon bas uzerinde 6 aracin testleri -> out/debug/tool_<id>.png
  python -m backend.tools --metrics out/<kisi>   olcu tablosu + sablon kontrolu -> out/debug/presets.png,
                                                 refs_profile.png (referanslar 90 derece fotograf ustunde)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from backend import config

MM = 1e-3
NOSE_REFS_JSON = config.ASSETS / "nose_refs.json"

# id, etiket, birim, min, max, op, eksen, merkez(ler), r_in, r_out (mm), referans gorunum, scale_x referans cifti
TOOL_SPECS = [
    # Sirt boyunca agirlik kisinin kendi kemerinin seklidir (hump_profile): deger = -kemer mm sirti tam duzler,
    # uclarda (koke ve uc lobulune) sifira yumusak iner. Yanlara dogru orta hattan uzaklikla (r) azalir.
    dict(id="dorsal_hump", label="Sırt kemeri", unit="mm", min=-4, max=2, op="translate", axis=[0, 0, 1],
         centers=["dorsal_hump"], r=(3, 10), view="right90", profile="hump"),
    dict(id="tip_projection", label="Uç çıkıklığı", unit="mm", min=-4, max=4, op="translate", axis=[0, 0, 1],
         centers=["pronasale"], r=(3, 14), view="right90"),
    # Sag el kuralinda +X etrafinda pozitif donus ucu ASAGI indirir; "+ = uc yukari" icin eksen -X.
    # Kolumella da merkez: uc lobulunun alt yuzu butun doner (yoksa gecis kolumellada biter, burun-dudak acisi
    # 8 derecede ~0.5 derece degisirdi); sirt tarafinda gecis eskisi gibi uctan 4 mm sonra baslar (kirilma yok).
    dict(id="tip_rotation", label="Uç kalkıklığı", unit="°", min=-15, max=15, op="rotate", axis=[-1, 0, 0],
         centers=["pronasale", "columella"], r=(4, 14), view="right90", pivot="subnasale"),
    dict(id="tip_width", label="Uç genişliği", unit="mm", min=-3, max=1, op="scale_x",
         centers=["pronasale"], r=(4, 10), view="bottom", ref_pair=("dome_l", "dome_r")),
    dict(id="alar_base", label="Kanat tabanı genişliği", unit="mm", min=-4, max=2, op="scale_x",
         centers=["alar_l", "alar_r"], r=(3, 10), view="bottom", ref_pair=("alar_l", "alar_r")),
    dict(id="dorsum_width", label="Sırt genişliği", unit="mm", min=-2, max=2, op="scale_x",
         centers=["dorsal_line"], r=(4, 10), view="front", ref_pair=("dorsum_l", "dorsum_r")),  # sirt boyunca, bogum yok
    # ---- F14: 6 ek arac. Ek alanlar: rings (burun maskesi kac halka buyutulur), edge (mm: bolge sinirina dogru
    # agirlik smoothstep ile 0'a iner, maske kenarinda basamak olmaz), fix (ad, mm: bu referanslarda agirlik 0).
    dict(id="radix_height", label="Burun kökü yüksekliği", unit="mm", min=-3, max=3, op="translate", axis=[0, 0, 1],
         centers=["nasion"], r=(3, 9), view="right90", rings=8, edge=5),
    # Uc, nasion -> pronasale dogrultusunda kayar; nasion sabit, sirt boyunca dogrusala yakin gerilir.
    dict(id="nasal_length", label="Burun uzunluğu", unit="mm", min=-5, max=5, op="translate", axis="nasion_pronasale",
         centers=["pronasale"], r=(4, 30), view="right90", edge=6, fix=("nasion", 12)),
    # Kolumella asagi (+) / yukari (-): profilde kanat kenari altinda gorunen kolumella miktari.
    dict(id="columella_show", label="Delikler arası köprü görünürlüğü", unit="mm", min=-3, max=3, op="translate",
         axis=[0, -1, 0], centers=["columella"], r=(2, 6), view="right90", edge=3,
         fix=("alar_crease_l", 6), fix2=("alar_crease_r", 6)),
    # Kanat lobulu disa (+) / ice (-) acilir; kanadin yanaga yapistigi cizgi (alar_crease) sabit.
    dict(id="alar_flare", label="Kanat açıklığı", unit="mm", min=-2, max=2, op="scale_x",
         centers=["alar_l", "alar_r"], r=(2, 6), view="bottom", ref_pair=("alar_l", "alar_r"),
         fix=("alar_crease_l", 3), fix2=("alar_crease_r", 3)),
    # %100: burun orta hatti (her 1 mm yukseklikte burun kesitinin ortasi) yuz orta hattina (x = 0) tasinir.
    dict(id="straighten", label="Eğrilik düzeltme", unit="%", min=0, max=100, op="offset",
         centers=["dorsal_full"], r=(8, 16), view="front", edge=4),
    # + : uc ustu cukuru derinlesir (supratip break), - : dolar.
    dict(id="supratip", label="Uç üstü çukurluğu", unit="mm", min=-2, max=2, op="translate", axis=[0, 0, -1],
         centers=["supratip"], r=(2, 5), view="right90", fix=("pronasale", 4)),
]


# ----------------------------------------------------------------------------- referanslar

def find_refs_template(v: np.ndarray, masks: dict, lmk3d: dict[int, np.ndarray]) -> dict[str, int]:
    """Sablon mesh uzerinde referans noktalarinin FLAME vertex indeksleri (sezgisel, gozle dogrulanir).

    lmk3d: MediaPipe indeksi -> sablon uzerindeki 3D nokta (embedding'den).
    """
    nose = masks["nose"]
    front = np.nonzero(v[:, 2] > 0.02)[0]
    mid = front[np.abs(v[front, 0]) < 2 * MM]          # orta hat, yuzun on tarafi

    def nearest(p: np.ndarray, cand: np.ndarray) -> int:
        return int(cand[np.argmin(np.linalg.norm(v[cand] - p, axis=1))])

    def band(cand: np.ndarray, y0: float, y1: float) -> np.ndarray:
        return cand[(v[cand, 1] >= min(y0, y1)) & (v[cand, 1] <= max(y0, y1))]

    r: dict[str, int] = {}
    r["pronasale"] = int(nose[np.argmax(v[nose, 2])])
    pr = v[r["pronasale"]]
    r["en_l"] = nearest(lmk3d[362], front)              # +X = kisinin solu
    r["en_r"] = nearest(lmk3d[133], front)
    eye_y = 0.5 * (v[r["en_l"], 1] + v[r["en_r"], 1])

    c = band(mid, eye_y - 8 * MM, eye_y + 15 * MM)
    r["nasion"] = int(c[np.argmin(v[c, 2])])
    na = v[r["nasion"]]
    c = band(mid, na[1] + 5 * MM, na[1] + 30 * MM)
    r["glabella"] = int(c[np.argmax(v[c, 2])])

    # Dis profil (agiz ici, burun deligi elenir)
    def profile(cand: np.ndarray) -> np.ndarray:
        return _outer_profile(v, cand)

    # subnasale: pronasale ile ust dudak arasinda dis profilin en icteki noktasi
    lip_y = lmk3d[0][1]                                  # MP 0: ust dudak ortasi
    c = profile(band(mid, lip_y, pr[1] - 3 * MM))
    r["subnasale"] = int(c[np.argmin(v[c, 2])])
    sn = v[r["subnasale"]]
    c = profile(band(mid, lip_y - 4 * MM, sn[1] - 2 * MM))
    r["labrale_sup"] = int(c[np.argmax(v[c, 2])])
    # columella: subnasale-pronasale arasinda, alt profil (her 1 mm z diliminde en dusuk y) ortasi
    c = mid[(v[mid, 2] > sn[2] + 2 * MM) & (v[mid, 2] < pr[2] - 2 * MM) & (v[mid, 1] > sn[1]) & (v[mid, 1] < pr[1])]
    zt = sn[2] + 0.5 * (pr[2] - sn[2])
    c = c[np.abs(v[c, 2] - zt) < 1.5 * MM]
    r["columella"] = int(c[np.argmin(v[c, 1])])

    ty = na[1] + 0.55 * (pr[1] - na[1])
    c = band(mid, ty - 1.5 * MM, ty + 1.5 * MM)
    r["rhinion"] = int(c[np.argmax(v[c, 2])])
    rh = v[r["rhinion"]]

    nose_f = nose[v[nose, 2] > 0.02]
    c = band(nose_f, rh[1] - 1.5 * MM, rh[1] + 1.5 * MM)
    c = c[v[c, 2] > rh[2] - 4 * MM]
    r["dorsum_l"], r["dorsum_r"] = int(c[np.argmax(v[c, 0])]), int(c[np.argmin(v[c, 0])])

    c = band(nose_f, pr[1] - 3 * MM, pr[1] + 3 * MM)
    c = c[v[c, 2] > pr[2] - 3 * MM]
    r["dome_l"], r["dome_r"] = int(c[np.argmax(v[c, 0])]), int(c[np.argmin(v[c, 0])])

    # alar_crease: kanadin yanaga birlestigi en dis-arka nokta. alar: kanat yuzeyinde (crease'in 3 mm onunde) en dis nokta.
    c = band(nose_f, sn[1] - 3 * MM, pr[1] + 2 * MM)
    for side, sgn in (("l", 1), ("r", -1)):
        cr = int(c[np.argmax(sgn * v[c, 0])])
        r[f"alar_crease_{side}"] = cr
        a = c[v[c, 2] > v[cr, 2] + 3 * MM]
        r[f"alar_{side}"] = int(a[np.argmax(sgn * v[a, 0])])
    return r


def load_refs() -> dict[str, int]:
    return json.loads(NOSE_REFS_JSON.read_text(encoding="utf-8"))


def _outer_profile(v: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Orta hat adaylarindan dis profil: +-2 mm y komsulugundaki en on noktadan 2 mm'den geride kalanlar elenir."""
    y, z = v[cand, 1], v[cand, 2]
    keep = [z[k] >= z[np.abs(y - y[k]) < 2 * MM].max() - 2 * MM for k in range(len(cand))]
    return cand[np.asarray(keep, bool)]


def person_refs(v: np.ndarray, refs: dict[str, int]) -> dict[str, int]:
    """Kisinin mesh'inde subnasale ve columella'yi yeniden bulur (digerleri sabit indeks).

    Sablondaki "orta hattin en geri noktasi" tanimi, ust dudagi geriye yatik kisilerde subnasale'yi dudagin
    ortasina kaydirir (burun-dudak acisi 150-160 cikar). Burada fotograftaki tanim kullanilir: pronasale ile
    labrale_sup arasindaki dis profilin, ikisini birlestiren kirise en derin noktasi. Bulunamazsa sabit indeksler.
    """
    r = dict(refs)
    try:
        pr, ls = v[refs["pronasale"]], v[refs["labrale_sup"]]
        mid = np.nonzero((np.abs(v[:, 0]) < 2 * MM) & (v[:, 2] > 0.02))[0]
        c = _outer_profile(v, mid[(v[mid, 1] < pr[1] - 2 * MM) & (v[mid, 1] > ls[1] + 1 * MM)])
        d = (ls - pr)[1:]
        n = np.array([d[1], -d[0]]) / np.linalg.norm(d)        # kirise dik (y, z)
        if n[1] > 0:                                           # geriye (yuze) baksin
            n = -n
        depth = (v[c, 1:] - pr[1:]) @ n
        if not len(c) or depth.max() < 0.5 * MM:
            return r
        sn = int(c[np.argmax(depth)])
        # columella: subnasale-pronasale arasinda alt profil (z diliminde en dusuk y), z'de ortada
        s = v[sn]
        c = mid[(v[mid, 2] > s[2] + 1 * MM) & (v[mid, 2] < pr[2] - 1 * MM) & (v[mid, 1] > s[1]) & (v[mid, 1] < pr[1])]
        c = c[np.abs(v[c, 2] - (s[2] + 0.5 * (pr[2] - s[2]))) < 1.5 * MM]
        if not len(c):
            return r
        r["subnasale"], r["columella"] = sn, int(c[np.argmin(v[c, 1])])
    except (KeyError, ValueError, IndexError):
        return dict(refs)
    return r


# ----------------------------------------------------------------------------- agirliklar

def edge_graph(v: np.ndarray, f: np.ndarray) -> sp.csr_matrix:
    """Kenar uzunluklu simetrik komsuluk grafi (jeodezik mesafe icin)."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    n = len(v)
    g = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n))
    return (g + g.T).tocsr()


def dilate(idx: np.ndarray, graph: sp.csr_matrix, rings: int) -> np.ndarray:
    """Vertex kumesini komsuluk grafinda 'rings' halka buyutur. Donus: bool maske."""
    m = np.zeros(graph.shape[0], bool)
    m[idx] = True
    adj = (graph > 0).astype(np.int8)
    for _ in range(rings):
        m = m | (adj @ m.astype(np.int8) > 0)
    return m


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def dorsal_line(v: np.ndarray, refs: dict[str, int], t0: float = 0.30, t1: float = 0.75) -> list[int]:
    """Sirt cizgisi: orta hatta (|x| < 2 mm), nasion->pronasale yuksekliginin t0..t1 arasindaki en ondeki vertex'ler."""
    na, pr = v[refs["nasion"]], v[refs["pronasale"]]
    y_hi, y_lo = na[1] + t0 * (pr[1] - na[1]), na[1] + t1 * (pr[1] - na[1])
    mid = (np.abs(v[:, 0]) < 2 * MM) & (v[:, 2] > 0.02)
    # Dar bant (ör. uç üstü %80-90) uzun burunda orta hat vertex'leri arasına düşüp boş kalabiliyor (FEI 1: 38 mm
    # burun). Boş merkez listesi tools.json'u, onunla dokuyu da yedeğe düşürüyordu: bant 1 mm'lik adımlarla genişler.
    for pad in np.arange(0.0, 10.5, 1.0) * MM:
        c = np.nonzero(mid & (v[:, 1] <= y_hi + pad) & (v[:, 1] >= y_lo - pad))[0]
        if len(c):
            break
    # her 1 mm y diliminde en ondeki (dis yuzey) vertex
    best: dict[int, int] = {}
    for i in c:
        b = int(np.floor(v[i, 1] / MM))
        if b not in best or v[i, 2] > v[best[b], 2]:
            best[b] = int(i)
    return sorted(best.values())


HUMP_TAPER = (0.72, 0.95)   # nasion->pronasale oraninda: uc lobulu korunur, kemer agirligi burada sifira iner
HUMP_MIN_MM = 0.3           # bundan kucuk kemer yok sayilir: sirt zaten duz, "Duz sirt" sablonu kapali
HUMP_GENERIC = (0.2, 0.85)  # kemer yoksa kaydiricinin genel can egrisi bu aralikta (ortada en yuksek)
HUMP_BLEND_MM = 1.5         # bundan kucuk kemer genel egriyle karisir (dar kemer -4'te cukur acmasin)


def midline_section(v: np.ndarray, f: np.ndarray, y_lo: float, y_hi: float, step: float = 0.25 * MM):
    """Mesh'in x = 0 duzlemiyle kesiti: [y_lo, y_hi] icinde her y icin en ondeki z (dis profil). (ys, z)."""
    tri = f[(v[f, 0].min(1) <= 0) & (v[f, 0].max(1) > 0) & (v[f, 2].max(1) > 0)
            & (v[f, 1].max(1) >= y_lo) & (v[f, 1].min(1) <= y_hi)]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        pa, pb = v[tri[:, a]], v[tri[:, b]]
        cross = (pa[:, 0] > 0) != (pb[:, 0] > 0)
        s = np.where(cross, pa[:, 0] / np.where(cross, pa[:, 0] - pb[:, 0], 1.0), np.nan)
        pts.append(pa[:, 1:] + s[:, None] * (pb[:, 1:] - pa[:, 1:]))          # (T, 2) y, z ya da nan
    P = np.stack(pts, 1)                                                     # (T, 3, 2)
    order = np.argsort(np.isnan(P[..., 0]), axis=1, kind="stable")[:, :2]     # her ucgenin iki kesisimi
    A = np.take_along_axis(P, order[..., None], 1)
    ok = np.isfinite(A).all((1, 2))
    a, b = A[ok, 0], A[ok, 1]                                               # dogru parcalari
    ys = np.arange(y_lo, y_hi + step / 2, step)
    dy = np.where(np.abs(b[:, 0] - a[:, 0]) > 1e-12, b[:, 0] - a[:, 0], 1e-12)
    u = (ys[:, None] - a[None, :, 0]) / dy[None]
    inside = (u >= 0) & (u <= 1)
    z = np.where(inside, a[None, :, 1] + u * (b[None, :, 1] - a[None, :, 1]), -np.inf).max(1)
    good = np.isfinite(z)
    return ys[good], z[good]


def lower_hull(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """x artan noktalarin arkadan (kucuk z) dis bukey zarfi, her x'te. Kemer gibi one cikintilarin altindan gecer."""
    h: list[tuple[float, float]] = []
    for p in zip(x.tolist(), z.tolist()):
        while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                               - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
            h.pop()
        h.append(p)
    H = np.asarray(h)
    return np.interp(x, H[:, 0], H[:, 1])


def _bell(t: np.ndarray) -> np.ndarray:
    """Genel sirt egrisi: HUMP_GENERIC araliginda sin^2 (uclarda egimi de sifir), ortada 1."""
    a, b = HUMP_GENERIC
    return np.where((t > a) & (t < b), np.sin(np.pi * (t - a) / (b - a)) ** 2, 0.0)


def hump_profile(v: np.ndarray, f: np.ndarray, refs: dict[str, int]) -> tuple[np.ndarray, float, float]:
    """Sirt kemeri: (L, duzleme mm, kemer mm). L her vertex icin sirt boyu agirligi, sirt cizgisinde en buyugu 1.

    Orta hat profili nasion->pronasale arasinda kesilir; arkadan dis bukey zarf kemerin altindan gecen duz cizgidir
    (kok cukuru ve duz sirtlarda zarf profile yapisik kalir, kemer 0). Kemer = profil - zarf, uc lobulunde
    (HUMP_TAPER) sifira iner. Deger = -duzleme mm: sirt cizgisi zarfa iner (duz), kok ve uc yerinde kalir.
    Kucuk kemer dar olabilir; kaydirici -4'e cekilince dar cukur acmasin diye HUMP_BLEND_MM'nin altinda genel
    egriyle karisir (duzleme degeri o zaman en kucuk karelerle). Kemer HUMP_MIN_MM'den kucukse yalniz genel egri.
    """
    na, pr = v[refs["nasion"]], v[refs["pronasale"]]
    span = na[1] - pr[1]
    tv = (na[1] - v[:, 1]) / span                                  # vertex'in sirt boyu konumu (y'ye gore)
    centers = dorsal_line(v, refs, 0.0, HUMP_TAPER[1])
    t = e = None
    e_v = np.zeros(len(v))
    try:
        ys, z = midline_section(v, f, pr[1], na[1])
        t = (na[1] - ys) / span
        o = np.argsort(t)
        t, z = t[o], z[o]
        e = (z - lower_hull(t, z)) * (1.0 - smoothstep(HUMP_TAPER[0], HUMP_TAPER[1], t))
        k = np.exp(-0.5 * (np.arange(-6, 7) * 0.25 / 0.6) ** 2)    # 0.6 mm Gauss: zarf koselerini yumusat
        e = np.convolve(np.pad(e, 6, mode="edge"), k / k.sum(), mode="valid")
        e_v = np.interp(tv, t, e, left=0.0, right=0.0)
    except (ValueError, IndexError):                                # kesit bulunamadi: genel egri
        t = None
    h = float(e_v[centers].max(initial=0.0))
    if t is None or h < HUMP_MIN_MM * MM:
        g = _bell(tv)
        return g / max(float(g[centers].max(initial=0.0)), 1e-9), 0.0, h / MM
    lam = max(0.0, HUMP_BLEND_MM * MM - h)
    L = e_v + lam * _bell(tv)
    n = float(L[centers].max())
    if lam == 0.0:
        return L / n, h / MM, h / MM
    Lt = (e + lam * _bell(t)) / n                                   # sirt boyunca: a * Lt ~ e (en kucuk kareler)
    return L / n, float(e @ Lt) / float(Lt @ Lt) / MM, h / MM


def _centers(v: np.ndarray, refs: dict[str, int], name: str) -> list[int]:
    if name == "dorsal_line":
        return dorsal_line(v, refs)
    if name == "dorsal_full":                            # nasion'dan uca tum sirt
        return dorsal_line(v, refs, 0.05, 1.0)
    if name == "dorsal_hump":                           # kemer: kokten uc lobulune (HUMP_TAPER)
        return dorsal_line(v, refs, 0.0, HUMP_TAPER[1])
    if name == "supratip":                               # uctan hemen once, sirtin son %15'i
        return dorsal_line(v, refs, 0.80, 0.90)
    return [refs[name]]


def tool_weights(v: np.ndarray, f: np.ndarray, masks: dict, refs: dict[str, int]) -> dict[str, tuple[np.ndarray, float]]:
    """Arac basina FLAME vertex agirliklari ve maske disinda kesilen en buyuk agirlik (basamak teshisi)."""
    graph = edge_graph(v, f)
    regions = {}
    out = {}
    for spec in TOOL_SPECS:
        rings = spec.get("rings", 3)
        if rings not in regions:
            regions[rings] = dilate(masks["nose"], graph, rings=rings)
        region = regions[rings]
        centers = [i for c in spec["centers"] for i in _centers(v, refs, c)]
        hump = spec.get("profile") == "hump"
        r_in, r_out = spec["r"][0] * MM, spec["r"][1] * MM
        d = dijkstra(graph, indices=centers, limit=4 * r_out).min(0)   # simetrik: merkezlerin minimumu
        full = spec.get("ref_pair") or spec.get("full")
        if full:
            # Kisiye gore: referans noktalari tam agirlik bolgesinde kalsin (w = 1), gecis genisligi ayni.
            d_ref = max(d[refs[n]] for n in full)
            grow = max(0.0, d_ref + 0.5 * MM - r_in)
            r_in, r_out = r_in + grow, r_out + grow
        w = 1.0 - smoothstep(r_in, r_out, d)
        if spec.get("edge"):                             # bolge sinirina dogru yumusak sifir (basamak yok)
            d_out = dijkstra(graph, indices=np.nonzero(~region)[0], limit=2 * spec["edge"] * MM).min(0)
            w = w * smoothstep(0.0, spec["edge"] * MM, d_out)
        for key in ("fix", "fix2"):                       # sabit referans: agirlik orada 0, cevresinde yumusak
            if key in spec:
                name, mm = spec[key]
                d_fix = dijkstra(graph, indices=[refs[name]], limit=2 * mm * MM).min(0)
                w = w * smoothstep(0.0, mm * MM, d_fix)
        if hump:                                             # sirt boyunca kisinin kemer sekli
            w = w * hump_profile(v, f, refs)[0]
        cut = float(w[~region].max(initial=0.0))
        w[~region] = 0.0
        out[spec["id"]] = (w, cut)
    return out


def build(v: np.ndarray, f: np.ndarray, masks: dict, refs: dict[str, int], flame_index: np.ndarray) -> list[dict]:
    """6 aracin tools.json girdileri (GLB vertex indeksleri ve agirliklariyla)."""
    weights = tool_weights(v, f, masks, refs)
    out = []
    for spec in TOOL_SPECS:
        w = weights[spec["id"]][0]
        w_g = w[flame_index]
        sel = np.nonzero(w_g > 1e-4)[0]
        tool = {k: spec[k] for k in ("id", "label", "unit", "min", "max", "op", "view")}
        tool.update(step=0.1 if spec["unit"] == "mm" else 0.5, default=0)
        if spec["unit"] == "%":
            tool["step"] = 1
        if spec["op"] in ("translate", "rotate"):
            tool["axis"] = spec["axis"]
            if spec["axis"] == "nasion_pronasale":         # kisiye ozgu burun ekseni (yalniz y-z duzleminde)
                a = v[refs["pronasale"]] - v[refs["nasion"]]
                a[0] = 0.0
                tool["axis"] = np.round(a / np.linalg.norm(a), 6).tolist()
        if spec["op"] == "offset":
            # Yer degistirme alani (mm, deger = max iken): her 1 mm y diliminde burun kesitinin orta noktasinin x'i
            # (dis yuzey: dilimde en ondeki 4 mm), y boyunca yumusatilir; vertex -x_orta * w kadar kayar.
            nose = masks["nose"]
            front = nose[v[nose, 2] > v[refs["pronasale"], 2] - 25 * MM]
            yb = np.floor(v[front, 1] / MM).astype(int)
            ys = np.arange(yb.min(), yb.max() + 1)
            mid = np.full(len(ys), np.nan)
            for k, yy in enumerate(ys):
                c = front[yb == yy]
                if len(c) >= 4:
                    c = c[v[c, 2] > v[c, 2].max() - 4 * MM]
                    mid[k] = 0.5 * (v[c, 0].min() + v[c, 0].max())
            ok = np.isfinite(mid)
            mid = np.interp(ys, ys[ok], mid[ok]) if ok.any() else np.zeros(len(ys))
            mid = np.convolve(np.pad(mid, 3, mode="edge"), np.ones(7) / 7, mode="valid")    # 7 mm hareketli ortalama
            yv = np.clip(np.floor(v[:, 1] / MM).astype(int) - ys[0], 0, len(ys) - 1)
            vec = np.zeros((len(v), 3))
            vec[:, 0] = -mid[yv] * w / MM                     # mm
            vg = vec[flame_index]
            sel = np.nonzero(np.abs(vg[:, 0]) > 1e-4)[0]
            if not len(sel):                               # simetrik burun: arac bir sey yapmaz, idx bos kalmasin
                sel = np.nonzero(w_g > 1e-4)[0]
            tool["vec_scale"] = spec["max"]
            tool["vec"] = np.round(vg[sel], 4).tolist()
        if spec["op"] == "rotate":
            tool["pivot"] = v[refs[spec["pivot"]]].round(6).tolist()
        if spec["op"] == "scale_x":
            # Agirlikli etkin genislik: referans noktalarinin agirligi 1'in altinda kalsa da
            # genislik tam 'value' mm degisir (d.x = w * value / ref * x).
            a, b = spec["ref_pair"]
            ia, ib = refs[a], refs[b]
            tool["ref_pair"] = [a, b]                           # on yuz cifti tahmin etmesin (Salih)
            tool["ref_width_mm"] = round(abs(w[ia] * v[ia, 0] - w[ib] * v[ib, 0]) / MM, 4)
        tool["idx"] = sel.tolist()
        tool["w"] = np.round(w_g[sel], 4).tolist()
        if spec["op"] == "offset":
            tool["max_offset_mm"] = round(float(np.abs(np.asarray(tool["vec"])[:, 0]).max(initial=0.0)), 3)
        out.append(tool)
    return out


# ----------------------------------------------------------------------------- deformasyon (referans)

def apply_tools(verts: np.ndarray, tools: list[dict], values: dict[str, float]) -> np.ndarray:
    """v' = v0 + sum_k d_k(v0, value_k). Tum yer degistirmeler ORIJINALDEN hesaplanir (sira onemsiz).

    verts: (Ng,3) GLB vertex'leri (metre). values: {tool_id: deger (mm ya da derece)}.
    """
    v0 = np.asarray(verts, np.float64)
    out = v0.copy()
    for t in tools:
        val = float(values.get(t["id"], 0.0))
        if val == 0.0:
            continue
        idx = np.asarray(t["idx"], np.int64)
        w = np.asarray(t["w"], np.float64)[:, None]
        p = v0[idx]
        if t["op"] == "translate":
            d = w * (val * MM) * np.asarray(t["axis"], np.float64)
        elif t["op"] == "rotate":
            axis = np.asarray(t["axis"], np.float64)
            axis /= np.linalg.norm(axis)
            ang = np.radians(val) * w                      # (n,1): kenarda yumusak gecis
            q = p - np.asarray(t["pivot"], np.float64)
            cos, sin = np.cos(ang), np.sin(ang)
            rot = q * cos + np.cross(axis, q) * sin + axis * (q @ axis)[:, None] * (1 - cos)   # Rodrigues
            d = rot - q
        elif t["op"] == "scale_x":
            d = np.zeros_like(p)
            d[:, 0] = w[:, 0] * (val / t["ref_width_mm"]) * p[:, 0]
        elif t["op"] == "offset":                          # onceden hesaplanmis alan (mm, deger = vec_scale iken)
            d = (val / t["vec_scale"]) * np.asarray(t["vec"], np.float64) * MM
        else:
            raise ValueError(f"bilinmeyen op: {t['op']}")
        out[idx] += d
    return out


# ----------------------------------------------------------------------------- klinik olcumler ve sablonlar (bolum 10.1, 10.4)

# frontend/src/metrics.js DEFAULT_METRICS ile ayni (tools.json -> metrics bunu verir).
METRICS = [
    dict(id="nasofrontal_deg", label="Alın–burun açısı", unit="°", normal=[115, 135]),
    dict(id="nasolabial_deg", label="Burun–dudak açısı", unit="°", normal=[90, 110]),
    dict(id="goode_ratio", label="Uç çıkıklığı oranı (Goode)", unit="", normal=[0.55, 0.6]),
    dict(id="nasal_length_mm", label="Burun uzunluğu", unit="mm", normal=None),
    dict(id="tip_projection_mm", label="Uç çıkıklığı", unit="mm", normal=None),
    dict(id="alar_width_mm", label="Kanat genişliği", unit="mm", normal=None),
    dict(id="alar_intercanthal_ratio", label="Kanat / göz arası oranı", unit="", normal=[0.9, 1.1]),
]

PRESETS = [   # sirt kemeri degerleri kisiye gore yazilir (presets()); burada kemer 0 iken hali
    dict(id="straight_dorsum", label="Düz sırt", values={"dorsal_hump": 0}),
    dict(id="upturned_tip", label="Kalkık uç", values={"tip_rotation": 8, "tip_projection": 1}),
    dict(id="refined_tip", label="İnce uç", values={"tip_width": -2, "alar_base": -1.5}),
    dict(id="natural_reduction", label="Doğal küçültme",
         values={"dorsal_hump": 0, "tip_projection": -1, "tip_rotation": 3, "tip_width": -1,
                 "alar_base": -1.5, "dorsum_width": -0.5}),
]
NATURAL_HUMP = 0.6   # "Dogal kucultme" kemerin bu kadarini alir (sirt hafif dogal egriligini korur)


def presets(v: np.ndarray, f: np.ndarray, refs: dict[str, int]) -> list[dict]:
    """tools.json -> presets: sirt kemeri kisinin olculen kemerinden (hump_profile).

    "Duz sirt" kemeri tam alir; kemer yoksa (sirt zaten duz) dugme kapali gelir, aciklamasi title'da.
    """
    _, amount, h = hump_profile(v, f, refs)
    spec = next(s for s in TOOL_SPECS if s["id"] == "dorsal_hump")
    full = round(-min(amount, -spec["min"]), 1)
    out = []
    for p in PRESETS:
        p = {**p, "values": dict(p["values"])}
        if p["id"] == "straight_dorsum":
            p["values"]["dorsal_hump"] = full
            if h < HUMP_MIN_MM:
                p.update(disabled=True, title="Sırt zaten düz: alınacak kemer yok.")
            else:
                p["title"] = f"Sırt kemerini alır ({h:.1f} mm).".replace(".", ",", 1)   # arayüz: ondalık virgül
        elif "dorsal_hump" in p["values"]:
            p["values"]["dorsal_hump"] = round(NATURAL_HUMP * full, 1)
        p["values"] = {k: val for k, val in p["values"].items() if val != 0}
        out.append(p)
    return out


def _angle_yz(at: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """at noktasinda (p - at) ile (q - at) arasindaki aci, YZ duzleminde (x yok sayilir), derece."""
    u, w = (p - at)[1:], (q - at)[1:]
    c = float(u @ w) / (float(np.linalg.norm(u) * np.linalg.norm(w)) or 1.0)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def compute_metrics(verts: np.ndarray, ref_vertex: dict[str, int]) -> dict[str, float]:
    """7 klinik olcu (bolum 10.1). verts: (Ng,3) GLB vertex'leri (deforme edilmis olabilir), metre.

    frontend/src/metrics.js computeMetrics() ile ayni formul: ikisi ayni mesh icin 0.1 birim icinde ayni.
    """
    P = {k: np.asarray(verts[i], np.float64) for k, i in ref_vertex.items()}
    has = lambda *ks: all(k in P for k in ks)  # noqa: E731
    m: dict[str, float] = {}
    if has("glabella", "nasion", "pronasale"):
        m["nasofrontal_deg"] = _angle_yz(P["nasion"], P["glabella"], P["pronasale"])
    if has("columella", "subnasale", "labrale_sup"):
        m["nasolabial_deg"] = _angle_yz(P["subnasale"], P["columella"], P["labrale_sup"])
    if has("pronasale", "nasion"):
        m["nasal_length_mm"] = float(np.linalg.norm(P["pronasale"] - P["nasion"])) / MM
    if has("pronasale", "alar_crease_l", "alar_crease_r"):
        ac = (P["alar_crease_l"] + P["alar_crease_r"]) / 2
        m["tip_projection_mm"] = float(P["pronasale"][2] - ac[2]) / MM
        if m.get("nasal_length_mm"):
            m["goode_ratio"] = m["tip_projection_mm"] / m["nasal_length_mm"]
    if has("alar_l", "alar_r"):
        m["alar_width_mm"] = float(np.linalg.norm(P["alar_l"] - P["alar_r"])) / MM
        if has("en_l", "en_r"):
            m["alar_intercanthal_ratio"] = m["alar_width_mm"] / (float(np.linalg.norm(P["en_l"] - P["en_r"])) / MM)
    return m


def load_output(out_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """out/<kisi>: model.glb (vertex, yuz, uv, doku RGB) ve tools.json. GLB vertex sirasi korunur (process=False)."""
    from pathlib import Path

    import trimesh
    d = Path(out_dir)
    d = d if d.is_absolute() else config.ROOT / d
    tj = json.loads((d / "tools.json").read_text(encoding="utf-8"))
    mesh = trimesh.load(d / "model.glb", force="mesh", process=False)
    if len(mesh.vertices) != tj["vertex_count"]:
        raise RuntimeError(f"GLB vertex {len(mesh.vertices)} != tools.json {tj['vertex_count']}")
    tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
    return (np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64),
            np.asarray(mesh.visual.uv, np.float64), tex, tj)


# Her sablonda beklenen degisim yonu: (olcu, +1 artmali / -1 azalmali / 0 ~sabit kalmali)
PRESET_EXPECT = {
    "straight_dorsum": [("tip_projection_mm", 0), ("alar_width_mm", 0)],
    # Uc subnasale etrafinda yukari donunce geri de gelir: cikiklik azalir, burun kisalir.
    "upturned_tip": [("nasolabial_deg", +1), ("nasal_length_mm", -1)],
    "refined_tip": [("alar_width_mm", -1), ("nasal_length_mm", 0)],
    "natural_reduction": [("tip_projection_mm", -1), ("alar_width_mm", -1), ("nasolabial_deg", +1)],
}


def metrics_report(verts: np.ndarray, tj: dict) -> bool:
    """Olcu tablosu: once + her sablondan sonra. Beklenen yonleri kontrol eder."""
    base = compute_metrics(verts, tj["ref_vertex"])
    rows = {"once": base}
    for p in tj["presets"]:
        rows[p["id"]] = compute_metrics(apply_tools(verts, tj["tools"], p["values"]), tj["ref_vertex"])
    print(f"  {'olcu':26s}" + "".join(f"{k:>19s}" for k in rows) + "   normal")
    for md in tj["metrics"]:
        k = md["id"]
        cells = [f"{rows['once'][k]:19.3f}"] + [f"{rows[p][k] - base[k]:+19.3f}" for p in list(rows)[1:]]
        rng = md["normal"]
        flag = "" if rng is None else ("  ok" if rng[0] <= base[k] <= rng[1] else "  aralik disi")
        print(f"  {k:26s}" + "".join(cells) + f"   {rng}{flag}")
    print("  (ilk sutun mutlak deger, digerleri sablon sonrasi fark)")
    ok = True
    for pid, checks in PRESET_EXPECT.items():
        if pid not in rows:
            continue
        for k, sgn in checks:
            dlt = rows[pid][k] - base[k]
            if sgn == 0:                                   # sabit: olcum gurultusunden kucuk
                good = abs(dlt) < (0.05 if k.endswith("_ratio") else 0.2)
            else:                                          # yon: gurultu esiginin ustunde dogru isaret
                good = dlt * sgn > (0.01 if k.endswith("_ratio") else 0.1)
            ok &= good
            word = {0: "sabit", 1: "artmali", -1: "azalmali"}[sgn]
            print(f"  {'OK ' if good else 'HATA'} {pid:18s} {k:24s} {word:9s} fark {dlt:+.3f}")
    nl = base.get("nasolabial_deg", 0)
    if not 80 <= nl <= 120:
        # Hata sayilmaz: burun alti profili fit'te 3-5 mm sapabiliyor (nose.py profil kaybi bunu duzeltir).
        print(f"  UYARI: nazolabial aci {nl:.1f} derece, 80-120 disinda: burun alti profili ya da referans"
              " noktasi kontrol edilmeli (out/debug/presets.png, right90)")
    return ok


def draw_refs_profile(out_dir: str, verts: np.ndarray, tj: dict) -> None:
    """out/debug/refs_profile.png: +-90 derece fotograflarin ustunde mesh'in orta hat profili (sari), referans
    noktalari (mor) ve aci cizgileri (alin-burun yesil, burun-dudak kirmizi). Olcum dogrulamasi icin:
    noktalar fotograftaki gercek profile oturuyor mu? fit.npz yoksa (mock) render ustune cizer."""
    import cv2
    from pathlib import Path

    from backend import texture
    from backend.imio import imwrite
    d = Path(out_dir)
    d = d if d.is_absolute() else config.ROOT / d
    rv = tj["ref_vertex"]
    names = ("glabella", "nasion", "pronasale", "columella", "subnasale", "labrale_sup")
    panels = []                                            # (BGR goruntu, (N,2) piksel, etiket)
    if (d / "fit.npz").exists():
        fit = texture.load_fit(d)
        for i, n in enumerate(fit["view_names"]):
            if "90" not in str(n):
                continue
            K, R, t = fit["K"][i], fit["R"][i], fit["t"][i]
            xc = verts @ R.T + t
            px = (xc @ K.T)[:, :2] / xc[:, 2:3]
            panels.append((cv2.cvtColor(fit["images"][i], cv2.COLOR_RGB2BGR), px, f"foto {n}"))
    if not panels:
        print("  refs_profile: fit.npz ya da 90 derece fotograf yok (mock), atlandi")
        return
    m = compute_metrics(verts, rv)
    tiles = []
    mid = np.abs(verts[:, 0]) < 0.0012
    for img, px, label in panels:
        img = img.copy()
        P = {k: px[rv[k]] for k in names}
        s = max(1, int(round(img.shape[0] / 800)))         # cizgi kalinligi fotograf boyutuna gore
        for p in px[mid]:
            cv2.circle(img, (int(p[0]), int(p[1])), s, (0, 230, 255), -1)
        for a, b, col in (("nasion", "glabella", (0, 200, 0)), ("nasion", "pronasale", (0, 200, 0)),
                          ("subnasale", "columella", (0, 0, 255)), ("subnasale", "labrale_sup", (0, 0, 255))):
            cv2.line(img, tuple(P[a].astype(int)), tuple(P[b].astype(int)), col, 2 * s)
        for k in names:
            cv2.circle(img, tuple(P[k].astype(int)), 4 * s, (255, 0, 255), -1)
        pts = np.stack(list(P.values()))
        lo, hi = pts.min(0), pts.max(0)
        pad = 0.35 * (hi - lo).max()
        x0, y0 = (lo - pad).astype(int).clip(0)
        x1, y1 = (hi + pad).astype(int)
        tile = cv2.resize(img[y0:y1, x0:x1], (520, int(520 * (y1 - y0) / max(1, x1 - x0))))
        cv2.rectangle(tile, (0, 0), (260, 80), (255, 255, 255), -1)
        for j, (txt, col) in enumerate(((label, (0, 0, 0)), (f"alin-burun {m.get('nasofrontal_deg', 0):.1f} der", (0, 140, 0)),
                                        (f"burun-dudak {m.get('nasolabial_deg', 0):.1f} der", (0, 0, 220)))):
            cv2.putText(tile, txt, (8, 22 + 24 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)
        tiles.append(tile)
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles]
    imwrite(config.DEBUG / "refs_profile.png", np.concatenate(tiles, 1))


def draw_presets(verts: np.ndarray, faces: np.ndarray, uv: np.ndarray, tex: np.ndarray, tj: dict) -> None:
    """out/debug/presets.png: satirlar orijinal + her sablon, sutunlar right90 / front / bottom (burun yakin plan)."""
    import cv2

    from backend import render
    from backend.imio import imwrite
    size, crop = 1200, 380
    views = ("right90", "front", "bottom")
    rows = [("orijinal", {})] + [(p["label"], p["values"]) for p in tj["presets"]]
    out_rows = []
    for label, values in rows:
        v1 = apply_tools(verts, tj["tools"], values)
        tiles = []
        for vw in views:
            img = render.render_textured(v1, faces, uv, faces, tex, vw, size)
            c = render.project(np.asarray([tj["refs"]["pronasale"]]), render.camera(vw, size))[0]
            x0 = int(np.clip(c[0] - crop / 2, 0, size - crop))
            y0 = int(np.clip(c[1] - crop / 2, 0, size - crop))
            tile = np.ascontiguousarray(img[y0:y0 + crop, x0:x0 + crop])
            cv2.putText(tile, f"{label} | {vw}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(tile, f"{label} | {vw}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        out_rows.append(np.concatenate(tiles, 1))
    imwrite(config.DEBUG / "presets.png", np.concatenate(out_rows, 0))


# ----------------------------------------------------------------------------- testler

def _tri_stretch(v0: np.ndarray, v1: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Ucgen basina ortalama kenar uzama orani (yeni / eski)."""
    def lens(v):
        return np.stack([np.linalg.norm(v[faces[:, a]] - v[faces[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    return (lens(v1) / np.maximum(lens(v0), 1e-12)).mean(1)


def _tri_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def _face_pairs(faces: np.ndarray) -> np.ndarray:
    """Kenar paylasan ucgen ciftleri (P, 2)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    fid = np.tile(np.arange(len(faces)), 3)
    key = np.sort(e, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    k, fid = key[order], fid[order]
    same = (k[1:] == k[:-1]).all(1)
    return np.stack([fid[:-1][same], fid[1:][same]], 1)


def run_tests(verts: np.ndarray, faces_g: np.ndarray, tj: dict, flame_faces: np.ndarray, cut: dict[str, float]) -> bool:
    """ARCHITECTURE.md bolum 4 testleri. verts: GLB vertex'leri, faces_g: GLB ucgenleri.

    cut: arac basina burun maskesi disinda sifirlanan en buyuk agirlik (> 0.02 ise orada basamak olusur).
    Donus: hepsi gecti mi.
    """
    pairs = _face_pairs(flame_faces)            # komsuluk FLAME topolojisinde (UV dikisleri komsulugu bolmesin)
    rv = tj["ref_vertex"]
    n0 = _tri_normals(verts, faces_g)
    all_ok = True
    for t in tj["tools"]:
        idx, w = np.asarray(t["idx"]), np.asarray(t["w"])
        moving = np.zeros(len(verts), bool)
        moving[idx] = True
        touched = moving[faces_g].any(1)
        for val in (t["min"], t["max"]):
            out = apply_tools(verts, tj["tools"], {t["id"]: val})
            full = idx[w >= 0.9999]
            # 1) olcu dogrulugu
            if t["op"] == "translate":
                err = np.abs(np.linalg.norm(out[full] - verts[full], axis=1) / MM - abs(val)).max()
                acc, tol, unit = err, 0.01, "mm"
            elif t["op"] == "rotate":
                p = np.asarray(t["pivot"])
                a0 = np.degrees(np.arctan2(verts[full, 1] - p[1], verts[full, 2] - p[2]))
                a1 = np.degrees(np.arctan2(out[full, 1] - p[1], out[full, 2] - p[2]))
                acc, tol, unit = np.abs((a1 - a0) - val).max(), 0.1, "°"
            elif t["op"] == "offset":
                # deger = vec_scale iken en buyuk kayma max_offset_mm; ara degerde dogrusal
                got = np.abs(out[idx, 0] - verts[idx, 0]).max(initial=0.0) / MM
                acc, tol, unit = abs(got - abs(val) / t["vec_scale"] * t["max_offset_mm"]), 0.01, "mm"
            else:
                a, b = t["ref_pair"]
                dw = (abs(out[rv[a], 0] - out[rv[b], 0]) - abs(verts[rv[a], 0] - verts[rv[b], 0])) / MM
                acc, tol, unit = abs(dw - val), 0.01, "mm"
                # referans noktalarinda agirlik tam 1 olmali (on yuz paneli de ayni sonucu bulsun)
                wr = min(w[np.searchsorted(idx, rv[a])] if rv[a] in idx else 0.0,
                         w[np.searchsorted(idx, rv[b])] if rv[b] in idx else 0.0)
                if wr < 0.9999:
                    acc, unit = max(acc, 1.0), f"mm (ref agirligi {wr:.3f} < 1)"
            # 2) basamak: agirlik maske sinirinda sert kesilmemeli
            edge_w = cut[t["id"]]
            # 3) normal ters donmesi
            n1 = _tri_normals(out, faces_g)
            flips = int(((n0 * n1).sum(1) < 0)[touched].sum())
            # 4) komsu ucgen uzama orani (FLAME ucgen sirasi GLB ile ayni)
            s = _tri_stretch(verts, out, faces_g)
            ratio = np.maximum(s[pairs[:, 0]], s[pairs[:, 1]]) / np.minimum(s[pairs[:, 0]], s[pairs[:, 1]])
            ok = acc <= tol and edge_w < 0.02 and flips == 0 and ratio.max() < 1.5
            all_ok &= ok
            print(f"  {'OK ' if ok else 'HATA'} {t['id']:15s} {val:+6.1f}  olcu hatasi {acc:.4f} {unit}"
                  f" | kesilen agirlik {edge_w:.3f} | ters normal {flips} | komsu orani {ratio.max():.2f}"
                  f" | kenar uzamasi {s[touched].min():.2f}..{s[touched].max():.2f}")
    return all_ok


# ----------------------------------------------------------------------------- CLI

def template_landmarks(v: np.ndarray, f: np.ndarray) -> dict[int, np.ndarray]:
    """MediaPipe embedding'inden sablon uzerindeki 3D landmark'lar."""
    e = np.load(config.LMK_EMBEDDING, allow_pickle=False)
    p = (v[f[e["lmk_face_idx"]]] * e["lmk_b_coords"][:, :, None]).sum(1)
    return {int(i): p[k] for k, i in enumerate(e["landmark_indices"])}


def draw_refs(v: np.ndarray, f: np.ndarray, refs: dict[str, int]) -> None:
    """out/debug/refs_front.png ve refs_profile.png: gri render + adli noktalar."""
    import cv2

    from backend import render
    from backend.imio import imwrite
    for view, fname in (("front", "refs_front.png"), ("right90", "refs_profile.png")):
        cam = render.camera(view, 900)
        img = cv2.cvtColor((render.shade(render.raycast(v, f, cam)) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        names = list(refs)
        px = render.project(v[[refs[n] for n in names]], cam)
        for k, (name, (x, y)) in enumerate(zip(names, px)):
            col = (0, 0, 220) if name in ("pronasale", "nasion", "subnasale", "rhinion") else (200, 80, 0)
            cv2.circle(img, (int(x), int(y)), 4, col, -1, cv2.LINE_AA)
            dy = (k % 3 - 1) * 12                     # ust uste binmesin diye kucuk kaydirma
            cv2.putText(img, name, (int(x) + 6, int(y) + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        # burun bolgesine yakinlastir
        c = render.project(v[[refs["pronasale"]]], cam)[0]
        x0, y0 = int(np.clip(c[0] - 250, 0, 900 - 500)), int(np.clip(c[1] - 280, 0, 900 - 500))
        imwrite(config.DEBUG / fname, img[y0:y0 + 500, x0:x0 + 500])


def draw_tools(verts: np.ndarray, faces_g: np.ndarray, tj: dict) -> None:
    """out/debug/tool_<id>.png: referans gorunumunden orijinal | min | max.

    Agirlik turuncu tonla boyanir; min / max panellerinde orijinalin dis cizgisi kirmizi cizilir.
    """
    import cv2

    from backend import render
    from backend.imio import imwrite
    size, crop = 900, 420
    for t in tj["tools"]:
        cam = render.camera(t["view"], size)
        wv = np.zeros(len(verts))
        wv[t["idx"]] = t["w"]
        c = render.project(np.asarray([tj["refs"]["pronasale"]]), cam)[0]
        x0 = int(np.clip(c[0] - crop / 2, 0, size - crop))
        y0 = int(np.clip(c[1] - crop / 2, 0, size - crop))
        panels, outline = [], None
        for label, val in (("orijinal", 0.0), (f"min {t['min']}{t['unit']}", t["min"]), (f"max +{t['max']}{t['unit']}", t["max"])):
            v1 = apply_tools(verts, tj["tools"], {t["id"]: val})
            hit = render.raycast(v1, faces_g, cam)
            ok = hit["face_id"] >= 0
            w = np.zeros(ok.shape)
            w[ok] = (wv[faces_g[hit["face_id"][ok]]] * hit["bary"][ok]).sum(1)
            gray = np.array([0.82, 0.82, 0.82])
            orange = np.array([0.15, 0.55, 1.0])                      # BGR
            img = (gray + (orange - gray) * w[..., None]) * render.shade(hit)[..., None]
            img[~ok] = 1.0
            img = (img * 255).astype(np.uint8)
            if outline is None:
                outline = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            else:
                img[outline] = (0, 0, 230)
            img = np.ascontiguousarray(img[y0:y0 + crop, x0:x0 + crop])
            cv2.putText(img, f"{t['id']}  {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            panels.append(img)
        imwrite(config.DEBUG / f"tool_{t['id']}.png", np.concatenate(panels, 1))


def main() -> None:
    from backend.uv import load_template
    ap = argparse.ArgumentParser(description="Burun araclari")
    ap.add_argument("--refs", action="store_true", help="sablonda referanslari bul ve kaydet")
    ap.add_argument("--test", action="store_true", help="sablon bas uzerinde arac testleri")
    ap.add_argument("--metrics", metavar="OUT_DIR", help="out/<kisi>: olcu tablosu, sablon kontrolu, debug/presets.png")
    args = ap.parse_args()
    if args.metrics:
        verts, faces, uv, tex, tj = load_output(args.metrics)
        ok = metrics_report(verts, tj)
        draw_presets(verts, faces, uv, tex, tj)
        draw_refs_profile(args.metrics, verts, tj)
        print(f"debug: {config.DEBUG / 'presets.png'}, {config.DEBUG / 'refs_profile.png'}")
        print("SONUC:", "olculer ve sablonlar tamam" if ok else "HATALI kontrol var")
        raise SystemExit(0 if ok else 1)
    v, f, masks = load_template()
    if args.test:
        from backend.export import load_uv, tools_json
        uvd = load_uv()
        refs = load_refs()
        tj = tools_json(v, f, masks, refs, uvd)
        cut = {k: c for k, (_, c) in tool_weights(v, f, masks, refs).items()}
        ok = run_tests(v[uvd["flame_index"]], uvd["faces_uv"], tj, f, cut)
        draw_tools(v[uvd["flame_index"]], uvd["faces_uv"], tj)
        print(f"debug: {config.DEBUG / 'tool_<id>.png'}")
        print("SONUC:", "tum testler gecti" if ok else "HATALI test var")
        raise SystemExit(0 if ok else 1)
    if args.refs:
        refs = find_refs_template(v, masks, template_landmarks(v, f))
        NOSE_REFS_JSON.write_text(json.dumps(refs, indent=2), encoding="utf-8")
        draw_refs(v, f, refs)
        pr = v[refs["pronasale"]]
        for name, i in refs.items():
            d = (v[i] - pr) / MM
            print(f"  {name:14s} {i:5d}  pronasale'ye gore mm: x={d[0]:6.1f} y={d[1]:6.1f} z={d[2]:6.1f}")
        print(f"yazildi: {NOSE_REFS_JSON}")


if __name__ == "__main__":
    main()
