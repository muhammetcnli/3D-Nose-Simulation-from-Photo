"""Kisinin kendi fotograflarindan UV doku.

Adimlar (texel basina):
  1. 3D konum ve normal (UV rasterinden, kisinin mesh'i uzerinde)
  2. her goruse izdusum ve bilineer ornekleme
  3. gorunurluk: kameradan texel'e isin, once baska yuzeye carpiyorsa o goruste gorunmez
  4. agirlik = max(0, cos(normal, bakis))^3 x maske: yuz derisi tam, sac / boyun derisi PERSON_W ile
     (sinif haritasindan; kiyafet, arka plan ve yakaya yakin ten hic girmez). Goz, kas, goz kuresi ve dudakta
     on disi gorusler FRONT_REGION_W ile kisilir. Kotu oturan gorusler (uyum) azaltilir ya da atilir.
  5. renk esitleme: her gorus, ondan baslayarak onceki goruslerin ortak bolgesine kanal kazanciyla uydurulur
  6. iki bantli birlestirme: alcak bant (vertex araligi) agirlikli ortalama, ince ayrinti en dik bakan gorusten
  7. gorulmeyen yerler mesh uzerinde komsu renklerle dolar; UV bosluklari push-pull ile (dikis izi olmasin)
  Kulak, boyun ve kafanin yani herkes icin genel kuralla (GENERIC_*): fotograf rengi yerine yuz kenarinin ten
  rengi (kayan fit cift kulak / sac / yaka lekesi yapmasin). Yuz maskesi ve burun bundan etkilenmez.

Kullanim:
  python -m backend.texture out/<kisi>      fit.npz'den doku + debug gorselleri
  python -m backend.texture --selftest      sentetik goruslerle dogruluk testi (fit gerektirmez)
"""
from __future__ import annotations

import argparse
import functools
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from backend import config, render
from backend.imio import imread, imwrite

POW = 3.0             # cos ussu
MASK_ERODE = 15       # px (1600 px'lik goruntude)
MASK_BLUR = 15        # px
VIS_TOL = 1e-3        # m: isinin carptigi mesafe texel'e bu kadar yakinsa gorunur
PRIOR = 1e-3          # gorulmeyen texel'lerde ortalama tene cekme gucu
PERSON_W = 0.25       # yuz maskesi disinda kalan kisi bolgesi (sac, kulak, boyun) agirligi
# 90 derece kameralari kulak bolgesinde 1-2 cm kayabilir (Muhammet): buruna yakin tam, uzakta dusuk agirlik
PROFILE_NEAR, PROFILE_FAR, PROFILE_MIN = 0.015, 0.035, 0.1
# Kotu oturan goruslerin reddi. Uyum = gorusun yuz bolgesine verecegi agirligin ne kadari fotografta yuz
# derisine (yuz maskesi) dusuyor. Kayan gorus yuzu saca / arka plana izdusurur. AGREE_LO altinda gorus dokuda
# kullanilmaz, AGREE_HI ustunde tam, arasi yumusak. On gorus hep kullanilir.
# Kalibrasyon (FEI 54 + ekip 3 kisi, 228 on-disi gorus): iyi gorusler >= 0.82 (ekip en dusuk 0.853), gozle kotu
# oturanlar 0.00-0.68 (mesh saca / arka plana kaymis). Kamera 90 yerine ~60 dereceye donup yine deriye dusen
# gorusler (FEI 31) bununla yakalanmaz; o fit'in isi.
AGREE_LO, AGREE_HI = 0.70, 0.82
# preprocess.SEG_* (seg_masks PNG degerleri)
SEG_HAIR, SEG_BODY, SEG_FACE, SEG_CLOTHES = 1, 2, 3, 4
# Yuz disi (kulak, boyun, kafanin yani) herkes icin genel kural. Bu bolgelerde fit 1-2 cm kayabilir: fotograftaki
# kulak model kulagina ve yanindaki kafa derisine kayik boyanir (cift / hayalet kulak), sac ve yaka rengi bulasir.
# Puanda onemli olan yuz ve burun; yuz maskesindeki texel'ler bu kuraldan hic etkilenmez.
#  - kulak ve boyun (GENERIC_MASKS) fotograftan renk almaz: yuz kenarinin ten rengi (GENERIC_TONE_*)
#  - yuz maskesi disinda fotografin ten pikselleri (seg yuz / vucut derisi) kendi rengi yerine bu ten rengini,
#    sac pikselleri kendi rengini verir; kiyafet ve arka plan hic vermez
#  - gecisler yumusak: bolgeye / yuz maskesine uzakliga gore GENERIC_RAMP, GENERIC_FACE_RAMP
GENERIC_MASKS = ("left_ear", "right_ear", "neck", "boundary")
GENERIC_RAMP = 0.010        # m: kulak / boyun maskesinden bu uzaklikta fotograf tam
GENERIC_FACE_RAMP = 0.010   # m: yuz maskesinden bu uzaklikta (disari) ten pikselleri tamamen ten rengine
GENERIC_SIDE = (0.055, 0.075)  # m: kulaga bu uzakliga kadar kafanin yani (ten -> ten rengi), sonrasi fotograf (alin, tepe)
GENERIC_TONE_BAND = 0.06    # m: ten rengi kulaklara bu uzakliktaki yuz texel'lerinden (yanak, sakal / golge eleniyor)
GENERIC_TONE_Q = (0.5, 0.9) # parlaklik yuzdelikleri: sakal / golge (koyu) ve parlama disarida
# Sacla kapali kulak: kulak texel'lerinin fotograflarda (gorunurluk agirlikli) sac gorunen payi bu degerin
# ustundeyse o kulak ten rengine boyanmaz, fotograf rengini (sac) korur. Karar kulak basina: kisa sacli birinde
# kulak ust kenarina kayan birkac sac pikseli (eski "kulakta sac teli" sorunu) karari degistirmez.
GENERIC_EAR_HAIR = 0.5
# Kafanin yaninda (yuz maskesi disi) fotograftaki ten yalniz kulagin dibindeki ince bantta ten rengine doner; bandin
# disinda ten pikseli hic renk vermez, bolge ustteki / arkadaki sactan mesh dolgusuyla tamamlanir. Kisa kesimde
# (fade) kafa derisi seg'de ten gorunur; eskiden kulak cevresi 3-5 cm kel bir hale gibi bej boyaniyordu.
GENERIC_EAR_SKIN = (0.006, 0.014)    # m: kulaga bu uzakliga kadar ten tam, sonra yumusakca sifir
# Hicbir fotografin iyi gormedigi sac (kafanin arka-ustu) mesh dolgusuyla puruzsuz, kask gibi boyaniyordu: dolgu payi
# kadar, fotografin iyi gordugu sactan alinan ince doku (yuksek frekans) UV'de dosenir. Uydurma; renk dolgudan gelir.
HAIR_DETAIL_SIGMA = 3.0              # px (2048 doku): yuksek gecirgen ayrimi
HAIR_DETAIL_PATCH = 192              # px: kaynak yama kenari
HAIR_DETAIL_GAIN = 1.0
# Sac bolgesinde zayif (egik acili, siluet kenarinda) gozlem dolguya yenilir; dolgunun varsayilani yuz teni degil,
# iyi gorulen sacin medyan rengi (yoksa sac + ten karisimi gri-kahve lekeler).
HAIR_PRIOR = 0.005                   # PRIOR yerine sac texel'lerinde (wsum bunun ~3 katini gecince fotograf baskin)
HAIR_KNOWN_MIN = 0.005               # sac vertex'i dolguda "bilinen" sayilmak icin en az agirlik
# Ten dolgusuna pisirilen golge: goruntuleyici dokuyu isiksiz cizer (isik fotograftan gelir), duz renkli kulak ve
# boyun kartondan kesilmis gibi durur. Fotograftaki gibi onden-yukaridan isik (Lambert, sarmal) x ortam golgesi (AO);
# yanagin (ten renginin alindigi yer) golgesine gore normalize: yanak = 1, kulak kivrimlari / cene alti koyulasir.
GENERIC_LIGHT = (0.0, 0.45, 1.0)     # kafa uzayi: +Y yukari, +Z ileri
GENERIC_AMBIENT, GENERIC_WRAP = 0.45, 0.4
GENERIC_AO_RAYS, GENERIC_AO_DIST, GENERIC_AO_STRENGTH = 48, 0.03, 0.6  # vertex basina isin, m, en fazla karartma
GENERIC_SHADE_CLIP = (0.45, 1.12)
# Yuz maskesi disinda kullanilan siniflar: sac, vucut derisi (boyun), yuz derisi. Kiyafet, arka plan ve aksesuar
# dokuya hic girmez: yesil kapusonlu boyna bulasiyordu.
SEG_USE = (SEG_HAIR, SEG_BODY, SEG_FACE)
CLOTHES_GAP = 25      # px (1600 px'lik goruntude): kiyafete bu kadar yakin ten dokuya girmez
# Iki bantli birlestirme. Fit 1-3 mm kaydiginda goruslerin ortalamasi kas / goz / biyik gibi ince ayrintiyi
# cift ve bulanik yapiyordu (Eren on gorus: tek fotograf net 0.35, ortalama 0.15). Alcak bant (vertex araliginda
# renk ve isik) tum goruslerin agirlikli ortalamasi -> dikis yok; yuksek bant (ucgenden kucuk ayrinti) agirligin
# HI_POW kuvvetiyle, pratikte o noktaya en dik bakan gorusten -> net.
HI_POW = 4.0
# Gorusler arasi renk esitleme: her gorus, onceden islenmis goruslerin (on ile baslar) ortak yuz bolgesine gore
# kanal basina tek bir kazancla olceklenir (farkli isik / pozlama: 90 derece fotograflar baska yerde cekilmis olabilir).
# Ortak bolge yalniz iki tarafin da makul aciyla gordugu yerler (OVERLAP_MIN): on gorus yanagi yandan (golgede),
# 90 derece tam karsidan (isikta) gorur; gevsek esikle kazanc golgeye gore ayarlanip profili karartiyordu (FEI 1: 0.67).
# Kazanc yarim uygulanir (log uzayinda GAIN_STRENGTH): tahmin gurultulu ve 90 derece fotograf kendi isiginda
# karsilastirilir; tam esitleme Salih sol profilini fotografindan belirgin koyu yapiyordu (fark 25 -> 32).
GAIN_STRENGTH = 0.5
GAIN_MIN, GAIN_MAX = 0.8, 1.25
# Goz, kas, goz kuresi ve dudak bolgesinde on disi goruslerin agirlik carpani: on gorus bu bolgeleri en iyi gorur,
# 1-2 mm kayan yan gorus kas / goz kapagini cift yapar; kisi her fotografta kameraya baktigi icin iris her goruste
# goz kuresinin baska yerindedir (karisinca irisde soluk 'hayalet'). On gormuyorsa yan gorus yine tek kaynaktir.
FRONT_REGION_W = 0.1
FRONT_REGIONS = ("eye_region", "left_eyeball", "right_eyeball", "lips")
VIEW_ORDER = ("front", "right45", "left45", "right90", "left90", "alt")
# Burun deligi ici: hicbir fotografin gormedigi delik ici mesh dolgusuyla ten rengi kaliyordu (alttan bakista
# burun deligi yok gibi). Delik ici, burun vertex'lerinin ortam kapanmasiyla (1.2 cm icinde carpan isin payi)
# bulunur: 3 kiside delik ici >= 0.7, kanat kivrimi <= 0.4. Gorulmeyen kismi koyu tene boyanir; fotografin iyi
# gordugu kisim (alttan fotograf) kendi rengini korur.
NOSTRIL_AO = (0.45, 0.75)     # kapanma: alt esikte 0, ust esikte tam delik ici
NOSTRIL_AO_RAYS, NOSTRIL_AO_DIST = 96, 0.012
NOSTRIL_SEEN = 0.15           # texel agirligi (~cos^3) bunun ustundeyse fotograf rengi tam korunur
NOSTRIL_DARK = 0.22           # delik ici rengi = medyan ten rengi x bu


# ----------------------------------------------------------------------------- yardimcilar

def load_fit(fit_path: Path) -> dict:
    """fit.npz (dosya ya da klasor) + goruntu ve maskeler. Yollar repo kokune goreli."""
    fit_path = Path(fit_path)
    if fit_path.is_dir():
        fit_path = fit_path / "fit.npz"
    d = np.load(fit_path, allow_pickle=False)
    fit = {k: d[k] for k in d.files}
    root = config.ROOT

    def resolve(p: str) -> Path:
        p = Path(str(p))
        return p if p.is_absolute() else root / p
    fit["images"] = [cv2.cvtColor(imread(resolve(p)), cv2.COLOR_BGR2RGB) for p in fit["image_paths"]]
    fit["masks"] = [imread(resolve(p), cv2.IMREAD_GRAYSCALE) for p in fit["face_masks"]]
    if "person_masks" in fit:
        fit["person"] = [imread(resolve(p), cv2.IMREAD_GRAYSCALE) for p in fit["person_masks"]]
    if "seg_masks" in fit:                                   # sinif haritasi (preprocess.SEG_*), yoksa None
        fit["seg"] = [imread(resolve(p), cv2.IMREAD_GRAYSCALE) if str(p) and resolve(p).is_file() else None
                      for p in fit["seg_masks"]]
    return fit


@functools.lru_cache(maxsize=1)
def _flame_masks() -> dict:
    import pickle
    with open(config.FLAME_MASKS, "rb") as fh:
        return {k: np.asarray(v, np.int64) for k, v in pickle.load(fh, encoding="latin1").items()}


def flame_mask(name: str) -> np.ndarray:
    return _flame_masks()[name].copy()


def nose_vertices() -> np.ndarray:
    return flame_mask("nose")


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])        # alan agirlikli
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def soft_mask(mask: np.ndarray) -> np.ndarray:
    """0/255 maske -> asindirilmis ve yumusatilmis 0..1."""
    m = (mask > 127).astype(np.uint8)
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MASK_ERODE + 1,) * 2))
    k = 2 * MASK_BLUR + 1
    return cv2.GaussianBlur(m.astype(np.float32), (k, k), MASK_BLUR / 2.0)


def seg_use_mask(seg: np.ndarray) -> np.ndarray:
    """Sinif haritasi -> dokuda kullanilacak sac + ten maskesi (0/255). Kiyafete CLOTHES_GAP px'ten yakin ten atilir:
    yaka kenarinda segmentasyon birkac px tasar ve kumasin rengi boyna yansir (alttan fotografta yesil V cizgisi)."""
    ok = np.isin(seg, SEG_USE)
    clothes = (seg == SEG_CLOTHES).astype(np.uint8)
    if clothes.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLOTHES_GAP + 1,) * 2)
        ok &= cv2.dilate(clothes, k) == 0
    return ok.astype(np.uint8) * 255


def push_pull(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Bilinmeyen piksellere en yakin bilinen renklerin yumusak uzantisini yazar (piramit)."""
    levels_c, levels_w = [img * known[..., None]], [known.astype(np.float32)]
    while levels_w[-1].shape[0] > 1:
        c, w = levels_c[-1], levels_w[-1]
        h, wd = w.shape[0] // 2, w.shape[1] // 2
        cs = c.reshape(h, 2, wd, 2, -1).sum((1, 3))
        ws = w.reshape(h, 2, wd, 2).sum((1, 3))
        levels_c.append(cs / np.maximum(ws, 1e-8)[..., None] * np.minimum(ws, 1.0)[..., None])
        levels_w.append(np.minimum(ws, 1.0))
    col = levels_c[-1] / np.maximum(levels_w[-1], 1e-8)[..., None]
    for c, w in zip(reversed(levels_c[:-1]), reversed(levels_w[:-1])):
        up = np.repeat(np.repeat(col, 2, 0), 2, 1)
        col = c + (1.0 - w)[..., None] * up                   # c zaten w ile carpilmis
    out = img.copy()
    out[~known] = col[~known]
    return out


# ----------------------------------------------------------------------------- bake

def bake(fit_npz_path: str | Path, debug: bool = False) -> np.ndarray:
    """Pipeline girisi: fit.npz -> (S, S, 3) uint8 RGB doku (S = uv.npz'deki tex_size, varsayilan 2048)."""
    from backend.export import load_uv
    fit = load_fit(Path(fit_npz_path))
    verts, faces = fit["vertices"].astype(np.float64), fit["faces"].astype(np.int64)
    uvd = load_uv()
    tex, info = bake_views(verts, faces, uvd, views_from_fit(fit), debug=debug)
    print(f"[texture] gorulen texel %{100 * info['seen']:.1f}, kapsama "
          + ", ".join(f"{k} %{100 * c:.0f}" for k, c in info["coverage"].items())
          + ", uyum " + ", ".join(f"{k} {a:.2f}" + ("" if info["view_factor"][k] == 1 else f" (x{info['view_factor'][k]:.2f})")
                                   for k, a in info["agreement"].items())
          + ", sure " + ", ".join(f"{k} {v:.1f}" for k, v in info["time"].items()) + " sn")
    if "ear_hair" in info:
        print("[texture] kulak sac payi " + ", ".join(f"{k} {f:.2f}" for k, f in info["ear_hair"].items())
              + f" (> {GENERIC_EAR_HAIR}: sacla kapali, ten dolgusu yok)")
    if debug:
        write_debug("", verts, faces, uvd, tex, info)
    return tex


FILL_SCREEN = 1e-4    # harmonik dolguda ortalama rengine cekme (gorulen vertex'i olmayan bilesenler icin)


@functools.lru_cache(maxsize=1)
def inner_mouth_faces() -> np.ndarray:
    """(F,) bool: agiz ici ve dudak temas yuzeyi ucgenleri. Fotograftan renk almazlar, dudak renginden
    mesh dolgusuyla boyanirlar.

    - agiz ici: sablonda (dudaklar kapali) dudak maskesinde olup 6 standart gorunumun hicbirinden gorunmeyenler
    - temas yuzeyi: ust dudagin alti / alt dudagin ustu (normal asagi ya da yukari). Fotograflarda hep yatik
      gorulur; fit'teki 1-2 mm kayma ile yanak ya da dis rengi alip agiz koselerinde acik leke yapiyordu.
    """
    from backend.uv import load_template
    v, f, masks = load_template()
    lips = np.isin(f, masks["lips"]).all(1)
    vis = np.zeros(len(f), bool)
    for vw in render.VIEW_DIRS:
        fid = render.raycast(v, f, render.camera(vw, 768))["face_id"]
        vis[np.unique(fid[fid >= 0])] = True
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    contact = (np.abs(fn[:, 1]) > 0.6) & (fn[:, 2] < 0.75)
    return lips & (~vis | contact)


def mesh_fill(n_verts: int, faces: np.ndarray, tri: np.ndarray, b: np.ndarray, acc: np.ndarray,
              wsum: np.ndarray, seen: np.ndarray, default: np.ndarray, known_min=1e-3) -> np.ndarray:
    """Her texel icin dolgu rengi (len(tri),3).

    1) Gorulen texel'lerin rengi barycentric agirlikla vertex'lere toplanir.
    2) Rengi olmayan vertex'ler komsularinin ortalamasi olur (mesh Laplace, bilinenler sabit). Hic gorulen
       vertex'i olmayan bilesenler (FILL_SCREEN ile) 'default' renge gider.
    3) Texel'e barycentric ile geri.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    wv = np.zeros(n_verts)
    cv = np.zeros((n_verts, 3))
    for k in range(3):
        wk = b[seen, k] * wsum[seen]
        wv += np.bincount(tri[seen, k], weights=wk, minlength=n_verts)
        for c in range(3):
            cv[:, c] += np.bincount(tri[seen, k], weights=b[seen, k] * acc[seen, c], minlength=n_verts)
    known = wv > known_min                                   # known_min: sayi ya da vertex basina dizi
    default = np.asarray(default, np.float64)
    vcol = np.tile(default, (n_verts, 1)) if default.ndim == 1 else default.copy()
    vcol[known] = cv[known] / wv[known, None]
    unk = np.nonzero(~known)[0]
    if len(unk):
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts)).tocsr()
        A = ((A + A.T) > 0).astype(np.float64)
        deg = np.asarray(A.sum(1)).ravel()
        Auu = A[unk][:, unk]
        Auk = A[unk][:, np.nonzero(known)[0]]
        M = sp.diags(deg[unk] + FILL_SCREEN) - Auu
        rhs = Auk @ vcol[known] + FILL_SCREEN * (default[None] if default.ndim == 1 else default[unk])
        vcol[unk] = np.stack([spsolve(M.tocsc(), rhs[:, c]) for c in range(3)], 1)
    return (vcol[tri] * b[:, :, None]).sum(1)


def view_agreement(geo: np.ndarray, face_t: np.ndarray, mask: np.ndarray, u: np.ndarray, y: np.ndarray) -> float:
    """Gorusun yuz bolgesi texel'lerine verdigi agirligin fotografta yuz maskesine dusen orani (0..1).
    Yuzu neredeyse hic gormuyorsa 1 (yargilanacak bir sey yok)."""
    sel = (geo > 1e-4) & face_t
    tot = geo[sel].sum()
    if tot < 1.0:
        return 1.0
    H, W = mask.shape[:2]
    ui = np.clip(np.round(u[sel]).astype(np.int64), 0, W - 1)
    yi = np.clip(np.round(y[sel]).astype(np.int64), 0, H - 1)
    return float((geo[sel] * (mask[yi, ui] > 127)).sum() / tot)


def generic_shade(scene, verts: np.ndarray, vn: np.ndarray, tri: np.ndarray, b: np.ndarray, N: np.ndarray,
                  sel: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Ten dolgusu icin texel basina golge carpani (sel disi 1). ref: normalize edilecek texel'ler (yanak).

    Lambert texel normaliyle; AO vertex basina (pürüzsüz, gurultusuz) hesaplanip barisentrik dagitilir."""
    L = np.asarray(GENERIC_LIGHT, np.float64)
    L /= np.linalg.norm(L)
    lam = np.clip((N @ L + GENERIC_WRAP) / (1.0 + GENERIC_WRAP), 0.0, 1.0)
    base = GENERIC_AMBIENT + (1.0 - GENERIC_AMBIENT) * lam
    vsel = np.unique(tri[sel])                                 # golgesi gereken texel'lerin vertex'leri
    ao_v = np.ones(len(verts))
    if len(vsel):
        rng = np.random.default_rng(0)                          # tekrarlanabilir
        n = len(vsel) * GENERIC_AO_RAYS
        nv = np.repeat(vn[vsel], GENERIC_AO_RAYS, 0)
        r = rng.normal(size=(n, 3))
        d = nv + r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)   # kosinus agirlikli yarikure
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        org = np.repeat(verts[vsel], GENERIC_AO_RAYS, 0) + nv * 5e-4
        th = scene.cast_rays(o3d.core.Tensor(np.concatenate([org, d], 1).astype(np.float32)))["t_hit"].numpy()
        hit = (th < GENERIC_AO_DIST).reshape(len(vsel), GENERIC_AO_RAYS).mean(1)
        ao_v[vsel] = 1.0 - GENERIC_AO_STRENGTH * hit
    ao = (ao_v[tri] * b).sum(1)
    ref_v = float(np.median(base[ref])) if ref.any() else 1.0
    out = np.ones(len(N))
    out[sel] = np.clip(base[sel] * ao[sel] / max(ref_v, 1e-6), *GENERIC_SHADE_CLIP)
    return out


def hair_detail(tex: np.ndarray, rr: np.ndarray, cc: np.ndarray, tri: np.ndarray, b: np.ndarray,
                conf: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Dolguyla boyanan sac texel'lerine, iyi gorulen sactan alinan parlaklik detayi (UV'de dosenmis yama)."""
    S = tex.shape[0]
    sc = np.zeros(int(tri.max()) + 1)
    sc[flame_mask("scalp")] = 1.0
    scalp_t = (sc[tri] * b).sum(1) * keep                      # kulak / boyun dolgusu haric
    good = np.zeros((S, S), np.float32)
    good[rr, cc] = (scalp_t > 0.9) & (conf > 0.75)
    h = None
    for P in (HAIR_DETAIL_PATCH, HAIR_DETAIL_PATCH // 2, HAIR_DETAIL_PATCH // 4):   # tamamen sacla dolu yama
        dens = cv2.boxFilter(good, -1, (P, P))
        q = P // 2
        dens[:q], dens[-q:], dens[:, :q], dens[:, -q:] = 0, 0, 0, 0
        if dens.max() > 0.9:
            h = q
            cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
            break
    if h is None:
        return tex
    lum = tex.mean(2)
    k = int(6 * HAIR_DETAIL_SIGMA) | 1
    hp = lum - cv2.GaussianBlur(lum, (k, k), HAIR_DETAIL_SIGMA)
    patch = hp[cy - h:cy + h, cx - h:cx + h] * good[cy - h:cy + h, cx - h:cx + h]
    D = np.tile(patch, (S // patch.shape[0] + 1, S // patch.shape[1] + 1))[:S, :S]
    a = np.clip(1.0 - conf, 0.0, 1.0) * scalp_t * HAIR_DETAIL_GAIN
    out = tex.copy()
    out[rr, cc] += (a * D[rr, cc])[:, None]
    return out


def nostril_cavity(scene, verts: np.ndarray, vn: np.ndarray, tri: np.ndarray, b: np.ndarray,
                   nose_idx: np.ndarray) -> np.ndarray:
    """Texel basina burun deligi ici payi (0..1): burun vertex'lerinin ortam kapanmasi, NOSTRIL_AO ile yumusak."""
    rng = np.random.default_rng(0)                              # tekrarlanabilir
    nv = np.repeat(vn[nose_idx], NOSTRIL_AO_RAYS, 0)
    r = rng.normal(size=nv.shape)
    d = nv + r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)   # kosinus agirlikli yarikure
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    org = np.repeat(verts[nose_idx], NOSTRIL_AO_RAYS, 0) + nv * 3e-4
    th = scene.cast_rays(o3d.core.Tensor(np.concatenate([org, d], 1).astype(np.float32)))["t_hit"].numpy()
    ao = (th < NOSTRIL_AO_DIST).reshape(len(nose_idx), NOSTRIL_AO_RAYS).mean(1)
    c = np.clip((ao - NOSTRIL_AO[0]) / (NOSTRIL_AO[1] - NOSTRIL_AO[0]), 0.0, 1.0)
    cv = np.zeros(len(verts))
    cv[nose_idx] = c * c * (3 - 2 * c)
    return (cv[tri] * b).sum(1)


OVERLAP_MIN = 0.2     # renk esitlemede iki gorusun de bu ortalama agirliktan (~cos^3, < 54 derece) fazla gordugu vertex'ler


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, 0.5 * cw[-1]), len(x) - 1)])


def vertex_colors(n_verts: int, tri: np.ndarray, b: np.ndarray, w: np.ndarray,
                  col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Texel renklerinin (agirlik w) barycentric agirlikli ortalamasi vertex'lere. Donus: renk (n,3), toplam agirlik (n,)."""
    wv = np.zeros(n_verts)
    cv = np.zeros((n_verts, 3))
    for k in range(3):
        wk = b[:, k] * w
        wv += np.bincount(tri[:, k], weights=wk, minlength=n_verts)
        for c in range(3):
            cv[:, c] += np.bincount(tri[:, k], weights=wk * col[:, c], minlength=n_verts)
    known = wv > 1e-12
    cv[known] /= wv[known, None]
    return cv, wv


def blend_two_band(n_verts: int, tri: np.ndarray, b: np.ndarray, face_v: np.ndarray, used: list,
                   acc: np.ndarray, wsum: np.ndarray) -> dict[str, list[float]]:
    """Gorusleri iki bantta birlestirir; acc / wsum = sonuc rengi olacak sekilde acc ve wsum'u doldurur.

    used: [(ad, sel, agirlik, renk)] on gorus basta. Her gorus icin:
      alcak bant = gorusun vertex renkleri (vertex_colors) texel'e barycentric ile geri; yuksek = renk - alcak
      kazanc    = onceki goruslerin ortak yuz vertex'lerinde log oranin agirlikli medyani (kanal basina)
    Alcak bant agirlikla, yuksek bant (agirlik / texel'deki en buyuk agirlik)^HI_POW ile ortalanir.
    Donus: gorus -> kanal kazanclari.
    """
    cnt = np.zeros(n_verts)                                  # vertex basina toplam texel payi (ortalama agirlik icin)
    for k in range(3):
        cnt += np.bincount(tri[:, k], weights=b[:, k], minlength=n_verts)
    cnt = np.maximum(cnt, 1e-12)
    used = [(name, np.flatnonzero(sel), ws, col) for name, sel, ws, col in used]
    wmax = np.zeros(len(wsum))
    for _, ix, ws, _ in used:
        wmax[ix] = np.maximum(wmax[ix], ws)
    hacc = np.zeros_like(acc)
    hsum = np.zeros_like(wsum)
    ref_c, ref_w = np.zeros((n_verts, 3)), np.zeros(n_verts)
    gains = {}
    for name, ix, ws, col in used:
        ts, bs = tri[ix], b[ix]
        V, wv = vertex_colors(n_verts, ts, bs, ws, col)
        vw = wv / cnt
        g = np.ones(3)
        ov = face_v & (vw > OVERLAP_MIN) & (ref_w > OVERLAP_MIN)
        if ov.sum() >= 30:
            lr = np.log(np.maximum(ref_c[ov] / ref_w[ov, None], 1.0)) - np.log(np.maximum(V[ov], 1.0))
            wt = np.minimum(vw[ov], ref_w[ov])
            g = np.clip(np.exp(GAIN_STRENGTH * np.array([_wmedian(lr[:, c], wt) for c in range(3)])),
                        GAIN_MIN, GAIN_MAX)
        gains[name] = [round(float(x), 3) for x in g]
        ref_c += (vw[:, None] * g) * V
        ref_w += vw
        bb = bs * (wv[ts] > 1e-12)                           # rengi olan vertex'lerle yeniden normalize
        bb /= np.maximum(bb[:, 0] + bb[:, 1] + bb[:, 2], 1e-12)[:, None]
        low = V[ts[:, 0]] * bb[:, :1] + V[ts[:, 1]] * bb[:, 1:2] + V[ts[:, 2]] * bb[:, 2:]
        s = (ws / np.maximum(wmax[ix], 1e-12)) ** HI_POW
        acc[ix] += (ws[:, None] * g) * low
        wsum[ix] += ws
        hacc[ix] += (s[:, None] * g) * (col - low)
        hsum[ix] += s
    ok = hsum > 0
    acc[ok] += wsum[ok, None] * hacc[ok] / hsum[ok, None]
    return gains


def bake_views(verts: np.ndarray, faces: np.ndarray, uvd: dict, views: list[dict], debug: bool = True,
               nose_idx: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Doku uret. verts (5023,3) kisinin mesh'i, faces FLAME ucgenleri (UV ucgen sirasi ile ayni).

    views: [{name, K, R, t, image (H,W,3 RGB uint8), mask (H,W 0..255), person (istege bagli)}]
    Donus: texture (S,S,3 RGB uint8), info (sureler, goruslere gore kapsama, agirlik haritalari).
    """
    from scipy.spatial import cKDTree
    t0 = time.perf_counter()
    S = int(uvd["tex_size"])
    fid = uvd["face_id"]
    valid = fid >= 0
    rr, cc = np.nonzero(valid)
    tf = fid[rr, cc]
    b = uvd["bary"][rr, cc].astype(np.float64)
    tri = faces[tf]
    P = (verts[tri] * b[:, :, None]).sum(1)
    vn = vertex_normals(verts.astype(np.float64), faces)
    N = (vn[tri] * b[:, :, None]).sum(1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    # 90 derece goruslerin agirlik carpani: buruna uzakliga gore 1 -> PROFILE_MIN
    if any("90" in str(v["name"]) for v in views):
        nidx = nose_vertices() if nose_idx is None else nose_idx
        dn = cKDTree(verts[nidx]).query(P, k=1)[0]
        tt = np.clip((dn - PROFILE_NEAR) / (PROFILE_FAR - PROFILE_NEAR), 0.0, 1.0)
        profile_w = 1.0 - (1.0 - PROFILE_MIN) * tt * tt * (3 - 2 * tt)
    # Kisi maskesi kiyafeti de kapsar: boyun bolgesinde kullanilmaz (tisort rengi boyna bulasmasin)
    person_ok = np.ones(len(P), bool)
    if any(v.get("person") is not None and v.get("seg") is None for v in views):
        neck = np.zeros(len(verts), bool)
        neck[flame_mask("neck")] = True
        person_ok = ~neck[tri].any(1)
    photo_ok = ~inner_mouth_faces()[tf] if len(faces) == len(inner_mouth_faces()) else np.ones(len(P), bool)
    face = np.zeros(len(verts), bool)
    face[flame_mask("face")] = True
    face_t = face[tri].all(1)
    generic =len(verts) == 5023 and all(v.get("seg") is not None for v in views)   # FLAME mesh + seg haritalari
    if generic:
        sm = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0.0, 1.0))
        ear_t = {}                                                       # texel kulak icinde mi (kulak basina)
        for k in ("left_ear", "right_ear"):
            in_k = np.zeros(len(verts))
            in_k[flame_mask(k)] = 1.0
            ear_t[k] = (in_k[tri] * b).sum(1) > 0.5
        hacc, hsum = np.zeros(len(P)), np.zeros(len(P))                 # sac payi (gorunurluk agirlikli)
        ears = np.concatenate([flame_mask("left_ear"), flame_mask("right_ear")])
        d_ear = cKDTree(verts[ears]).query(verts, k=1)[0]
        face_v = sm(1.0 - cKDTree(verts[face]).query(verts, k=1)[0] / GENERIC_FACE_RAMP)
        side_v = sm((GENERIC_SIDE[1] - d_ear) / (GENERIC_SIDE[1] - GENERIC_SIDE[0]))
        out_t = (((1.0 - face_v) * side_v)[tri] * b).sum(1)              # 0: yuz maskesi / alin / tepe, 1: kafanin yani
        ring_t = sm((GENERIC_EAR_SKIN[1] - (d_ear[tri] * b).sum(1)) / (GENERIC_EAR_SKIN[1] - GENERIC_EAR_SKIN[0]))
        band_t = face_t & ((d_ear[tri] * b).sum(1) < GENERIC_TONE_BAND)
        tone_w = np.zeros(len(P))
    freg = np.zeros(len(verts))                              # goz / kas / dudak: on gorus bolgesi (0..1, yumusak)
    for name in FRONT_REGIONS:
        freg[flame_mask(name)] = 1.0
    front_reg = (freg[tri] * b).sum(1)
    t1 = time.perf_counter()

    acc = np.zeros((len(P), 3))
    wsum = np.zeros(len(P))
    info = {"coverage": {}, "weights": {}, "agreement": {}, "view_factor": {}}
    per_view = []
    for v in views:
        R, t, K = np.asarray(v["R"], np.float64), np.asarray(v["t"], np.float64), np.asarray(v["K"], np.float64)
        C = -R.T @ t
        xc = P @ R.T + t
        z = xc[:, 2]
        u = K[0, 0] * xc[:, 0] / z + K[0, 2]
        y = K[1, 1] * xc[:, 1] / z + K[1, 2]
        H, W = v["image"].shape[:2]
        inside = (z > 0) & (u >= 0) & (u < W) & (y >= 0) & (y < H)
        d = C - P
        dist = np.linalg.norm(d, axis=1)
        d /= dist[:, None]
        cos = np.clip((N * d).sum(1), 0.0, 1.0)
        cand = inside & (cos > 0)
        # gorunurluk
        idx = np.nonzero(cand)[0]
        rays = np.concatenate([np.broadcast_to(C, (len(idx), 3)), -d[idx]], 1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis = np.zeros(len(P), bool)
        vis[idx] = np.abs(hit - dist[idx]) < VIS_TOL
        m = render.sample_bilinear(soft_mask(v["mask"]), u, y)
        if v.get("seg") is not None:                             # sac + ten (boyun dahil); kiyafet / arka plan asla
            mp = render.sample_bilinear(soft_mask(seg_use_mask(v["seg"])), u, y)
            m = np.maximum(m, PERSON_W * mp)
        elif v.get("person") is not None:                        # sinif haritasi yoksa: kisi maskesi, boyun haric
            mp = render.sample_bilinear(soft_mask(v["person"]), u, y)
            # sert kapi: bulanik kuyruk siluet kenarinda arka plan rengi tasimasin (sisirilen sac kabugu siluete degir)
            mp *= render.sample_bilinear(cv2.erode((v["person"] > 127).astype(np.uint8),
                                                   np.ones((9, 9), np.uint8)).astype(np.float32), u, y) > 0.99
            m = np.maximum(m, PERSON_W * mp * person_ok)
        ts = None
        if generic:                                              # yuz disi: ten -> ten rengi, sac -> kendi rengi
            kb = 2 * MASK_BLUR + 1
            skin_m = cv2.GaussianBlur(np.isin(v["seg"], (SEG_FACE, SEG_BODY)).astype(np.float32), (kb, kb),
                                      MASK_BLUR / 2.0)
            skin_m = render.sample_bilinear(skin_m, u, y) * ring_t        # kulak dibindeki bant disinda ten yok
            # yalniz kesin sac pikselleri: maske 2 px asindirilir, sert esik. Bulanik kenar kulak / ten rengi tasirsa
            # kayik fotograf kulagi kafanin yanina hayalet leke olarak duser.
            hair_er = cv2.erode((v["seg"] == SEG_HAIR).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            hair_m = PERSON_W * np.clip(2.0 * render.sample_bilinear(hair_er, u, y) - 1.0, 0.0, 1.0)
            m = (1.0 - out_t) * m + out_t * np.maximum(skin_m, hair_m)
            ts = np.clip(out_t * skin_m / np.maximum(m, 1e-6), 0.0, 1.0)  # agirligin ten rengine giden payi
        geo = np.where(vis & photo_ok, cos ** POW, 0.0)          # maskesiz agirlik (uyum olcumu icin)
        if "90" in str(v["name"]):
            geo *= profile_w
        if generic:
            hacc += geo * render.sample_bilinear((v["seg"] == SEG_HAIR).astype(np.float32), u, y)
            hsum += geo
        w = geo * m
        info["agreement"][v["name"]] = view_agreement(geo, face_t, v["mask"], u, y)
        sel = w > 1e-4
        per_view.append((v["name"], sel, w[sel], render.sample_bilinear(v["image"], u[sel], y[sel]),
                         None if ts is None else ts[sel]))
        if debug:
            wm = np.zeros((S, S), np.float32)
            wm[rr, cc] = w
            info["weights"][v["name"]] = wm
    used = []
    for name, sel, ws, col, tsel in per_view:
        a = info["agreement"][name]
        k = 1.0 if name == "front" else float(np.clip((a - AGREE_LO) / (AGREE_HI - AGREE_LO), 0.0, 1.0))
        k = k * k * (3 - 2 * k)                                  # smoothstep
        info["view_factor"][name] = k
        info["coverage"][name] = float(sel.mean()) if k > 0 else 0.0
        if k > 0:
            ws = k * ws
            if name != "front":
                ws = ws * (1.0 - (1.0 - FRONT_REGION_W) * front_reg[sel])
            if tsel is not None:                                 # ten dolgusuna giden pay fotograf karisimina girmez
                tone_w[sel] += ws * tsel
                ws = ws * (1.0 - tsel)
            used.append((name, sel, ws, col))
    used.sort(key=lambda x: VIEW_ORDER.index(x[0]) if x[0] in VIEW_ORDER else len(VIEW_ORDER))
    info["gain"] = blend_two_band(len(verts), tri, b, face, used, acc, wsum)
    if generic:                                                 # kulak / boyun bolgesi; sacla kapali kulak haric
        wsum += tone_w                                          # (ince ayrinti yalniz fotograf payiyla tasindi)
        info["ear_hair"], skip = {}, []
        for k, et in ear_t.items():
            s_ = hsum[et].sum()
            frac = float(hacc[et].sum() / s_) if s_ > 1e-6 else 0.0
            info["ear_hair"][k] = round(frac, 3)
            if frac > GENERIC_EAR_HAIR:
                skip.append(k)
        reg = np.unique(np.concatenate([flame_mask(k) for k in GENERIC_MASKS if k not in skip]))
        d_reg = cKDTree(verts[reg]).query(verts, k=1)[0]
        keep = (sm(d_reg / GENERIC_RAMP)[tri] * b).sum(1)              # 0: kulak / boyun, 1: fotograf
    t2 = time.perf_counter()

    seen = wsum > 1e-4
    if generic:                                                 # yuz kenarinin ten rengi (yuz texel'lerinde tone_w = 0)
        band = seen & band_t
        src = band if band.sum() > 200 else seen & face_t
        tone = np.array([200.0, 160.0, 140.0])
        if src.sum() > 10:
            c = acc[src] / wsum[src, None]
            lum = c @ np.array([0.299, 0.587, 0.114])
            lo, hi = np.quantile(lum, GENERIC_TONE_Q)
            tone = c[(lum >= lo) & (lum <= hi)].mean(0)
        shade = generic_shade(scene, verts, vn, tri, b, N, (tone_w > 0) | (keep < 0.999), src)
        acc += tone_w[:, None] * (shade[:, None] * tone[None])
        info["generic_tone"] = tone
    # Gorulmeyen yerlerin dolgu rengi: yalniz yuz (ten) bolgesinin ortalamasi, sac karismasin
    skin = seen & face[tri].all(1)
    src = skin if skin.sum() > 1000 else seen
    # medyan: sakal / kas / goz gibi koyu bolgeler ten rengini koyulastirmasin
    mean = (np.median(acc[src] / wsum[src, None], axis=0)) if src.any() else np.array([200.0, 160.0, 140.0])
    # gorulmeyen -> komsu gorulen renklerin mesh uzerinde yayilimi (dudak arasi, burun deligi, kafa arkasi)
    prior_t, default, known_min = PRIOR, mean, 1e-3
    if generic:                                                 # sac: zayif gozlem dolguya, dolgu sac renginde
        sc_v = np.zeros(len(verts))
        sc_v[flame_mask("scalp")] = 1.0
        scalp_t = (sc_v[tri] * b).sum(1) * keep
        good = seen & (scalp_t > 0.9) & (wsum > 3 * HAIR_PRIOR)
        if good.sum() > 500:
            hair = np.median(acc[good] / wsum[good, None], axis=0)
            default = np.where(sc_v[:, None] > 0.5, hair[None], mean[None])
            known_min = np.where(sc_v > 0.5, HAIR_KNOWN_MIN, 1e-3)
            info["hair_color"] = hair
        prior_t = PRIOR + (HAIR_PRIOR - PRIOR) * scalp_t
    fill = mesh_fill(len(verts), faces, tri, b, acc, wsum, seen, default, known_min)
    col = (acc + np.multiply(prior_t, 1.0)[..., None] * fill) / (wsum + prior_t)[:, None]      # yumusak gecis
    if generic:
        col = keep[:, None] * col + (1.0 - keep)[:, None] * (shade[:, None] * tone[None])
    if len(verts) == 5023:                                      # burun deligi ici: gorulmeyen kisim koyu ten
        cav = nostril_cavity(scene, verts, vn, tri, b, nose_vertices())
        # gorulme payi vertex'te ortalanir: delik agzinda yatik bakan gorusun gorunurlugu texel'den texel'e
        # ziplar, texel basina karartma benekli cikiyordu
        sk = np.clip(wsum / NOSTRIL_SEEN, 0.0, 1.0)
        sv, cn = np.zeros(len(verts)), np.zeros(len(verts))
        for j in range(3):
            sv += np.bincount(tri[:, j], weights=b[:, j] * sk, minlength=len(verts))
            cn += np.bincount(tri[:, j], weights=b[:, j], minlength=len(verts))
        sk = ((sv / np.maximum(cn, 1e-12))[tri] * b).sum(1)
        a = cav * (1.0 - sk * sk * (3 - 2 * sk))
        col = (1.0 - a)[:, None] * col + a[:, None] * (NOSTRIL_DARK * mean)[None]
        info["nostril_texels"] = int((a > 0.5).sum())
    tex = np.zeros((S, S, 3), np.float32)
    tex[rr, cc] = col
    tex = push_pull(tex, valid)
    if generic:
        tex = hair_detail(tex, rr, cc, tri, b, wsum / (wsum + prior_t), keep)
    t3 = time.perf_counter()
    info.update(seen=float(seen.mean()), time={"hazirlik": t1 - t0, "goruntuler": t2 - t1, "doldurma": t3 - t2})
    return tex.clip(0, 255).astype(np.uint8), info


def views_from_fit(fit: dict) -> list[dict]:
    return [{"name": str(n), "K": fit["K"][i], "R": fit["R"][i], "t": fit["t"][i],
             "image": fit["images"][i], "mask": fit["masks"][i],
             "person": fit["person"][i] if "person" in fit else None,
             "seg": fit["seg"][i] if "seg" in fit else None} for i, n in enumerate(fit["view_names"])]


def write_debug(prefix: str, verts: np.ndarray, faces: np.ndarray, uvd: dict, tex: np.ndarray, info: dict) -> None:
    """texture.png, texture_weights_<gorus>.png, texture_views.png (6 standart gorunum)."""
    imwrite(config.DEBUG / f"{prefix}texture.png", cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
    for name, wm in info["weights"].items():
        imwrite(config.DEBUG / f"{prefix}texture_weights_{name}.png",
                cv2.resize((wm * 255).clip(0, 255).astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_AREA))
    tiles = [render.render_textured(verts, faces, uvd["uv"], uvd["faces_uv"], tex, vw, 400)
             for vw in ("front", "right45", "left45", "right90", "left90", "bottom")]
    imwrite(config.DEBUG / f"{prefix}texture_views.png",
            np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0))


# ----------------------------------------------------------------------------- self test

def selftest() -> bool:
    """Bilinen bir dokuyla sentetik fotograflar render edip geri bake eder ve karsilastirir."""
    from backend.export import load_uv
    from backend.uv import load_template
    v, f, _ = load_template()
    uvd = load_uv()
    S = int(uvd["tex_size"])
    fid = uvd["face_id"]
    valid = fid >= 0
    rr, cc = np.nonzero(valid)
    P = (v[f[fid[rr, cc]]] * uvd["bary"][rr, cc][:, :, None]).sum(1)
    # Gercek doku: 3D konuma bagli yumusak desen (UV'den bagimsiz, dikislerde surekli)
    gt = np.zeros((S, S, 3), np.float32)
    gt[rr, cc] = 128 + 100 * np.sin(np.stack([P[:, 0] * 90, P[:, 1] * 70 + 1, P[:, 2] * 80 + 2], 1))
    gt = push_pull(gt, valid).clip(0, 255).astype(np.uint8)

    views = []
    for name in ("front", "right45", "left45", "right90", "left90"):
        cam = render.camera(name, 1200)
        img = render.render_textured(v, f, uvd["uv"], uvd["faces_uv"], gt, name, 1200)
        hit = render.raycast(v, f, cam)
        mask = ((hit["face_id"] >= 0) * 255).astype(np.uint8)
        views.append({"name": name, "K": cam["K"], "R": cam["R"], "t": cam["t"],
                      "image": cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "mask": mask})
    t0 = time.perf_counter()
    tex, info = bake_views(v, f, uvd, views)
    dt = time.perf_counter() - t0

    # Hata: en az bir goruste guclu agirlikla gorulen texel'lerde
    wmax = np.max(np.stack(list(info["weights"].values())), 0)
    strong = valid & (wmax > 0.3)
    err = np.abs(tex.astype(np.float32) - gt.astype(np.float32)).mean(-1)[strong]
    write_debug("selftest_", v, f, uvd, tex, info)
    imwrite(config.DEBUG / "selftest_texture_gt.png", cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
    print(f"self test: {strong.sum()} texel, ortalama hata {err.mean():.2f}/255, %99'luk {np.percentile(err, 99):.1f}/255, "
          f"gorulen texel %{100 * info['seen']:.1f}, sure {dt:.1f} sn {info['time']}")
    ok = err.mean() < 3.0 and np.percentile(err, 99) < 20
    print("SONUC:", "gecti" if ok else "HATALI")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="UV doku")
    ap.add_argument("fit_dir", nargs="?", help="fit.npz iceren klasor (out/<kisi>)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if not a.fit_dir:
        ap.error("fit_dir ya da --selftest")
    t0 = time.perf_counter()
    tex = bake(Path(a.fit_dir), debug=True)
    print(f"doku {tex.shape} {tex.dtype}, toplam {time.perf_counter() - t0:.1f} sn, debug: {config.DEBUG}")


if __name__ == "__main__":
    main()
