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
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
# ±90° gorusler goz bolgesinin cevresinde de (burun koku, ic goz kosesi yani) kisilir: profilde bu yuzey sıyirarak
# gorulur ve modelin gozu fotograftakinden birkac mm geride kalinca (basik orta yuz, alcak burun koku) fotograftaki
# goz / kirpik burun kokune boyaniyordu (Commons mugshot seti). On ve 45° bu bolgeyi dik gorur. Goz bolgesine
# uzaklik (m): ilkinde tam kisma, ikincisinde etkisiz.
EYE_MARGIN_90 = (0.006, 0.012)
VIEW_ORDER = ("front", "right45", "left45", "right90", "left90", "alt")
# Burun deligi ici: hicbir fotografin gormedigi delik ici mesh dolgusuyla ten rengi kaliyordu (alttan bakista
# burun deligi yok gibi). Delik ici, burun vertex'lerinin ortam kapanmasiyla (1.2 cm icinde carpan isin payi)
# bulunur: 3 kiside delik ici >= 0.7, kanat kivrimi <= 0.4. Gorulmeyen kismi koyu tene boyanir; fotografin iyi
# gordugu kisim (alttan fotograf) kendi rengini korur.
# Delik ici tek renk koyu leke degil: burnun saglam ten rengi derinlige gore yumusak bir gradyanla koyulasir
# (delik agzindaki ic duvar NOSTRIL_SHADE[0], en derin NOSTRIL_SHADE[1]); gecis NOSTRIL_AO ile yumusak.
NOSTRIL_AO = (0.40, 0.60)     # kapanma: alt esikte koyulasma baslar, ust esikte tam
# Delik agzi FLAME'de ~11 koseli: karartma payi doku uzayinda NOSTRIL_SOFT_MM ile yumusatilir (cokgen kenar yerine
# yumusak kenar). AO delik icinde hep ~0.9, derinlik vermez: derinlik = delik ici alaninin daha genis yumusatilmisi
# (NOSTRIL_DEPTH_SOFT_MM), merkezde 1, kenara dogru azalir -> alttan bakista merkez koyu, kenarlar acik.
NOSTRIL_SOFT_MM, NOSTRIL_DEPTH_SOFT_MM = 0.8, 1.6
NOSTRIL_DEPTH = (0.35, 0.75)  # yumusatilmis delik ici payi: bu aralikta agiz -> en derin
NOSTRIL_SHADE = (0.65, 0.25)  # ten rengi carpani: delik agzi -> en derin
NOSTRIL_AO_RAYS, NOSTRIL_AO_DIST, NOSTRIL_AO_CAND = 64, 0.012, 0.3
NOSTRIL_SEEN = 0.15           # texel agirligi (~cos^3) bunun ustundeyse fotograf rengi tam korunur
# Alttan fotograf varsa delik icini yalniz o boyar. On / 45 / 90 delik agzinin ic duvarini cok yatik gorur; alttan
# fotograf gorulme payini esigin ustune tasiyinca onlarin rengi de karisima giriyordu: 90 derecede orasi burnun
# altindaki bosluga (arka plan) denk gelir, delik kenarinda acik renkli tirtikli seritler cikiyordu (Eren).
BOTTOM_VIEWS = ("alt",)
# Alttan fotograf yokken de: on gorusun delik icine verdigi ten rengi alttan bakista acik "kapakcik" yapiyordu
# (FEI 1, Commons, Salih); delik ici o zaman tamamen koyu gradyan.
CAVITY_BOTTOM_ONLY = True
# Alttan fotografin delik maskesi (preprocess) ile mesh'in delik ici uyusmuyorsa o texel alttan boyanmaz: kalan 1-2 px
# hiza farkinda fotograftaki delik kolumellanin yan duvarina / kanat kenarina koyu serit olarak dusuyordu (Salih;
# delikler kucuk, kolumella yani cok yatik gorulur). Maske golge kenarini da kapsasin diye biraz genisletilir.
NOSTRIL_MASK_GROW = 2.0       # px @1600
NOSTRIL_MASK_SOFT = 1.5       # px @1600: gecis
# Alttan kameranin pozu burun disi landmark'larla PnP (6-8 px hata), burun adimi yalniz delik cevresinde duzeltir:
# FRONT_REGION_W'nin biraktigi %10 pay bile gozde kirpik / goz kapagini cift yapiyordu (Muhammet). On ve 45 derece
# gozu zaten iyi gorur.
BOTTOM_EYE_W = 0.0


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
    # tam cozunurluklu kopya (pipeline views/<ad>_full.jpg yazar): yalniz renk ornekleme, yoksa None
    fit["images_hr"] = []
    for p, img in zip(fit["image_paths"], fit["images"]):
        q = resolve(p)
        q = q.with_name(q.stem + "_full.jpg")
        hr = cv2.cvtColor(imread(q), cv2.COLOR_BGR2RGB) if q.is_file() else None
        if hr is not None and abs(hr.shape[0] / hr.shape[1] - img.shape[0] / img.shape[1]) > 0.01:
            hr = None                                        # en-boy uyusmuyorsa (kirpma vb.) guvenme
        fit["images_hr"].append(hr)
    fit["masks"] = [imread(resolve(p), cv2.IMREAD_GRAYSCALE) for p in fit["face_masks"]]
    if "person_masks" in fit:
        fit["person"] = [imread(resolve(p), cv2.IMREAD_GRAYSCALE) for p in fit["person_masks"]]
    if "seg_masks" in fit:                                   # sinif haritasi (preprocess.SEG_*), yoksa None
        fit["seg"] = [imread(resolve(p), cv2.IMREAD_GRAYSCALE) if str(p) and resolve(p).is_file() else None
                      for p in fit["seg_masks"]]
    fit["nostril"] = []                                      # alttan gorus: burun deligi maskesi (views/<ad>_nostril.png)
    for p in fit["image_paths"]:
        q = resolve(p)
        q = q.with_name(q.stem + "_nostril.png")
        fit["nostril"].append(imread(q, cv2.IMREAD_GRAYSCALE) if q.is_file() else None)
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
    sz = S / 2048.0                                            # sabitler 2048'lik doku icin
    sc = np.zeros(int(tri.max()) + 1)
    sc[flame_mask("scalp")] = 1.0
    scalp_t = (sc[tri] * b).sum(1) * keep                      # kulak / boyun dolgusu haric
    good = np.zeros((S, S), np.float32)
    good[rr, cc] = (scalp_t > 0.9) & (conf > 0.75)
    h = None
    P0 = int(round(HAIR_DETAIL_PATCH * sz))
    for P in (P0, P0 // 2, P0 // 4):                           # tamamen sacla dolu yama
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
    sig = HAIR_DETAIL_SIGMA * sz
    k = int(6 * sig) | 1
    hp = lum - cv2.GaussianBlur(lum, (k, k), sig)
    patch = hp[cy - h:cy + h, cx - h:cx + h] * good[cy - h:cy + h, cx - h:cx + h]
    D = np.tile(patch, (S // patch.shape[0] + 1, S // patch.shape[1] + 1))[:S, :S]
    a = np.clip(1.0 - conf, 0.0, 1.0) * scalp_t * HAIR_DETAIL_GAIN
    out = tex.copy()
    out[rr, cc] += (a * D[rr, cc])[:, None]
    return out


def _ao(scene, pts: np.ndarray, nrm: np.ndarray, k: int, dist: float) -> np.ndarray:
    """Noktalarda ortam kapanmasi (dist icinde carpan isin payi). Yonler her noktada ayni (Fibonacci, kosinus
    agirlikli yarikure): sonuc konumun puruzsuz fonksiyonu, benek yok."""
    i = np.arange(k) + 0.5
    r, phi = np.sqrt(i / k), i * np.pi * (3.0 - np.sqrt(5.0))
    loc = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1.0 - i / k)], 1)
    n = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    tg = np.cross(n, a)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    bt = np.cross(n, tg)
    out = np.zeros(len(pts))
    step = max(1, 2_000_000 // k)
    for s in range(0, len(pts), step):                            # bellek: parca basina ~2M isin
        e = slice(s, s + step)
        d = loc[None, :, :1] * tg[e, None] + loc[None, :, 1:2] * bt[e, None] + loc[None, :, 2:] * n[e, None]
        org = np.repeat((pts[e] + n[e] * 3e-4)[:, None], k, 1)
        th = scene.cast_rays(o3d.core.Tensor(np.concatenate([org, d], -1).reshape(-1, 6).astype(np.float32)))
        out[e] = (th["t_hit"].numpy() < dist).reshape(-1, k).mean(1)
    return out


def nostril_agreement(mask: np.ndarray, u: np.ndarray, y: np.ndarray, cav: np.ndarray) -> np.ndarray:
    """Alttan gorus: texel basina 0..1, fotograftaki delik (mask > 0) ile mesh'in delik ici (cav) ayni seyi
    soyluyorsa 1. Delik disinda ve mesh teninde (cav = 0) hep 1."""
    s = max(mask.shape) / 1600.0
    g = max(1, int(round(NOSTRIL_MASK_GROW * s)))
    hole = cv2.dilate((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2))
    hole = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), NOSTRIL_MASK_SOFT * s)
    h = render.sample_bilinear(hole, u, y)
    return cav * h + (1.0 - cav) * (1.0 - h)


def nostril_ao(scene, verts: np.ndarray, vn: np.ndarray, tri: np.ndarray, P: np.ndarray, N: np.ndarray,
               nose_idx: np.ndarray) -> np.ndarray:
    """Burun deligi cevresinde texel basina ortam kapanmasi (0..1), digerleri 0.

    Eskiden AO vertex'te hesaplanip ucgende dogrusal dagitiliyordu: koyu bolge alttan bakista kenarlari ucgenleri
    izleyen keskin cokgen leke gibiydi. Texel basina AO girintinin gercek seklini izler. Hiz: once vertex'lerde
    (ucuz), yalniz ucgeninde kapanma NOSTRIL_AO_CAND'i asan texel'lerde texel basina."""
    av = np.zeros(len(verts))
    av[nose_idx] = _ao(scene, verts[nose_idx], vn[nose_idx], NOSTRIL_AO_RAYS, NOSTRIL_AO_DIST)
    cand = np.flatnonzero(av[tri].max(1) > NOSTRIL_AO_CAND)
    out = np.zeros(len(P))
    if len(cand):
        out[cand] = _ao(scene, P[cand], N[cand], NOSTRIL_AO_RAYS, NOSTRIL_AO_DIST)
    return out


# Kulak fotografi: FLAME kulagi yuz landmark'larindan cikar, gercek kulaktan 1-3 cm kayik olabilir (Salih iki kulak
# ~2.3 cm, Muhammet sol 3 cm asagida; yuz ve burun konturu ayni fotografta tam oturuyor). Hizasiz boyama hayalet
# kulak yapiyordu, kulaklar bu yuzden duz ten rengine boyaniyordu (bej, plastik). Simdi her 90 derece gorus icin
# fotograftaki kulak model kulagina 2B benzerlik donusumuyle (olcek x aci x oteleme taramasi) hizalanir:
#   skor = NCC(model kulaginin golgeli cizimi, fotograf; ikisi de yuksek gecirgen)
#          + EAR_INSIDE_W x (kulak ici yuz derisi payi - serbest kenar disi yuz derisi payi)
#          - EAR_CHAMFER_W x (serbest kenarin (heliks; arkasi daha derin) fotograftaki yuz derisi sinirina uzakligi)
# Guven esigini gecen kulak o gorusun fotografindan, donusumle kaydirilmis noktalardan boyanir (kulagin cevresinde
# EAR_ZONE icinde donusum yumusakca sifira iner, dikis yok). Fotografin egik gordugu / gormedigi kulak texel'leri
# genel kurala kalir ama ten rengi fotograftaki kulagin medyan rengi olur. Esigi gecmeyen kulak eskisi gibi.
EAR_PHOTO = True
EAR_SCALES = tuple(np.round(np.arange(0.85, 1.2001, 0.05), 3))
EAR_ANGLES = (-10, -5, 0, 5, 10)
EAR_SEARCH = 0.8          # arama yaricapi (kulak boyu kati)
EAR_INSIDE_W, EAR_CHAMFER_W = 0.2, 1.0
EAR_MIN_NCC, EAR_MAX_CHAMFER = 0.15, 0.22
EAR_MIN_SKIN, EAR_MIN_LUM = 0.8, 0.72  # hizalanan kulak ici: ten payi, parlaklik / yuz derisi (sakal, sac reddi)
EAR_ZONE = 0.012          # m: kulak maskesinden bu uzaklikta hizalama ve boyama biter
EAR_W0 = 0.12             # gorus agirligi (cos^3) bunun ustunde fotograf tam; daha egik bakista ton dolgusu
EAR_MIN_COS = 0.25        # daha egik bakis (suner) kulaga hic aktarilmaz
EAR_HAIR_GAP = 3          # px: sac sinirina bu kadar yakin piksel kulaga aktarilmaz (sac rengi tasmasin)
# Sol-sag yansitma. UV haritasi simetrik degil (yuz LSCM, kulaklar ayri xatlas adalari): u -> 1-u kulagi kulaga
# goturmez. Yansima 3B'de: texel noktasi FLAME sablonunun simetrik vertex eslemesiyle (x -> -x) karsi tarafa
# tasinir, oradaki dokunun rengi ve guveni okunur. Zayif gorulen texel, karsi tarafi iyi goruluyorsa ondan
# tamamlanir: pay = bolge x karsi guven x (1 - kendi guveni). Iyi gorulen gercek doku hic degismez.
# Bolgeler: kulaklar (+EAR_ZONE; hizalanamayan / sacla kapali / yandan gorulmeyen kulak karsi kulaktan) ve burun
# tabani (kolumella, kanat tabani, delik cevresi; tek tarafin golgesi asimetri yapmasin).
MIRROR = True
BASAL_COS = 0.35          # burun tabaninda daha egik fotograf ornegi kullanilmaz (suner), dolgu + yansima tamamlar
BASAL_NY = (0.2, 0.4)     # texel normalinin asagi bileseni: bu aralikta yumusakca burun tabani sayilir
EAR_SEARCH_SCALE = 0.5    # tarama bu olcekli goruntude


def _hp(x: np.ndarray, s1: float = 1.5, s2: float = 10.0) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), s1) - cv2.GaussianBlur(x, (0, 0), s2)


def ear_align(scene, verts: np.ndarray, faces: np.ndarray, vn: np.ndarray, v: dict,
              f: float = EAR_SEARCH_SCALE) -> dict | None:
    """90 derece gorus v'de kameraya bakan kulak icin 2B benzerlik donusumu (v['image'] piksel koordinati):
    model kulaginin izdusumu p -> fotograftaki kulak A p + c. Tarama f olcekli goruntude (hiz; 1600 px'te ~2 px).
    Donus: {ear, A, c, ncc, chamfer, scale, angle, ok} ya da None."""
    K = np.asarray(v["K"], np.float64).copy()
    K[:2] *= f                                                    # kenar orijinli piksel: u_f = f u
    H, W = v["image"].shape[:2]
    sz = (max(int(round(W * f)), 1), max(int(round(H * f)), 1))
    vh = {"R": v["R"], "t": v["t"], "K": K, "image": cv2.resize(v["image"], sz, interpolation=cv2.INTER_AREA),
          "seg": cv2.resize(v["seg"], sz, interpolation=cv2.INTER_NEAREST),
          "mask": cv2.resize(v["mask"], sz, interpolation=cv2.INTER_NEAREST)}
    al = _ear_align(scene, verts, faces, vn, vh, f)
    if al is not None:
        al["c"] = al["c"] / f
    return al


def _ear_align(scene, verts: np.ndarray, faces: np.ndarray, vn: np.ndarray, v: dict, f: float) -> dict | None:
    R, t, K = (np.asarray(v[q], np.float64) for q in ("R", "t", "K"))
    H, W = v["image"].shape[:2]
    ear = min(("left_ear", "right_ear"), key=lambda k: (verts[flame_mask(k)].mean(0) @ R.T + t)[2])
    xc = verts[flame_mask(ear)] @ R.T + t
    pu = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2], K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1)
    eh = float(np.ptp(pu[:, 1]))
    if eh < 40 * f:
        return None
    pad, sr = int(0.25 * eh), int(EAR_SEARCH * eh)
    m = pad + sr
    wx0, wy0 = max(int(pu[:, 0].min()) - m, 0), max(int(pu[:, 1].min()) - m, 0)
    wx1, wy1 = min(int(pu[:, 0].max()) + m, W), min(int(pu[:, 1].max()) + m, H)
    ww, wh = wx1 - wx0, wy1 - wy0
    jj, ii = np.meshgrid(np.arange(wx0, wx1) + 0.5, np.arange(wy0, wy1) + 0.5)
    d = (np.stack([jj, ii, np.ones_like(ii)], -1).reshape(-1, 3) @ np.linalg.inv(K).T) @ R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    C = -R.T @ t
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(C, d.shape), d], 1).astype(np.float32)))
    fid = hit["primitive_ids"].numpy().astype(np.int64)
    ok = fid != o3d.t.geometry.RaycastingScene.INVALID_ID
    fs = np.where(ok, fid, 0)
    uvb = hit["primitive_uvs"].numpy()
    b = np.stack([1 - uvb[:, 0] - uvb[:, 1], uvb[:, 0], uvb[:, 1]], 1)
    # golgeli cizim: kameradan isik (Lambert) x kulak vertex'lerinin AO'su
    idx = flame_mask(ear)
    rng = np.random.default_rng(0)
    nr = GENERIC_AO_RAYS
    nv = np.repeat(vn[idx], nr, 0)
    r = rng.normal(size=nv.shape)
    dr = nv + r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    dr /= np.maximum(np.linalg.norm(dr, axis=1, keepdims=True), 1e-12)
    org = np.repeat(verts[idx], nr, 0) + nv * 5e-4
    th = scene.cast_rays(o3d.core.Tensor(np.concatenate([org, dr], 1).astype(np.float32)))["t_hit"].numpy()
    ao = np.ones(len(verts))
    ao[idx] = 1.0 - (th < GENERIC_AO_DIST).reshape(len(idx), nr).mean(1)
    Np = (vn[faces[fs]] * b[:, :, None]).sum(1)
    Np /= np.maximum(np.linalg.norm(Np, axis=1, keepdims=True), 1e-12)
    lam = np.clip(-(Np * d).sum(1), 0.0, 1.0)
    shade = np.where(ok, (0.3 + 0.7 * lam) * (ao[faces[fs]] * b).sum(1), 0.0).reshape(wh, ww).astype(np.float32)
    earf = np.zeros(len(faces), bool)
    earf[np.isin(faces, idx).all(1)] = True
    em = (ok & earf[fs]).reshape(wh, ww)
    if em.sum() < 500 * f * f:
        return None
    dep = np.where(ok, hit["t_hit"].numpy(), 10.0).reshape(wh, ww).astype(np.float32)
    ys, xs = np.nonzero(em)
    r1, r2 = max(int(0.04 * eh), 2), max(int(0.15 * eh), 6)
    sq = lambda n: np.ones((2 * n + 1, 2 * n + 1), np.uint8)              # noqa: E731
    em8 = em.astype(np.uint8)
    near = cv2.dilate(np.where(em, dep, 0.0).astype(np.float32), sq(r2))
    ring = (cv2.dilate(em8, sq(r2)) > 0) & ~(cv2.dilate(em8, sq(r1)) > 0) & (dep > near + 0.004)
    rim = em & (cv2.dilate(ring.astype(np.uint8), sq(r1 + 1)) > 0)       # serbest kenar (kulak tarafi)
    if rim.sum() < 20 * f:
        return None
    ty0, ty1 = max(ys.min() - pad, 0), min(ys.max() + pad, wh)
    tx0, tx1 = max(xs.min() - pad, 0), min(xs.max() + pad, ww)
    crop = lambda a: a[ty0:ty1, tx0:tx1].astype(np.float32)               # noqa: E731
    hs = (1.5 * f, 10.0 * f)                                              # yuksek gecirgen (1600 px'te 1.5 / 10 px)
    T, Tm = crop(_hp(shade, *hs)), crop(cv2.dilate(em8, sq(max(int(round(4 * f)), 1))))
    Ti, Tr, Tc = crop(cv2.erode(em8, sq(r1))), crop(ring), crop(rim)
    gray = cv2.cvtColor(v["image"][wy0:wy1, wx0:wx1], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    I = _hp(gray, *hs)
    sk8 = (v["seg"][wy0:wy1, wx0:wx1] == SEG_FACE).astype(np.uint8)
    skin = sk8.astype(np.float32)
    bnd = cv2.dilate(sk8, sq(1)) != cv2.erode(sk8, sq(1))
    tau = float(0.12 * eh)
    Dt = (np.minimum(cv2.distanceTransform((~bnd).astype(np.uint8), cv2.DIST_L2, 5), tau) / tau).astype(np.float32)
    ctr = (float(xs.mean() - tx0), float(ys.mean() - ty0))
    sz = (T.shape[1], T.shape[0])
    best = None
    for s in EAR_SCALES:
        for a in EAR_ANGLES:
            M = cv2.getRotationMatrix2D(ctr, a, s)
            wp = lambda x, fl=cv2.INTER_LINEAR: cv2.warpAffine(x, M, sz, flags=fl)   # noqa: E731
            Tw, Mw = wp(T), wp(Tm)
            Iw_, Rw_, Cw_ = (wp(x, cv2.INTER_NEAREST) for x in (Ti, Tr, Tc))
            if Mw.sum() < 100 * f * f or Cw_.sum() < 10 * f:
                continue
            ncc = cv2.matchTemplate(I, Tw, cv2.TM_CCORR_NORMED, mask=Mw)
            fin = cv2.matchTemplate(skin, Iw_, cv2.TM_CCORR) / max(float(Iw_.sum()), 1.0)
            frg = cv2.matchTemplate(skin, Rw_, cv2.TM_CCORR) / max(float(Rw_.sum()), 1.0)
            ch = cv2.matchTemplate(Dt, Cw_, cv2.TM_CCORR) / max(float(Cw_.sum()), 1.0)
            sc = np.nan_to_num(ncc, nan=-1.0) + EAR_INSIDE_W * (fin - frg) - EAR_CHAMFER_W * ch
            _, mx, _, loc = cv2.minMaxLoc(sc)
            if best is None or mx > best[0]:
                best = (mx, s, a, loc, float(ncc[loc[1], loc[0]]), float(ch[loc[1], loc[0]]), M)
    if best is None:
        return None
    _, s, a, loc, ncc, ch, M = best
    # hizalanan kulagin ici: ten payi (sac degil) ve parlakligin yuz derisine orani (sakal / sac koyu)
    Iw_ = cv2.warpAffine(Ti, M, sz, flags=cv2.INTER_NEAREST) > 0.5
    ys_, xs_ = np.nonzero(Iw_)
    ys_, xs_ = ys_ + loc[1], xs_ + loc[0]
    okp = (ys_ < I.shape[0]) & (xs_ < I.shape[1])
    ys_, xs_ = ys_[okp], xs_[okp]
    seg_w = v["seg"][wy0:wy1, wx0:wx1][ys_, xs_]
    skin_in = float(np.isin(seg_w, (SEG_FACE, SEG_BODY)).mean()) if len(ys_) else 0.0
    g_full = cv2.cvtColor(v["image"], cv2.COLOR_RGB2GRAY)
    fm = v["mask"] > 127
    lum = float(np.median(gray[ys_, xs_]) * 255.0 / max(np.median(g_full[fm]), 1.0)) if len(ys_) and fm.any() else 0.0
    A = M[:, :2]
    o = np.array([wx0 + tx0, wy0 + ty0], np.float64)                      # sablonun goruntudeki sol ustu
    c = M[:, 2] + np.array([wx0 + loc[0], wy0 + loc[1]], np.float64) - A @ o
    return {"ear": ear, "A": A, "c": c, "ncc": round(ncc, 3), "chamfer": round(ch, 3), "scale": float(s),
            "angle": int(a), "skin": round(skin_in, 3), "lum": round(lum, 3),
            "ok": bool(ncc >= EAR_MIN_NCC and ch <= EAR_MAX_CHAMFER and skin_in >= EAR_MIN_SKIN and lum >= EAR_MIN_LUM)}


def ear_paint(scene, P: np.ndarray, N: np.ndarray, v: dict, al: dict, zone: np.ndarray,
              gain) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kulak bolgesi (zone > 0) texel'leri icin hizalanmis fotograftan renk ve boyama payi.
    Ten ve sac sinirinin EAR_HAIR_GAP px'lik bandi aktarilmaz (kulaga sac rengi tasmasin); bandin derinindeki kesin
    sac (kulak onundeki favori, kulagi orten sac) fotograftaki kendi rengini alir: maskesi genis FLAME kulak
    bolgesi sacin ustune ten rengi yama yapiyordu. Donus: (texel indeksi, pay 0..1, renk (n,3), ten payi 0..1)."""
    ix = np.flatnonzero(zone > 0)
    R, t, K = (np.asarray(v[q], np.float64) for q in ("R", "t", "K"))
    C = -R.T @ t
    Pq = P[ix].astype(np.float64)
    xc = Pq @ R.T + t
    u = K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2]
    y = K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]
    d = C - Pq
    dist = np.linalg.norm(d, axis=1)
    d /= dist[:, None]
    cos = np.clip((N[ix] * d).sum(1), 0.0, 1.0)
    rays = np.concatenate([np.broadcast_to(C, (len(ix), 3)), -d], 1).astype(np.float32)
    th = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    vis = np.abs(th - dist) < VIS_TOL
    e = zone[ix]
    uw = u + e * (al["A"][0, 0] * u + al["A"][0, 1] * y + al["c"][0] - u)
    yw = y + e * (al["A"][1, 0] * u + al["A"][1, 1] * y + al["c"][1] - y)
    # ten: sac sinirindan EAR_HAIR_GAP px uzak (kulak kenarindaki sac / golge cizgisi kulaga koyu hat yapiyordu);
    # sac: ten sinirindan ayni pay kadar icerde. Aradaki bant ve arka plan / giysi aktarilmaz (ton dolgusu).
    gk = np.ones((2 * EAR_HAIR_GAP + 1,) * 2, np.uint8)
    hair8 = (v["seg"] == SEG_HAIR).astype(np.uint8)
    skin8 = np.isin(v["seg"], (SEG_FACE, SEG_BODY)).astype(np.uint8)
    sk = cv2.erode(skin8, np.ones((5, 5), np.uint8)) & (cv2.dilate(hair8, gk) == 0)
    hr = cv2.erode(hair8, gk) & (cv2.dilate(skin8, gk) == 0)
    blur = lambda m: cv2.GaussianBlur(m.astype(np.float32), (7, 7), 1.5)    # noqa: E731
    use_s = render.sample_bilinear(blur(sk), uw, yw)
    use = np.clip(use_s + render.sample_bilinear(blur(hr), uw, yw), 0.0, 1.0)
    w = np.where(vis & (cos >= EAR_MIN_COS), cos ** POW, 0.0)
    k = np.clip(w / EAR_W0, 0.0, 1.0)
    alpha = e * k * k * (3 - 2 * k) * use
    img = v.get("image_hr")
    s_hr = 1.0 if img is None else img.shape[1] / v["image"].shape[1]
    col = render.sample_bilinear(v["image"] if img is None else img, uw * s_hr, yw * s_hr)
    col = col * np.asarray(gain, np.float64)[None]
    return ix, alpha, col, use_s


@functools.lru_cache(maxsize=1)
def _mirror_index() -> np.ndarray:
    """FLAME vertex i -> sol-sag simetrik esi (sablonda x -> -x en yakin vertex)."""
    from scipy.spatial import cKDTree
    from backend.uv import load_template
    v = np.asarray(load_template()[0], np.float64)
    m = v * np.array([-1.0, 1.0, 1.0])
    return cKDTree(v).query(m, k=1)[1]


def mirror_fill(tex: np.ndarray, uvd: dict, scene, verts: np.ndarray, rr: np.ndarray, cc: np.ndarray,
                tri: np.ndarray, b: np.ndarray, conf: np.ndarray | None, region: np.ndarray | None,
                w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Zayif gorulen texel'leri karsi taraftaki eslerinden tamamlar (MIRROR aciklamasi). rr, cc, tri, b, conf,
    region ayni texel listesi (tex boyutunda). w verilirse (texel basina hazir yansima payi, ornegin 2048'den
    buyutulmus) guven yeniden hesaplanmaz. Donus: (yeni doku, texel basina yansima payi)."""
    S = tex.shape[0]
    ix = np.flatnonzero(region > 0.01) if w is None else np.flatnonzero(w > 0.02)
    if not len(ix):
        return tex, np.zeros(len(rr), np.float32)
    Pm = (verts[_mirror_index()[tri[ix]]] * b[ix][:, :, None]).sum(1)          # karsi taraftaki nokta
    q = scene.compute_closest_points(o3d.core.Tensor(Pm.astype(np.float32)))
    f = q["primitive_ids"].numpy().astype(np.int64)
    uq = q["primitive_uvs"].numpy().astype(np.float64)
    bb = np.stack([1 - uq[:, 0] - uq[:, 1], uq[:, 0], uq[:, 1]], 1)
    t = (uvd["uv"][uvd["faces_uv"][f]] * bb[:, :, None]).sum(1)
    x, y = t[:, 0] * S, (1.0 - t[:, 1]) * S
    if w is None:
        Ci = np.zeros((S, S), np.float32)
        Ci[rr, cc] = conf
        cm = render.sample_bilinear(Ci, x, y)
        wi = np.clip(region[ix] * cm * (1.0 - np.clip(conf[ix], 0.0, 1.0)), 0.0, 1.0)
    else:
        wi = np.clip(w[ix], 0.0, 1.0)
    out = tex.astype(np.float32, copy=True)
    out[rr[ix], cc[ix]] = (1.0 - wi)[:, None] * out[rr[ix], cc[ix]] + wi[:, None] * render.sample_bilinear(tex, x, y)
    wf = np.zeros(len(rr), np.float32)
    wf[ix] = wi
    return out, wf


VIEW_THREADS = 5     # bake_views / add_detail gorus dongusu is parcacigi sayisi (numpy, cv2, open3d GIL birakir)
ALIGN_VIEWS = True    # yan gorusleri on goruse doku uzayinda optik akisla hizala (fit hatasi: cift kenar / bulaniklik)
ALIGN_W = 0.05        # iki gorusun de bu agirligin ustunde gordugu yuz texel'leri akisa girer
ALIGN_HP = 8.0        # texel (2048): akis girdisi yuksek gecirgen (isik / pozlama farki akisi bozmasin)
ALIGN_SMOOTH = 6.0    # texel: akis guvenle agirlikli yumusatilir, ortusme disina sonumlenerek tasinir
ALIGN_MAX_MM = 6.0    # en buyuk duzeltme (yuz yuzeyinde mm)
ALIGN_REGIONS = ("eye_region", "nose", "lips")  # akis yalniz burada (cift kenar burada gorunur); yanak / sakalda
                      # akis sakal tellerini yanlis tele esleyip dokuyu dalgalandiriyor (zikzak kil)


def _remap(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """img'yi texel koordinatlarinda (merkez = tam sayi + 0.5) bilineer orneklenir."""
    return render.sample_bilinear(img, x, y)


def warped_points(fl: np.ndarray, al: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Akisla kaydirilmis texel konumlarinin 3B noktasi. x, y: 2048 texel koordinati (merkez = +0.5).
    Donus: (P (n,3), gecerli mi (n,)); gecersizde (UV adasi disina tasan) cagiran eski noktayi kullanir."""
    f = _remap(fl, x, y)
    xq, yq = x + f[:, 0], y + f[:, 1]
    vv = _remap(al["Vimg"], xq, yq)
    return _remap(al["Pimg"], xq, yq) / np.maximum(vv, 1e-6)[:, None], vv > 0.99


def align_views(per_view: list, rr: np.ndarray, cc: np.ndarray, S: int, P: np.ndarray, face_t: np.ndarray,
                views: list[dict], info: dict) -> dict:
    """On gorus referans: her yan gorusun doku uzayindaki rengi on gorusunkine optik akisla hizalanir, sonra o
    gorusun rengi duzeltilmis 3B noktadan yeniden orneklenir (per_view yerinde guncellenir).
    Donus: {gorus: akis (S,S,2) texel}, ince ayrinti adimi ayni akisi kullanir."""
    names = [pv[0] for pv in per_view]
    if "front" not in names:
        return {}
    vd = {v["name"]: v for v in views}
    Pimg = np.zeros((S, S, 3), np.float32)
    Pimg[rr, cc] = P
    Vimg = np.zeros((S, S), np.float32)
    Vimg[rr, cc] = 1.0
    reg = np.zeros((S, S), bool)
    reg[rr[face_t], cc[face_t]] = True

    def uv_img(sel, ws, col):
        I = np.zeros((S, S, 3), np.float32)
        W = np.zeros((S, S), np.float32)
        ix = np.flatnonzero(sel)
        I[rr[ix], cc[ix]] = col
        W[rr[ix], cc[ix]] = ws
        return I, W

    def structure(I, ov):
        g = I @ np.array([0.299, 0.587, 0.114], np.float32)
        k = int(6 * ALIGN_HP) | 1
        num = cv2.GaussianBlur(g * ov, (k, k), ALIGN_HP)
        den = cv2.GaussianBlur(ov.astype(np.float32), (k, k), ALIGN_HP)
        hp = g - num / np.maximum(den, 1e-3)
        return np.where(ov, np.clip(128 + 3 * hp, 0, 255), 128).astype(np.uint8)

    k0 = names.index("front")
    If, Wf = uv_img(per_view[k0][1], per_view[k0][2], per_view[k0][3])
    dx = np.linalg.norm(Pimg[:, 1:] - Pimg[:, :-1], axis=-1)[reg[:, 1:] & reg[:, :-1]]   # komsu texel'ler arasi
    mm_per_tex = float(np.median(dx)) * 1000 if dx.size else 0.15
    lim = ALIGN_MAX_MM / max(mm_per_tex, 1e-3)
    flows = {}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for j, (name, sel, ws, col, ts) in enumerate(per_view):
        if name == "front" or ws.size == 0:
            continue
        Iv, Wv = uv_img(sel, ws, col)
        ov = reg & (Wf > ALIGN_W) & (Wv > ALIGN_W)
        if ov.sum() < 5000:
            continue
        # akis yarim cozunurlukte (hiz; zaten ALIGN_SMOOTH ile yumusatiliyor), sonra 2048'e buyutulur
        h = S // 2
        half = lambda x: cv2.resize(x, (h, h), interpolation=cv2.INTER_AREA)   # noqa: E731
        flow = dis.calc(half(structure(If, ov)), half(structure(Iv, ov)), None)  # If(x) ~ Iv(x + flow)
        sg = ALIGN_SMOOTH / 2.0
        k = int(6 * sg) | 1
        c = half(ov.astype(np.float32))
        den = cv2.GaussianBlur(c, (k, k), sg)
        fl = np.stack([cv2.GaussianBlur(flow[..., i] * c, (k, k), sg) for i in range(2)], -1)
        fl /= np.maximum(den, 1e-3)[..., None]
        fl *= np.clip(den / 0.3, 0.0, 1.0)[..., None]                       # ortusme disinda sifira soner
        fl = cv2.resize(fl, (S, S), interpolation=cv2.INTER_LINEAR) * (S / h)
        mag = np.linalg.norm(fl, axis=-1)
        fl *= np.minimum(1.0, lim / np.maximum(mag, 1e-6))[..., None]
        ix = np.flatnonzero(sel)
        Pq, okq = warped_points(fl, {"Pimg": Pimg, "Vimg": Vimg}, cc[ix] + 0.5, rr[ix] + 0.5)
        if okq.sum() < 100:
            continue
        v = vd[name]
        R, t, K = (np.asarray(v[q], np.float64) for q in ("R", "t", "K"))
        xc = Pq[okq] @ R.T + t
        u = K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2]
        y = K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]
        img = v.get("image_hr")
        sc = 1.0 if img is None else img.shape[1] / v["image"].shape[1]
        col = col.copy()
        col[okq] = render.sample_bilinear(v["image"] if img is None else img, u * sc, y * sc)
        per_view[j] = (name, sel, ws, col, ts)
        flows[name] = fl
        a = np.linalg.norm(fl[ov], axis=-1)
        info.setdefault("align_mm", {})[name] = round(float(np.median(a)) * mm_per_tex, 2)
    info["_align"] = {"Pimg": Pimg, "Vimg": Vimg}
    return flows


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
        dn = (cKDTree(verts[nidx]).query(verts, k=1)[0][tri] * b).sum(1)    # vertex'te, texel'e dagitilir (hiz)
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
    efl = np.zeros(len(verts))                               # alttan gorus gozlere hic girmez (BOTTOM_EYE_W)
    for name in ("eye_region", "left_eyeball", "right_eyeball"):
        efl[flame_mask(name)] = 1.0
    eye_reg = (efl[tri] * b).sum(1)
    front_reg90 = front_reg
    if len(verts) == 5023:                                   # ±90°: goz bolgesinin cevresi de (EYE_MARGIN_90)
        d_eye = cKDTree(verts[flame_mask("eye_region")]).query(verts, k=1)[0]
        ramp = np.clip((EYE_MARGIN_90[1] - d_eye) / (EYE_MARGIN_90[1] - EYE_MARGIN_90[0]), 0.0, 1.0)
        front_reg90 = (np.maximum(freg, ramp * ramp * (3 - 2 * ramp))[tri] * b).sum(1)
    basal_t = np.zeros(len(P))                               # burun tabani (kolumella, kanat tabani, delik cevresi)
    if len(verts) == 5023:
        nz = np.zeros(len(verts))
        nz[nose_vertices() if nose_idx is None else nose_idx] = 1.0
        c_ = np.clip((-N[:, 1] - BASAL_NY[0]) / (BASAL_NY[1] - BASAL_NY[0]), 0.0, 1.0)
        basal_t = (nz[tri] * b).sum(1) * c_ * c_ * (3 - 2 * c_)
    nos_ao = cav_w = None                                    # burun deligi ici (texel basina kapanma; karartma da kullanir)
    if len(verts) == 5023:
        nos_ao = nostril_ao(scene, verts, vn, tri, P, N, nose_vertices())
        c_ = np.clip((nos_ao - NOSTRIL_AO[0]) / (NOSTRIL_AO[1] - NOSTRIL_AO[0]), 0.0, 1.0)
        cav_w = c_ * c_ * (3 - 2 * c_)
    t1 = time.perf_counter()

    acc = np.zeros((len(P), 3))
    wsum = np.zeros(len(P))
    info = {"coverage": {}, "weights": {}, "agreement": {}, "view_factor": {}}
    per_view = []
    ray_lock = threading.Lock()

    def one_view(v: dict) -> dict:
        """Tek gorusun agirligi ve rengi (gorusler birbirinden bagimsiz: is parcaciklarinda kosar)."""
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
        with ray_lock:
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
        geo[(basal_t > 0.5) & (cos < BASAL_COS)] = 0.0           # burun tabaninda suner egik ornek yok
        if v["name"] in BOTTOM_VIEWS and v.get("nostril") is not None and cav_w is not None:
            geo *= nostril_agreement(v["nostril"], u, y, cav_w)
        if "90" in str(v["name"]):
            geo *= profile_w
        hair_s = render.sample_bilinear((v["seg"] == SEG_HAIR).astype(np.float32), u, y) if generic else None
        w = geo * m
        agree = view_agreement(geo, face_t, v["mask"], u, y)
        sel = w > 1e-4
        img_c = v.get("image_hr")
        if img_c is not None:                                    # renk tam cozunurluklu fotograftan (agirlik ve
            s_hr = img_c.shape[1] / W                            # maskeler 1600 px'lik kopyada kalir)
            col = render.sample_bilinear(img_c, u[sel] * s_hr, y[sel] * s_hr)
        else:
            col = render.sample_bilinear(v["image"], u[sel], y[sel])
        return {"pv": (v["name"], sel, w[sel], col, None if ts is None else ts[sel]), "geo": geo, "hair": hair_s,
                "agree": agree, "w": w if debug else None}

    with ThreadPoolExecutor(max_workers=max(1, min(len(views), VIEW_THREADS))) as ex:
        results = list(ex.map(one_view, views))
    for v, r in zip(views, results):                               # sirali birikim (sonuc is sirasindan bagimsiz)
        per_view.append(r["pv"])
        info["agreement"][v["name"]] = r["agree"]
        if generic:
            hacc += r["geo"] * r["hair"]
            hsum += r["geo"]
        if debug:
            wm = np.zeros((S, S), np.float32)
            wm[rr, cc] = r["w"]
            info["weights"][v["name"]] = wm
    flows = {}
    if ALIGN_VIEWS:
        try:
            align_t = face_t
            if len(verts) == 5023 and ALIGN_REGIONS:
                am = np.zeros(len(verts))
                am[np.unique(np.concatenate([flame_mask(k) for k in ALIGN_REGIONS]))] = 1.0
                align_t = face_t & ((am[tri] * b).sum(1) > 0.5)
            flows = align_views(per_view, rr, cc, S, P.astype(np.float32), align_t, views, info)
        except Exception as e:                                   # noqa: BLE001  hizalama olmazsa eski davranis
            info["align_error"] = f"{type(e).__name__}: {e}"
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
                reg = front_reg90 if name in ("right90", "left90") else front_reg
                ws = ws * (1.0 - (1.0 - FRONT_REGION_W) * reg[sel])
            if name in BOTTOM_VIEWS:
                ws = ws * (1.0 - (1.0 - BOTTOM_EYE_W) * eye_reg[sel])
            if tsel is not None:                                 # ten dolgusuna giden pay fotograf karisimina girmez
                tone_w[sel] += ws * tsel
                ws = ws * (1.0 - tsel)
            used.append((name, sel, ws, col))
    if cav_w is not None and (CAVITY_BOTTOM_ONLY or any(u_[0] in BOTTOM_VIEWS for u_ in used)):   # delik ici: alttan
        used = [(name, sel, ws if name in BOTTOM_VIEWS else ws * (1.0 - cav_w[sel]), col)
                for name, sel, ws, col in used]
    used.sort(key=lambda x: VIEW_ORDER.index(x[0]) if x[0] in VIEW_ORDER else len(VIEW_ORDER))
    detail_w = {name: (np.flatnonzero(sel).astype(np.int32), ws.astype(np.float32)) for name, sel, ws, _ in used}
    info["gain"] = blend_two_band(len(verts), tri, b, face, used, acc, wsum)
    wsum_photo = wsum.copy()                                    # ince ayrinti guveni: yalniz fotograf payi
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
        ears_al = {}                                                    # kulak -> (gorus, 2B hizalama)
        if EAR_PHOTO:
            for v in views:
                if "90" not in str(v["name"]) or info["view_factor"].get(v["name"], 0.0) <= 0:
                    continue
                try:
                    al = ear_align(scene, verts, faces, vn, v)
                except Exception as e:                                  # noqa: BLE001  kulak genel kurala kalir
                    info.setdefault("ear_align", {})[v["name"]] = f"hata {type(e).__name__}: {e}"
                    continue
                if al is None:
                    continue
                info.setdefault("ear_align", {})[v["name"]] = {
                    q: al[q] for q in ("ear", "ncc", "chamfer", "scale", "angle", "skin", "lum", "ok")}
                if al["ok"] and al["ear"] not in skip and al["ear"] not in ears_al:
                    ears_al[al["ear"]] = (v, al)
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
    ear_detail = []
    if generic:
        tone_t = np.repeat(tone[None], len(P), 0)
        paints = []
        zone_ear = np.zeros(len(P))                             # iki kulagin bolgesi (yansima icin)
        for ear in ("left_ear", "right_ear"):
            d_e = cKDTree(verts[flame_mask(ear)]).query(verts, k=1)[0]
            zone_ear = np.maximum(zone_ear, (sm(1.0 - d_e / EAR_ZONE)[tri] * b).sum(1))
        for ear, (v, al) in ears_al.items():                    # hizalanmis 90 derece fotograftan kulak
            try:
                d_k = cKDTree(verts[flame_mask(ear)]).query(verts, k=1)[0]
                zone = (sm(1.0 - d_k / EAR_ZONE)[tri] * b).sum(1)
                gain = info["gain"].get(v["name"], (1.0, 1.0, 1.0))
                ix, alpha, ec, sk_ = ear_paint(scene, P, N, v, al, zone, gain)
                core = (alpha > 0.7) & (zone[ix] > 0.99) & (sk_ > 0.9)          # kulagin teni (sac degil)
                if core.sum() < 200:
                    continue
                tone_t += zone[:, None] * (np.median(ec[core], axis=0) - tone)[None]   # gorulmeyen kisim: kulagin tonu
                paints.append((ix, alpha, ec))
                ear_detail.append({"view": v["name"], "ix": ix.astype(np.int32), "alpha": alpha.astype(np.float32),
                                   "zone": zone[ix].astype(np.float32), "A": al["A"], "c": al["c"], "gain": gain})
                info.setdefault("ear_photo", []).append(ear)
            except Exception as e:                              # noqa: BLE001  o kulak genel kurala kalir
                info.setdefault("ear_align", {})[f"{ear}_boya"] = f"hata {type(e).__name__}: {e}"
        col = keep[:, None] * col + (1.0 - keep)[:, None] * (shade[:, None] * tone_t)
        for ix, alpha, ec in paints:
            col[ix] = (1.0 - alpha)[:, None] * col[ix] + alpha[:, None] * ec
    if len(verts) == 5023:                                      # burun deligi ici: gorulmeyen kisim, ten -> koyu gradyan
        nidx = nose_vertices()
        ao = nos_ao
        sstep = lambda x, lo, hi: (lambda c: c * c * (3 - 2 * c))(np.clip((x - lo) / (hi - lo), 0.0, 1.0))  # noqa: E731
        cav = sstep(ao, *NOSTRIL_AO)
        # doku uzayinda yumusatma (gecerli texel'lerle normalize: UV bosluguna tasmaz); mm -> texel burun yuzeyinde
        e_ = np.linalg.norm(verts[faces[:, 0]] - verts[faces[:, 1]], axis=1)
        nf = np.isin(faces, nidx).all(1)
        uv_e = np.linalg.norm(uvd["uv"][uvd["faces_uv"][:, 0]] - uvd["uv"][uvd["faces_uv"][:, 1]], axis=1) * S
        tpm = float(np.median(uv_e[nf] / np.maximum(e_[nf] * 1000.0, 1e-6)))     # texel / mm
        Vi = np.zeros((S, S), np.float32)
        Vi[rr, cc] = 1.0
        def soften(x, mm):
            Xi = np.zeros((S, S), np.float32)
            Xi[rr, cc] = x
            sg = max(mm * tpm, 0.5)
            k_ = int(6 * sg) | 1
            num = cv2.GaussianBlur(Xi, (k_, k_), sg)
            den = cv2.GaussianBlur(Vi, (k_, k_), sg)
            return (num / np.maximum(den, 1e-3))[rr, cc]
        depth = sstep(soften(cav, NOSTRIL_DEPTH_SOFT_MM), *NOSTRIL_DEPTH)
        # gorulme payi vertex'te ortalanir: delik agzinda yatik bakan gorusun gorunurlugu texel'den texel'e
        # ziplar, texel basina karartma benekli cikiyordu
        sk = np.clip(wsum / NOSTRIL_SEEN, 0.0, 1.0)
        sv, cn = np.zeros(len(verts)), np.zeros(len(verts))
        for j in range(3):
            sv += np.bincount(tri[:, j], weights=b[:, j] * sk, minlength=len(verts))
            cn += np.bincount(tri[:, j], weights=b[:, j], minlength=len(verts))
        sk = ((sv / np.maximum(cn, 1e-12))[tri] * b).sum(1)
        a = soften(cav * (1.0 - sk * sk * (3 - 2 * sk)), NOSTRIL_SOFT_MM)
        inn = np.zeros(len(verts), bool)
        inn[nidx] = True
        nsk = seen & inn[tri].all(1) & (ao < 0.2) & (wsum > NOSTRIL_SEEN)   # burnun iyi gorulen saglam teni
        skin_n = np.median(col[nsk], axis=0) if nsk.sum() > 500 else mean
        fac = NOSTRIL_SHADE[0] + (NOSTRIL_SHADE[1] - NOSTRIL_SHADE[0]) * depth
        col = (1.0 - a)[:, None] * col + a[:, None] * (fac[:, None] * skin_n[None])
        info["nostril_texels"] = int((a > 0.5).sum())
    else:
        a = np.zeros(len(P))
    conf = wsum_photo / (wsum_photo + prior_t) * (1.0 - a)      # 1: fotograf rengi, 0: dolgu / ten / delik
    if generic:
        conf = conf * keep
    conf_m = conf.copy()                                        # yansima guveni: + hizalanmis fotograftan boyanan kulak
    for ix, alpha, _ in (paints if generic else []):
        conf_m[ix] = np.maximum(conf_m[ix], alpha)
    info["_detail"] = {"rr": rr.astype(np.int32), "cc": cc.astype(np.int32), "w": detail_w,
                       "conf": conf.astype(np.float32), "flow": flows, "align": info.pop("_align", None),
                       "ears": ear_detail}
    region = np.maximum(basal_t, zone_ear) if generic else basal_t
    tex = np.zeros((S, S, 3), np.float32)
    tex[rr, cc] = col
    tex = push_pull(tex, valid)
    if MIRROR and len(verts) == 5023 and region.max() > 0:      # zayif kulak / burun tabani karsi taraftan
        try:
            tex, wm = mirror_fill(tex, uvd, scene, verts, rr, cc, tri, b, conf_m, region)
            info["_detail"]["mirror"] = wm                      # ince ayrinti ayni payla yansitir
            info["mirror_texels"] = int((wm > 0.5).sum())
        except Exception as e:                                  # noqa: BLE001  yansimasiz devam
            info["mirror_error"] = f"{type(e).__name__}: {e}"
    if generic:
        tex = hair_detail(tex, rr, cc, tri, b, wsum / (wsum + prior_t), keep)
    t3 = time.perf_counter()
    info.update(seen=float(seen.mean()), time={"hazirlik": t1 - t0, "goruntuler": t2 - t1, "doldurma": t3 - t2})
    return tex.clip(0, 255).astype(np.uint8), info


def add_detail(tex: np.ndarray, info: dict, verts: np.ndarray, faces: np.ndarray, uvd_hi: dict,
               views: list[dict]) -> np.ndarray:
    """2048'lik dokuyu uvd_hi boyutuna (4096) buyutur ve 2048'in tasiyamadigi ince ayrintiyi ekler.

    Yuksek dokuda yalniz renk orneklenir (tam cozunurluklu fotograftan); gorus agirliklari (gorunurluk, maske,
    aci, uyum, on bolge) 2048'lik pisirmeden bilineer buyutulur, blend_two_band'in yuksek bandi gibi
    (w / wmax)^HI_POW ile birlestirilir. Ayrinti = yuksek doku - (2048'e indirilip geri buyutulmus hali).
    Dolgu, kulak / boyun ten dolgusu ve burun deligi karartmasinda ayrinti eklenmez (info['_detail']['conf']).
    """
    d = info["_detail"]
    S0, S = tex.shape[0], int(uvd_hi["tex_size"])
    rr0, cc0 = d["rr"], d["cc"]

    def up(vals: np.ndarray) -> np.ndarray:
        m = np.zeros((S0, S0), np.float32)
        m[rr0, cc0] = vals
        return cv2.resize(m, (S, S), interpolation=cv2.INTER_LINEAR)

    fid = uvd_hi["face_id"]
    rr, cc = np.nonzero(fid >= 0)
    conf = up(d["conf"])[rr, cc]
    use = conf > 0.02
    ears = []                                                   # hizalanmis 90 derece fotograftan boyanan kulaklar
    for e in d.get("ears") or []:
        fa, fz = np.zeros(len(rr0), np.float32), np.zeros(len(rr0), np.float32)
        fa[e["ix"]], fz[e["ix"]] = e["alpha"], e["zone"]
        ea, ez = up(fa)[rr, cc], up(fz)[rr, cc]
        use |= ea > 0.02
        ears.append((e, ea, ez))
    rr, cc, conf = rr[use], cc[use], conf[use]
    ears = [(e, ea[use], ez[use]) for e, ea, ez in ears]
    tri = faces.astype(np.int32)[fid[rr, cc]]
    b = uvd_hi["bary"][rr, cc]
    v32 = verts.astype(np.float32)
    P = v32[tri[:, 0]] * b[:, :1] + v32[tri[:, 1]] * b[:, 1:2] + v32[tri[:, 2]] * b[:, 2:]
    ws = []
    for v in views:
        if v["name"] in d["w"]:
            ix, w0 = d["w"][v["name"]]
            full = np.zeros(len(rr0), np.float32)
            full[ix] = w0
            ws.append((v, up(full)[rr, cc]))
    if not ws:
        return cv2.resize(tex, (S, S), interpolation=cv2.INTER_LINEAR)
    wmax = np.max(np.stack([w for _, w in ws]), axis=0)
    acc = np.zeros((len(P), 3), np.float32)
    ssum = np.zeros(len(P), np.float32)
    def one_view(item):
        v, w = item
        s = np.where(w > 1e-4, (w / np.maximum(wmax, 1e-12)) ** HI_POW, 0.0).astype(np.float32)
        sel = np.flatnonzero(s > 1e-3)
        if not len(sel):
            return None
        R, t, K = (np.asarray(v[k], np.float32) for k in ("R", "t", "K"))
        Ps = P[sel]
        fl = d.get("flow", {}).get(v["name"])
        if fl is not None and d.get("align") is not None:     # bake_views'teki hizalama akisi (2048 texel)
            q = S0 / S
            Pq, okq = warped_points(fl, d["align"], (cc[sel] + 0.5) * q, (rr[sel] + 0.5) * q)
            Ps = np.where(okq[:, None], Pq, Ps).astype(np.float32)
        xc = Ps @ R.T + t
        u = K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2]
        y = K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]
        img = v.get("image_hr")
        sc = 1.0 if img is None else img.shape[1] / v["image"].shape[1]
        col = render.sample_bilinear(v["image"] if img is None else img, u * sc, y * sc)
        return sel, s[sel], col

    with ThreadPoolExecutor(max_workers=max(1, min(len(ws), VIEW_THREADS))) as ex:
        for r in ex.map(one_view, ws):
            if r is not None:
                sel, s_, col = r
                acc[sel] += s_[:, None] * col
                ssum[sel] += s_
    ok = ssum > 1e-6
    base = cv2.resize(tex.astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
    hi = base.copy()
    hi[rr[ok], cc[ok]] = acc[ok] / ssum[ok, None]
    a = np.zeros((S, S), np.float32)
    a[rr[ok], cc[ok]] = np.clip(conf[ok], 0.0, 1.0)
    vd = {v["name"]: v for v in views}
    for e, ea, ez in ears:
        sel = np.flatnonzero(ea > 0.02)
        v = vd.get(e["view"])
        if v is None or not len(sel):
            continue
        R, t, K = (np.asarray(v[q], np.float64) for q in ("R", "t", "K"))
        xc = P[sel].astype(np.float64) @ R.T + t
        u = K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2]
        y = K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]
        z = ez[sel]
        A, c = e["A"], e["c"]
        uw = u + z * (A[0, 0] * u + A[0, 1] * y + c[0] - u)
        yw = y + z * (A[1, 0] * u + A[1, 1] * y + c[1] - y)
        img = v.get("image_hr")
        sc = 1.0 if img is None else img.shape[1] / v["image"].shape[1]
        col = render.sample_bilinear(v["image"] if img is None else img, uw * sc, yw * sc) * np.asarray(e["gain"])[None]
        al = np.clip(ea[sel], 0.0, 1.0)[:, None]
        hi[rr[sel], cc[sel]] = (1.0 - al) * hi[rr[sel], cc[sel]] + al * col
        a[rr[sel], cc[sel]] = np.maximum(a[rr[sel], cc[sel]], al[:, 0])
    low = cv2.resize(cv2.resize(hi, (S0, S0), interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
    out = base + a[..., None] * (hi - low)
    wm = d.get("mirror")
    if MIRROR and wm is not None and len(verts) == 5023:      # 2048'deki yansima (ayni pay) ayrintiyla tekrar
        try:
            wh = up(wm)
            ra, ca = np.nonzero((wh > 0.02) & (fid >= 0))
            if len(ra):
                scene = o3d.t.geometry.RaycastingScene()
                scene.add_triangles(o3d.core.Tensor(verts.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
                out, _ = mirror_fill(out, uvd_hi, scene, verts.astype(np.float64), ra, ca, faces[fid[ra, ca]],
                                     uvd_hi["bary"][ra, ca].astype(np.float64), None, None, w=wh[ra, ca])
        except Exception as e:                                # noqa: BLE001  yansimasiz ayrinti
            print(f"[texture] ince ayrintida yansima atlandi: {type(e).__name__}: {e}")
    return out.clip(0, 255).astype(np.uint8)


def views_from_fit(fit: dict) -> list[dict]:
    """Dokuya giren görüşler: fotoğraflar. Video kareleri (video_*) yalnız şekil için: sıkıştırma ve hareket
    bulanıklığı dokuyu yumuşatıyor, renk/pozlama da fotoğraflardan farklı."""
    hr = fit.get("images_hr") or [None] * len(fit["view_names"])
    return [{"name": str(n), "K": fit["K"][i], "R": fit["R"][i], "t": fit["t"][i],
             "image": fit["images"][i], "image_hr": hr[i], "mask": fit["masks"][i],
             "person": fit["person"][i] if "person" in fit else None,
             "seg": fit["seg"][i] if "seg" in fit else None,
             "nostril": fit["nostril"][i] if fit.get("nostril") else None} for i, n in enumerate(fit["view_names"])
            if not str(n).startswith("video_")]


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
