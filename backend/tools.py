"""Burun araclari: referans noktalari, vertex agirliklari ve Python referans deformasyonu.

Matematik ARCHITECTURE.md bolum 4'e birebir uyar; frontend/src/tools.js ayni formulleri kullanir.
Agirliklar ve referanslar FLAME indeksinde hesaplanir, sonra flame_index ile bolunmus (GLB) vertex'lere kopyalanir.

Kullanim:
  python -m backend.tools --refs      sablonda referanslari bulur -> assets/flame/nose_refs.json + debug gorselleri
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
    dict(id="dorsal_hump", label="Sırt kemeri", unit="mm", min=-4, max=2, op="translate", axis=[0, 0, 1],
         centers=["rhinion"], r=(3, 11), view="right90"),
    dict(id="tip_projection", label="Uç çıkıklığı", unit="mm", min=-4, max=4, op="translate", axis=[0, 0, 1],
         centers=["pronasale"], r=(3, 14), view="right90"),
    # Sag el kuralinda +X etrafinda pozitif donus ucu ASAGI indirir; "+ = uc yukari" icin eksen -X.
    dict(id="tip_rotation", label="Uç kalkıklığı", unit="°", min=-15, max=15, op="rotate", axis=[-1, 0, 0],
         centers=["pronasale"], r=(4, 14), view="right90", pivot="subnasale"),
    dict(id="tip_width", label="Uç genişliği", unit="mm", min=-3, max=1, op="scale_x",
         centers=["pronasale"], r=(4, 10), view="bottom", ref_pair=("dome_l", "dome_r")),
    dict(id="alar_base", label="Kanat tabanı genişliği", unit="mm", min=-4, max=2, op="scale_x",
         centers=["alar_l", "alar_r"], r=(3, 10), view="bottom", ref_pair=("alar_l", "alar_r")),
    dict(id="dorsum_width", label="Sırt genişliği", unit="mm", min=-2, max=2, op="scale_x",
         centers=["rhinion"], r=(4, 12), view="front", ref_pair=("dorsum_l", "dorsum_r")),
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

    # Dis profil: +-2 mm y komsulugundaki en one cikan noktadan 2 mm'den fazla geride kalan orta hat
    # vertex'leri elenir (agiz ici, burun deligi).
    def profile(cand: np.ndarray) -> np.ndarray:
        y, z = v[cand, 1], v[cand, 2]
        keep = [z[k] >= z[np.abs(y - y[k]) < 2 * MM].max() - 2 * MM for k in range(len(cand))]
        return cand[np.asarray(keep, bool)]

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


def build(v: np.ndarray, f: np.ndarray, masks: dict, refs: dict[str, int], flame_index: np.ndarray) -> list[dict]:
    """6 aracin tools.json girdileri (GLB vertex indeksleri ve agirliklariyla)."""
    graph = edge_graph(v, f)
    region = dilate(masks["nose"], graph, rings=3)
    out = []
    for spec in TOOL_SPECS:
        centers = [refs[c] for c in spec["centers"]]
        r_in, r_out = spec["r"][0] * MM, spec["r"][1] * MM
        d = dijkstra(graph, indices=centers, limit=2 * r_out).min(0)   # simetrik: merkezlerin minimumu
        w = 1.0 - smoothstep(r_in, r_out, d)
        w[~region] = 0.0
        w_g = w[flame_index]
        sel = np.nonzero(w_g > 1e-4)[0]
        tool = {k: spec[k] for k in ("id", "label", "unit", "min", "max", "op", "view")}
        tool.update(step=0.1 if spec["unit"] == "mm" else 0.5, default=0)
        if spec["op"] in ("translate", "rotate"):
            tool["axis"] = spec["axis"]
        if spec["op"] == "rotate":
            tool["pivot"] = v[refs[spec["pivot"]]].round(6).tolist()
        if spec["op"] == "scale_x":
            a, b = spec["ref_pair"]
            tool["ref_width_mm"] = round(abs(v[refs[a], 0] - v[refs[b], 0]) / MM, 3)
        tool["idx"] = sel.tolist()
        tool["w"] = np.round(w_g[sel], 4).tolist()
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
        else:
            raise ValueError(f"bilinmeyen op: {t['op']}")
        out[idx] += d
    return out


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


def main() -> None:
    from backend.uv import load_template
    ap = argparse.ArgumentParser(description="Burun araclari")
    ap.add_argument("--refs", action="store_true", help="sablonda referanslari bul ve kaydet")
    args = ap.parse_args()
    v, f, masks = load_template()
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
