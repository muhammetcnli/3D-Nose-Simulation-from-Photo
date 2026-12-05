"""Rol C'nin geçici sahte modeli: Eren'in `out/mock/` şablon başı gelene kadar ön yüzü
geliştirmek için burunlu bir elipsoid baş + sözleşmeye (bölüm 3.4–3.5) uyan tools.json.

    python scripts/make_mock_head.py        → out/mock_c/{model.glb, tools.json, report.json}

Koordinatlar FLAME kanonik uzayı gibi: metre, +Y yukarı, +Z ileri, +X kişinin SOLU.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "out" / "mock_c"
NU, NV = 360, 220                 # boylam / enlem bölümü (burunda ~1.3 mm aralık)
A, B, C = 0.076, 0.112, 0.097     # yarı eksenler (x, y, z)
TEX = 1024


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def nose_bump(x, y):
    """Ön yüzeye +Z yönünde eklenen burun yüksekliği (metre)."""
    top, tip, sub = 0.034, -0.014, -0.028
    t = np.clip((top - y) / (top - tip), 0, 1)                 # kök 0 → uç 1
    h = 0.003 + 0.019 * t ** 1.4
    h = np.where(y < tip, 0.022 * np.clip(1 - (tip - y) / (tip - sub), 0, 1) ** 0.7, h)
    h = np.where(y < sub, 0.0, h)
    sx = 0.0055 + 0.0065 * t + np.where(y < tip, 0.004, 0.0)
    cap = smoothstep(top + 0.006, top, y)                      # kökte yumuşak başlangıç
    return np.clip(h, 0, None) * np.exp(-0.5 * (x / sx) ** 2) * cap


def build_mesh():
    lon = -np.pi + 2 * np.pi * np.arange(NU + 1) / NU          # u=0.5 → ön (+Z); dikiş arkada
    lat = np.pi / 2 - np.pi * np.arange(NV + 1) / NV
    LON, LAT = np.meshgrid(lon, lat)                            # (NV+1, NU+1)
    x = A * np.cos(LAT) * np.sin(LON)
    y = B * np.sin(LAT)
    z = C * np.cos(LAT) * np.cos(LON)
    front = smoothstep(0.02, 0.06, z)
    z = z + nose_bump(x, y) * front
    V = np.stack([x, y, z], -1).reshape(-1, 3)
    U = np.stack(np.meshgrid(np.arange(NU + 1) / NU, 1 - np.arange(NV + 1) / NV), -1).reshape(-1, 2)
    idx = np.arange((NV + 1) * (NU + 1)).reshape(NV + 1, NU + 1)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    # dışa bakan sarım
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.mean(np.einsum("ij,ij->i", n, V[F].mean(1))) < 0:
        F = F[:, ::-1]
    return V.astype(np.float32), F.astype(np.int64), U.astype(np.float32)


def build_texture():
    r = np.arange(TEX) + 0.5
    uu, vv = np.meshgrid(r / TEX, 1 - r / TEX)                  # görüntü satırı 0 = v 1
    lon, lat = -np.pi + 2 * np.pi * uu, -np.pi / 2 + np.pi * vv
    x, y, z = A * np.cos(lat) * np.sin(lon), B * np.sin(lat), C * np.cos(lat) * np.cos(lon)
    img = np.zeros((TEX, TEX, 3), np.float32) + np.array([224, 182, 155])
    checker = ((np.floor(uu * 32) + np.floor(vv * 32)) % 2) * 10 - 5
    img += checker[..., None]
    hair = (y > 0.062) | ((z < -0.01) & (y > -0.04))
    img[hair] = [58, 42, 34]
    for sx in (-1, 1):
        eye = ((x - sx * 0.032) / 0.013) ** 2 + ((y - 0.036) / 0.0055) ** 2 < 1
        img[eye & (z > 0)] = [245, 245, 240]
        iris = ((x - sx * 0.032) / 0.0045) ** 2 + ((y - 0.036) / 0.0045) ** 2 < 1
        img[iris & (z > 0)] = [70, 50, 35]
        brow = ((x - sx * 0.033) / 0.018) ** 2 + ((y - 0.051) / 0.003) ** 2 < 1
        img[brow & (z > 0)] = [60, 45, 35]
    mouth = (x / 0.024) ** 2 + ((y + 0.048) / 0.006) ** 2 < 1
    img[mouth & (z > 0)] = [176, 92, 90]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def nearest(V, p, front_only=True):
    d = np.linalg.norm(V - np.asarray(p), axis=1)
    if front_only:
        d[V[:, 2] < 0.03] = np.inf
    return int(np.argmin(d))


def surface_point(V, x, y):
    """(x, y)'ye en yakın ön yüzey vertex'i."""
    m = V[:, 2] > 0.03
    d = np.hypot(V[:, 0] - x, V[:, 1] - y)
    d[~m] = np.inf
    return int(np.argmin(d))


def look_camera(yaw_deg, dist=0.5, target=(0.0, 0.0, 0.02)):
    """backend/cli.py ile aynı kural: x_cam = R·X + t (OpenCV), yaw=+45 → kamera +X'te (right45)."""
    a = np.deg2rad(yaw_deg)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R = np.diag([1.0, -1.0, -1.0]) @ ry.T
    C = np.asarray(target) + ry @ np.array([0.0, 0.0, dist])
    return R, -R @ C


def synthetic_views(V, F, U, tex, out_dir):
    """Bilinen kameralarla 'fotoğraf': her vertex dokudaki rengiyle, derinliğe göre boyanır.
    Ön yüzün kanıt modu bu kameralarla mesh'i bu görüntülere birebir oturtmalı (dönüşüm testi)."""
    W, H, f = 1200, 1600, 2600.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    texa = np.asarray(tex)
    T = texa.shape[0]
    col = texa[np.clip(((1 - U[:, 1]) * T).astype(int), 0, T - 1), np.clip((U[:, 0] * T).astype(int), 0, T - 1)]
    vn = np.zeros_like(V, dtype=np.float64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    (out_dir / "views").mkdir(parents=True, exist_ok=True)
    views = []
    for name, yaw in (("front", 0), ("right45", 45), ("left45", -45)):
        R, t = look_camera(yaw)
        pc = V @ R.T + t
        vis = ((vn @ R.T) * -pc).sum(1) > 0
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
        img = np.full((H, W, 3), 236, np.uint8)
        order = np.argsort(-pc[:, 2])                       # uzaktan yakına: yakın olan üstte kalır
        order = order[vis[order]]
        x = np.round(uv[order, 0]).astype(int); y = np.round(uv[order, 1]).astype(int)
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                xx, yy = x + dx, y + dy
                ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
                img[yy[ok], xx[ok]] = col[order[ok]]
        Image.fromarray(img).save(out_dir / "views" / f"{name}.jpg", quality=90)
        views.append({"name": name, "width": W, "height": H, "K": K.round(3).tolist(),
                      "R": R.round(6).tolist(), "t": t.round(6).tolist(), "reproj_px": 0.0})
    return views


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    V, F, U = build_mesh()
    tex = build_texture()

    mid = (np.abs(V[:, 0]) < 0.0015) & (V[:, 1] > -0.02) & (V[:, 1] < 0.0) & (V[:, 2] > 0)
    tip_i = int(np.flatnonzero(mid)[np.argmax(V[mid, 2])])
    ref_xy = {
        "glabella": (0, 0.046), "nasion": (0, 0.031), "rhinion": (0, 0.012),
        "subnasale": (0, -0.029), "columella": (0, -0.024), "labrale_sup": (0, -0.041),
        "dome_l": (0.0055, -0.013), "dome_r": (-0.0055, -0.013),
        "alar_l": (0.0165, -0.025), "alar_r": (-0.0165, -0.025),
        "alar_crease_l": (0.0155, -0.019), "alar_crease_r": (-0.0155, -0.019),
        "dorsum_l": (0.0055, 0.012), "dorsum_r": (-0.0055, 0.012),
        "en_l": (0.017, 0.036), "en_r": (-0.017, 0.036),
    }
    ref_vertex = {k: surface_point(V, *xy) for k, xy in ref_xy.items()}
    ref_vertex["pronasale"] = tip_i
    # columella / subnasale yüzeyin altında: burnun alt yüzünden seç
    refs = {k: V[i].round(6).tolist() for k, i in ref_vertex.items()}
    P = lambda k: V[ref_vertex[k]]

    nose_mask = smoothstep(0.0002, 0.0012, nose_bump(V[:, 0], V[:, 1]) * (V[:, 2] > 0.03))
    nose_mask = np.maximum(nose_mask, (np.linalg.norm(V[:, :2] - [0, -0.02], axis=1) < 0.024) * (V[:, 2] > 0.05))

    def weights(centers, r_in, r_out, mirror=False):
        X = V.copy()
        if mirror:
            X[:, 0] = np.abs(X[:, 0])
        d = np.min([np.linalg.norm(X - c, axis=1) for c in centers], axis=0)
        w = (1 - smoothstep(r_in / 1000, r_out / 1000, d)) * nose_mask
        idx = np.flatnonzero(w > 1e-4)
        return idx.tolist(), np.round(w[idx], 4).tolist()

    def wid(a, b):
        return round(float(abs(P(a)[0] - P(b)[0])) * 1000, 3)

    T = []

    def add(tid, label, lo, hi, op, view, centers, r_in, r_out, unit="mm", mirror=False, **kw):
        idx, w = weights(centers, r_in, r_out, mirror)
        T.append({"id": tid, "label": label, "unit": unit, "min": lo, "max": hi,
                  "step": 0.5 if unit == "°" else 0.1, "default": 0, "op": op, "view": view,
                  **kw, "idx": idx, "w": w})

    add("dorsal_hump", "Sırt kemeri", -4, 2, "translate", "right90", [P("rhinion")], 3, 11, axis=[0, 0, 1])
    add("tip_projection", "Uç çıkıklığı", -4, 4, "translate", "right90", [P("pronasale")], 3, 14, axis=[0, 0, 1])
    # Sağ el kuralı: +X etrafında + açı ucu AŞAĞI indirir. "+ = uç yukarı" için eksen −X.
    add("tip_rotation", "Uç kalkıklığı", -15, 15, "rotate", "right90", [P("pronasale")], 4, 14, unit="°",
        axis=[-1, 0, 0], pivot=P("subnasale").round(6).tolist())
    add("tip_width", "Uç genişliği", -3, 1, "scale_x", "bottom", [P("pronasale")], 7, 12, ref_width_mm=wid("dome_l", "dome_r"))
    add("alar_base", "Kanat tabanı", -4, 2, "scale_x", "bottom", [P("alar_l") * [np.sign(P("alar_l")[0]), 1, 1]], 3, 10, mirror=True,
        ref_width_mm=wid("alar_l", "alar_r"))
    add("dorsum_width", "Sırt genişliği", -2, 2, "scale_x", "front", [P("rhinion")], 7, 12, ref_width_mm=wid("dorsum_l", "dorsum_r"))

    tools = {
        "version": 1,
        "mock": True,
        "vertex_count": int(len(V)),
        "flame_index": list(range(len(V))),
        "head_center": [0.0, 0.0, 0.02],
        "refs": refs,
        "tools": T,
        "ref_vertex": ref_vertex,
        "metrics": [
            {"id": "nasofrontal_deg", "label": "Alın–burun açısı", "unit": "°", "normal": [115, 135]},
            {"id": "nasolabial_deg", "label": "Burun–dudak açısı", "unit": "°", "normal": [90, 110]},
            {"id": "goode_ratio", "label": "Uç çıkıklığı oranı (Goode)", "unit": "", "normal": [0.55, 0.6]},
            {"id": "nasal_length_mm", "label": "Burun uzunluğu", "unit": "mm", "normal": None},
            {"id": "tip_projection_mm", "label": "Uç çıkıklığı", "unit": "mm", "normal": None},
            {"id": "alar_width_mm", "label": "Kanat genişliği", "unit": "mm", "normal": None},
            {"id": "alar_intercanthal_ratio", "label": "Kanat / göz arası oranı", "unit": "", "normal": [0.9, 1.1]},
        ],
        "presets": [
            {"id": "straight_dorsum", "label": "Düz sırt", "values": {"dorsal_hump": -3}},
            {"id": "upturned_tip", "label": "Kalkık uç", "values": {"tip_rotation": 8, "tip_projection": 1}},
            {"id": "refined_tip", "label": "İnce uç", "values": {"tip_width": -2}},
            {"id": "natural_reduction", "label": "Doğal küçültme",
             "values": {"dorsal_hump": -2, "tip_width": -1, "alar_base": -2, "dorsum_width": -1}},
        ],
    }
    views = synthetic_views(V.astype(np.float64), F, U, tex, OUT)
    report = {"mock": True, "warnings": [], "timings": {}, "views": views,
              "accuracy": {"reproj_px_mean": 2.1, "silhouette_err_mm": 0.8, "intercanthal_mm": wid("en_l", "en_r")}}

    mesh = trimesh.Trimesh(V, F, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=U, image=tex))
    mesh.export(OUT / "model.glb")
    (OUT / "tools.json").write_text(json.dumps(tools, ensure_ascii=False), encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    back = trimesh.load(OUT / "model.glb", force="mesh", process=False)
    assert len(back.vertices) == len(V), (len(back.vertices), len(V))
    print(f"{OUT}: {len(V)} vertex, {len(F)} üçgen")
    for t in T:
        print(f"  {t['id']:15s} {len(t['idx']):6d} vertex  max w={max(t['w']):.2f}  "
              + (f"ref_width={t['ref_width_mm']} mm" if "ref_width_mm" in t else ""))
    print("  pronasale", refs["pronasale"], " burun ucu çıkıntısı (mm):", round(refs["pronasale"][2] * 1000 - 97, 1))


if __name__ == "__main__":
    main()
