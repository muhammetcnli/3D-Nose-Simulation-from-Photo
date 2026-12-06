"""GLB + tools.json yazimi (ARCHITECTURE.md 3.4, 3.5).

Kullanim:
  python -m backend.export --mock      sablon bas (beta = 0) + bolge renkli dama tahtasi doku -> out/mock/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from backend import config, tools

VIEW_TR = {"front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°", "right90": "Sağ 90°", "left90": "Sol 90°",
           "alt": "Alttan"}


def load_uv() -> dict:
    d = np.load(config.UV_NPZ, allow_pickle=False)
    return {k: d[k] for k in d.files}


_RASTER: dict = {}


def uv_raster(uvd: dict, size: int) -> dict:
    """Ayni UV duzeni, baska doku boyutu icin texel rasteri. assets/flame/uv_<size>.npz'de onbellek (ilk sefer
    birkac sn); uv.npz yeniden uretilirse imza tutmaz ve yeniden hesaplanir."""
    if int(uvd["tex_size"]) == size:
        return uvd
    sig = float(np.abs(uvd["uv"]).sum()) + len(uvd["faces_uv"])
    key = (size, sig)
    if key not in _RASTER:
        path = config.UV_NPZ.with_name(f"uv_{size}.npz")
        fid = bary = None
        if path.exists():
            d = np.load(path)
            if int(d["tex_size"]) == size and abs(float(d["uv_sig"]) - sig) < 1e-6 * max(sig, 1.0):
                fid, bary = d["face_id"], d["bary"]
        if fid is None:
            from backend.uv import rasterize
            fid, bary = rasterize(uvd["uv"], uvd["faces_uv"], size)
            np.savez(path, tex_size=np.int32(size), face_id=fid, bary=bary, uv_sig=np.float64(sig))
        _RASTER.clear()
        _RASTER[key] = (fid, bary)
    fid, bary = _RASTER[key]
    return dict(uvd, tex_size=np.int32(size), face_id=fid, bary=bary)


def write_glb(path: Path, verts: np.ndarray, uvd: dict, texture_rgb: np.ndarray) -> int:
    """FLAME vertex'leri (5023,3) -> dikislerde bolunmus GLB. Donus: GLB vertex sayisi (Ng)."""
    vg = np.asarray(verts, np.float32)[uvd["flame_index"]]
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture_rgb, "RGB"), metallicFactor=0.0, roughnessFactor=1.0)
    mesh = trimesh.Trimesh(vertices=vg, faces=uvd["faces_uv"], process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uvd["uv"], material=mat))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(mesh.export(file_type="glb"))
    return len(vg)


def tools_json(verts: np.ndarray, faces: np.ndarray, masks: dict, refs: dict[str, int], uvd: dict) -> dict:
    """tools.json icerigi. Referans konumlari kisinin kendi mesh'inden okunur; subnasale / columella kisinin
    profilinde yeniden bulunur (tools.person_refs)."""
    refs = tools.person_refs(verts, refs)
    fi = uvd["flame_index"]
    first = {}                                       # FLAME indeksi -> ilk GLB vertex'i
    for g, i in enumerate(fi.tolist()):
        first.setdefault(i, g)
    return {
        "version": 1,
        "vertex_count": int(len(fi)),
        "flame_index": fi.tolist(),
        "head_center": list(config.HEAD_CENTER),
        "refs": {k: np.round(verts[i], 6).tolist() for k, i in refs.items()},
        "tools": tools.build(verts, faces, masks, refs, fi),
        "ref_vertex": {k: first[i] for k, i in refs.items()},
        "metrics": tools.METRICS,      # bolum 10.1, hesap: tools.compute_metrics / frontend metrics.js
        "presets": tools.presets(verts, faces, refs),      # bolum 10.4, sirt kemeri kisiye gore
    }


def mock_texture(uvd: dict, faces: np.ndarray, masks: dict) -> np.ndarray:
    """Bolge renkli dama tahtasi: ten, burun kirmizi, goz mavi. UV yonu tarayicida gozle dogrulansin diye."""
    from backend.uv import face_regions
    S = int(uvd["tex_size"])
    reg = face_regions(faces, masks)
    colors = np.array([[200, 200, 200], [225, 185, 160], [215, 60, 50], [70, 110, 200]], np.float32)
    fid = uvd["face_id"]
    img = np.empty((S, S, 3), np.float32)
    img[:] = colors[1]
    ok = fid >= 0
    img[ok] = colors[reg[fid[ok]]]
    r, c = np.mgrid[0:S, 0:S]
    chk = ((r // (S // 64) + c // (S // 64)) % 2).astype(bool)
    img[chk] *= 0.85
    return img.clip(0, 255).astype(np.uint8)


def run(fit_dir: Path, out_dir: Path | None = None) -> dict:
    """fit.npz -> doku -> model.glb + tools.json + report.json. Pipeline bunu cagirir.

    Doku basarisiz olursa duz ten rengine duser (ARCHITECTURE.md bolum 6), model her zaman yazilir.
    Donus: report sozlugu (report.json ile ayni).
    """
    from backend import texture
    from backend.uv import load_template
    fit_dir = Path(fit_dir)
    out_dir = Path(out_dir) if out_dir else fit_dir
    t0 = time.perf_counter()
    _, _, masks = load_template()
    uvd = load_uv()
    refs = tools.load_refs()
    report: dict = {"fallbacks": [], "warnings": [], "timings": {}}

    fit = texture.load_fit(fit_dir)
    verts = fit["vertices"].astype(np.float64)
    faces = fit["faces"].astype(np.int64)
    t1 = time.perf_counter()
    views = texture.views_from_fit(fit)
    try:
        tex, info = texture.bake_views(verts, faces, uvd, views, debug=False)
        report["texture"] = {"seen": round(info["seen"], 4),
                             "coverage": {k: round(c, 4) for k, c in info["coverage"].items()},
                             "agreement": {k: round(a, 3) for k, a in info["agreement"].items()},
                             "view_factor": {k: round(f, 3) for k, f in info["view_factor"].items()},
                             "gain": info.get("gain", {})}
        if "ear_hair" in info:                              # kulak basina sac payi (> 0.5: sacla kapali, ten dolgusu yok)
            report["texture"]["ear_hair"] = info["ear_hair"]
        for q in ("ear_align", "ear_photo"):                # 90 derece fotograftan hizalanip boyanan kulaklar
            if q in info:
                report["texture"][q] = info[q]
        for k, f in info["view_factor"].items():
            if f < 0.5:
                report["warnings"].append(
                    f"{VIEW_TR.get(k, k)} fotoğraf modele iyi oturmadı; yüzün yanlış renk almaması için dokuda "
                    + ("kullanılmadı." if f == 0 else "az kullanıldı."))
        if config.TEX_DETAIL_SIZE and config.TEX_DETAIL_SIZE > tex.shape[0]:
            td = time.perf_counter()
            try:                                            # ince ayrinti basarisizsa 2048'lik doku kalir
                tex = texture.add_detail(tex, info, verts, faces, uv_raster(uvd, config.TEX_DETAIL_SIZE), views)
                report["texture"]["detail_size"] = int(tex.shape[0])
                report["texture"]["full_res_views"] = [v["name"] for v in views if v.get("image_hr") is not None]
            except Exception as e:                          # noqa: BLE001
                report["fallbacks"].append("texture_detail")
                print(f"[export] ince ayrinti eklenemedi, 2048 doku kullanildi: {type(e).__name__}: {e}")
            report["timings_detail_s"] = round(time.perf_counter() - td, 3)
    except Exception as e:                                  # Kisi 1 asla cokmez: duz ten rengi
        S = int(uvd["tex_size"])
        tex = np.empty((S, S, 3), np.uint8)
        tex[:] = (205, 165, 145)
        report["fallbacks"].append("texture")
        report["warnings"].append(f"Doku üretilemedi, düz ten rengi kullanıldı ({type(e).__name__}).")
    t2 = time.perf_counter()

    ng = write_glb(out_dir / "model.glb", verts, uvd, tex)
    tj = tools_json(verts, faces, masks, refs, uvd)
    (out_dir / "tools.json").write_text(json.dumps(tj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    t3 = time.perf_counter()

    icd = float(np.linalg.norm(verts[refs["en_l"]] - verts[refs["en_r"]]) * 1000)
    report["intercanthal_mm"] = round(icd, 2)
    if not 28 <= icd <= 38:
        report["warnings"].append(f"İç göz köşeleri arası {icd:.1f} mm (beklenen 28–38): ölçek şüpheli.")
    report["vertex_count"] = ng
    report["timings"] = {"load": round(t1 - t0, 3), "texture": round(t2 - t1, 3), "export": round(t3 - t2, 3)}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    from backend.uv import load_template
    ap = argparse.ArgumentParser(description="GLB + tools.json")
    ap.add_argument("fit_dir", nargs="?", help="fit.npz iceren klasor (out/<kisi>)")
    ap.add_argument("--mock", action="store_true", help="sablon bastan out/mock/ uret (gri doku)")
    args = ap.parse_args()
    if args.fit_dir:
        rep = run(Path(args.fit_dir))
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        print(f"yazildi: {Path(args.fit_dir) / 'model.glb'}, tools.json, report.json")
        return
    if not args.mock:
        ap.error("fit_dir ya da --mock")
    t0 = time.perf_counter()
    v, f, masks = load_template()
    uvd = load_uv()
    refs = tools.load_refs()
    out = config.OUT / "mock"
    ng = write_glb(out / "model.glb", v, uvd, mock_texture(uvd, f, masks))
    tj = tools_json(v, f, masks, refs, uvd)
    (out / "tools.json").write_text(json.dumps(tj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Ng={ng}, araclar: " + ", ".join(f"{t['id']}({len(t['idx'])})" for t in tj["tools"]))
    print(f"yazildi: {out / 'model.glb'} ({(out / 'model.glb').stat().st_size / 1e6:.1f} MB), "
          f"{out / 'tools.json'} ({(out / 'tools.json').stat().st_size / 1e3:.0f} KB), {time.perf_counter() - t0:.1f} sn")


if __name__ == "__main__":
    main()
