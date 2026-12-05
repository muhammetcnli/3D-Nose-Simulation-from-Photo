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


def load_uv() -> dict:
    d = np.load(config.UV_NPZ, allow_pickle=False)
    return {k: d[k] for k in d.files}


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
    """tools.json icerigi. Referans konumlari kisinin kendi mesh'inden okunur."""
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
        "metrics": [],      # 22:00 teslimi (bolum 10.1)
        "presets": [],      # 22:00 teslimi (bolum 10.4)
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


def main() -> None:
    from backend.uv import load_template
    ap = argparse.ArgumentParser(description="GLB + tools.json")
    ap.add_argument("--mock", action="store_true", help="sablon bastan out/mock/ uret")
    args = ap.parse_args()
    if not args.mock:
        ap.error("simdilik sadece --mock")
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
