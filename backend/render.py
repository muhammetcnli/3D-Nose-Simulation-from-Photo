"""Debug render'lari: Open3D RaycastingScene ile isinsiz (rasterizer'siz) basit goruntu.

Standart 6 gorunum ARCHITECTURE.md 3.7'ye uyar. Kamera head_center'a bakar.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from backend import config

_S45 = np.sin(np.radians(45.0))
_S55, _C55 = np.sin(np.radians(55.0)), np.cos(np.radians(55.0))
VIEW_DIRS = {  # head_center'dan kameraya birim yon
    "front": (0.0, 0.0, 1.0),
    "right45": (_S45, 0.0, _S45),
    "left45": (-_S45, 0.0, _S45),
    "right90": (1.0, 0.0, 0.0),
    "left90": (-1.0, 0.0, 0.0),
    "bottom": (0.0, -_S55, _C55),
}


def camera(view: str, size: int = 512) -> dict:
    """Gorunum adindan look-at kamera (OpenCV K, R, t) uretir."""
    c = np.asarray(config.HEAD_CENTER, np.float64)
    eye = c + config.VIEW_DIST * np.asarray(VIEW_DIRS[view])
    fwd = (c - eye) / np.linalg.norm(c - eye)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])          # kamera: x sag, y asagi, z ileri
    t = -R @ eye
    f = 0.5 * size / np.tan(np.radians(config.VIEW_FOV_DEG) / 2)
    K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])
    return {"K": K, "R": R, "t": t, "eye": eye, "size": size}


def project(points: np.ndarray, cam: dict) -> np.ndarray:
    """(N,3) model uzayi -> (N,2) piksel."""
    xc = points @ cam["R"].T + cam["t"]
    uv = xc @ cam["K"].T
    return uv[:, :2] / uv[:, 2:3]


def raycast(verts: np.ndarray, faces: np.ndarray, cam: dict) -> dict:
    """Her piksel icin isin atar. Donus: face_id (H,W, -1=bos), bary (H,W,3), normal (H,W,3), ray_dir."""
    n = cam["size"]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts.astype(np.float32)),
                        o3d.core.Tensor(faces.astype(np.uint32)))
    jj, ii = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    pix = np.stack([jj, ii, np.ones_like(ii)], -1).reshape(-1, 3)
    d_cam = pix @ np.linalg.inv(cam["K"]).T
    d = d_cam @ cam["R"]                       # R^T ile dunyaya
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(cam["eye"], d.shape), d], 1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    fid = hit["primitive_ids"].numpy().astype(np.int64)
    fid[fid == o3d.t.geometry.RaycastingScene.INVALID_ID] = -1
    uv = hit["primitive_uvs"].numpy()          # p = (1-u-v)*v0 + u*v1 + v*v2
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)
    return {
        "face_id": fid.reshape(n, n),
        "bary": bary.reshape(n, n, 3),
        "normal": hit["primitive_normals"].numpy().reshape(n, n, 3),
        "ray_dir": d.reshape(n, n, 3),
    }


def shade(hit: dict) -> np.ndarray:
    """Kamera yonunden isikla gri golgeleme (H,W) 0..1, bos piksel 1 (beyaz)."""
    lam = np.abs((hit["normal"] * hit["ray_dir"]).sum(-1))
    s = 0.25 + 0.75 * lam
    s[hit["face_id"] < 0] = 1.0
    return s
