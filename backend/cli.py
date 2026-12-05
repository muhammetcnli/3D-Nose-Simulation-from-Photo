"""Komut satırı.

    python -m backend.cli mock                      # out/mock/fit.npz (ortalama baş + sahte kameralar)
    python -m backend.cli data/test-biz/<kisi>      # uçtan uca (pipeline hazır olunca)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from backend.flame import REPO_ROOT, get_flame

MAX_SIDE = 1600   # preprocess ile aynı: uzun kenar 1600 px


def _rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def look_camera(yaw_deg: float, dist: float = 0.5, target=(0.0, 0.0, 0.0)):
    """Başa bakan OpenCV kamerası (docs 3.2). yaw=+45 → kamera +X tarafında (= right45 görüşü).

    Dönüş R (3,3), t (3,):  x_cam = R·X + t.
    """
    r_front = np.diag([1.0, -1.0, -1.0])            # önden: kamera +Z'de, -Z'ye bakar, görüntü y'si aşağı
    ry = _rot_y(yaw_deg)
    R = r_front @ ry.T
    C = np.asarray(target) + ry @ np.array([0.0, 0.0, dist])
    t = -R @ C
    return R, t


def focal_from_exif(img, w: int, h: int) -> float:
    """f = f35 · sqrt(W²+H²) / 43.27 (docs 3.2). EXIF yoksa 1.2 · max(W, H)."""
    try:
        f35 = img.getexif().get_ifd(0x8769).get(41989)
    except Exception:
        f35 = None
    if f35:
        return float(f35) * np.hypot(w, h) / 43.27
    return 1.2 * max(w, h)


def make_mock(person_dir: Path, out_dir: Path) -> Path:
    """Biçim testi için fit.npz: β = 0, front / right45 / left45 sahte kameraları.

    Kameralar fotoğraflara gerçekten oturmaz; sadece dosya biçimini ve eksenleri (right45 = +X) sabitler.
    """
    from PIL import Image, ImageDraw, ImageOps
    from scipy.spatial import ConvexHull

    fl = get_flame()
    verts = fl.forward().astype(np.float32)
    views = {"front": 0.0, "right45": 45.0, "left45": -45.0}

    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    K_all, R_all, t_all, img_paths, mask_paths = [], [], [], [], []
    for name, yaw in views.items():
        src = person_dir / f"{name}.jpg"
        im = Image.open(src)
        W0, H0 = im.size
        f = focal_from_exif(im, W0, H0)
        im = ImageOps.exif_transpose(im).convert("RGB")
        s = MAX_SIDE / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            f *= s
        W, H = im.size
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=np.float64)
        R, t = look_camera(yaw)

        img_path = views_dir / f"{name}.png"
        im.save(img_path)

        # yüz maskesi: yüz vertex'lerinin bu kameradaki izdüşümünün dış bükey zarfı
        pc = verts[fl.masks["face"]] @ R.T + t
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
        hull = uv[ConvexHull(uv).vertices]
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in hull], fill=255)
        mask_path = views_dir / f"{name}_mask.png"
        mask.save(mask_path)

        K_all.append(K); R_all.append(R); t_all.append(t)
        img_paths.append(str(img_path.relative_to(REPO_ROOT).as_posix()))
        mask_paths.append(str(mask_path.relative_to(REPO_ROOT).as_posix()))

    out = out_dir / "fit.npz"
    np.savez(
        out,
        vertices=verts,
        vertices_flame=verts,
        faces=fl.faces.astype(np.int32),
        view_names=np.array(list(views)),
        K=np.array(K_all, dtype=np.float32),
        R=np.array(R_all, dtype=np.float32),
        t=np.array(t_all, dtype=np.float32),
        image_paths=np.array(img_paths),
        face_masks=np.array(mask_paths),
        reproj_px=np.zeros(len(views), dtype=np.float32),
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.cli")
    ap.add_argument("target", help="'mock' ya da bir kişi klasörü (data/test-biz/<kisi>)")
    ap.add_argument("--out", default=None, help="çıktı klasörü (varsayılan out/<kisi>)")
    a = ap.parse_args(argv)

    if a.target == "mock":
        out_dir = Path(a.out) if a.out else REPO_ROOT / "out" / "mock"
        path = make_mock(REPO_ROOT / "data" / "test-biz" / "eren", out_dir)
        print("yazıldı:", path)
        return 0

    person = Path(a.target)
    if not person.is_dir():
        print(f"klasör yok: {person}", file=sys.stderr)
        return 2
    raise SystemExit("Uçtan uca çalıştırma pipeline.py hazır olunca eklenecek (M2).")


if __name__ == "__main__":
    raise SystemExit(main())
