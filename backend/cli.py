"""Komut satırı.

    python -m backend.cli mock                      # out/mock/fit.npz (ortalama baş + sahte kameralar)
    python -m backend.cli data/test-biz/<kisi>      # uçtan uca → out/<kisi>/model.glb, tools.json, report.json
    python -m backend.cli data/test-biz/<kisi> --no-video   # klasörde video.* olsa da yalnız fotoğraflar
    python -m backend.cli data/test-biz/<kisi> --video-only # yalnız video (sitedeki "Video" seçimi gibi)

Klasördeki video.mp4 / .mov / .m4v / .webm fotoğraflara ek olarak kendiliğinden kullanılır (F13, bkz. video.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from backend.flame import REPO_ROOT, get_flame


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


def make_mock(person_dir: Path, out_dir: Path) -> Path:
    """Biçim testi için fit.npz: β = 0, front / right45 / left45 sahte kameraları.

    Kameralar fotoğraflara gerçekten oturmaz; sadece dosya biçimini ve eksenleri (right45 = +X) sabitler.
    """
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull

    from backend.preprocess import load_image   # aynı EXIF odak ve 1600 px küçültme

    fl = get_flame()
    verts = fl.forward().astype(np.float32)
    views = {"front": 0.0, "right45": 45.0, "left45": -45.0}

    views_dir = out_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    K_all, R_all, t_all, img_paths, mask_paths = [], [], [], [], []
    for name, yaw in views.items():
        arr, f = load_image(person_dir / f"{name}.jpg")
        im = Image.fromarray(arr)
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
    if hasattr(sys.stdout, "reconfigure"):     # Windows konsolunda Türkçe karakterler (--help dahil)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m backend.cli")
    ap.add_argument("target", help="'mock' ya da bir kişi klasörü (data/test-biz/<kisi>)")
    ap.add_argument("--out", default=None, help="çıktı klasörü (varsayılan out/<kisi>)")
    ap.add_argument("--no-video", action="store_true", help="klasördeki videoyu kullanma")
    ap.add_argument("--video-only", action="store_true", help="fotoğrafları kullanma, model yalnız videodan")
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
    from backend import pipeline
    from backend.preprocess import find_views
    from backend.video import find_video
    out_dir = Path(a.out) if a.out else REPO_ROOT / "out" / person.name

    def cb(step, progress, warning=None):
        print(f"[{progress * 100:3.0f}%] {step}" + (f"  uyarı: {warning}" if warning else ""), flush=True)

    images = {} if a.video_only else {k: str(v) for k, v in find_views(person).items()}
    vid = None if a.no_video else find_video(person)
    if a.video_only and vid is None:
        print(f"video yok: {person}", file=sys.stderr)
        return 2
    if vid:
        images["video"] = str(vid)
        print("video:", vid.name, flush=True)
    try:
        res = pipeline.run(str(out_dir), images, cb)
    except pipeline.PipelineError as e:
        print("durdu:", e.user_message, file=sys.stderr)
        return 1
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    print("süreler:", ", ".join(f"{k} {v:.2f}" for k, v in res["timings"].items()), "sn")
    print("hata (px):", rep["reproj_px"], f"| iç göz köşeleri {rep['intercanthal_mm']} mm")
    if rep.get("video"):
        v = rep["video"]
        sel = [s.get("label") or s.get("name") for s in v.get("selected", [])]
        if v.get("main"):
            print("videodan ana görüş:", ", ".join(f"{m['name']} #{m['frame']} ({m['yaw']}°)" for m in v["main"]))
        print("videodan kare:", ", ".join(sel) if sel else v.get("error", "yok"))
    for f in rep["fallbacks"]:
        print("yedek:", f["step"], "→", f["used"], "|", f.get("error", ""))
    print("yazıldı:", out_dir / "model.glb", out_dir / "tools.json", out_dir / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
