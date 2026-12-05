"""Sahte pipeline: Muhammet'in gerçek `backend.pipeline` modülü gelene kadar sunucuyu
ve ön yüzü uçtan uca denemek için. Gerçek modülle AYNI imzayı kullanır:

    run(job_dir: str, images: dict[str, str], progress_cb) -> dict
    progress_cb(step: str, progress: float, warning=None)

Model olarak sırasıyla `out/mock/` (Eren'in şablon başı) ya da `out/mock_c/`
(`python scripts/make_mock_head.py` çıktısı) kopyalanır.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = ["preprocess", "fit", "nose", "texture", "tools", "export"]
DELAY_S = float(os.environ.get("MOCK_DELAY", "1.5"))  # adım başına


def _source_dir() -> Path:
    for d in (ROOT / "out" / "mock", ROOT / "out" / "mock_c"):
        if (d / "model.glb").exists() and (d / "tools.json").exists():
            return d
    raise RuntimeError("Sahte model yok. Önce `python scripts/make_mock_head.py` çalıştırın.")


def _write_views(job_dir: Path, images: dict[str, str]) -> list[dict]:
    """Küçültülmüş görüş fotoğrafları (bindirme için). Kamera değerleri SAHTE."""
    views = []
    try:
        from PIL import Image, ImageOps
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
    except ImportError:
        return views
    (job_dir / "views").mkdir(exist_ok=True)
    for name, path in images.items():
        if name == "video":
            continue
        try:
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            im.thumbnail((1600, 1600))
            im.save(job_dir / "views" / f"{name}.jpg", quality=88)
            views.append({"name": name, "width": im.width, "height": im.height})
        except Exception:
            pass
    return views


def run(job_dir: str, images: dict[str, str], progress_cb) -> dict:
    job_dir = Path(job_dir)
    src = _source_dir()
    warnings = []
    for i, step in enumerate(STEPS):
        progress_cb(step, i / len(STEPS))
        if step == "preprocess":
            views = _write_views(job_dir, images)
            if "right90" not in images and "left90" not in images:
                w = {"view": "right90", "message": "Profil fotoğrafı yok; burun profili 45° fotoğraflardan tahmin edildi."}
                warnings.append(w)
                progress_cb(step, i / len(STEPS), w)
        time.sleep(DELAY_S)
    for name in ("model.glb", "tools.json"):
        shutil.copy(src / name, job_dir / name)
    report = {}
    if (src / "report.json").exists():
        report = json.loads((src / "report.json").read_text(encoding="utf-8"))
    if (src / "views").is_dir() and report.get("views"):
        # sentetik görüşler bilinen kameralarla çizildi: kanıt modu bunlarla test edilir
        (job_dir / "views").mkdir(exist_ok=True)
        for v in report["views"]:
            shutil.copy(src / "views" / f"{v['name']}.jpg", job_dir / "views" / f"{v['name']}.jpg")
    else:
        report.setdefault("views", views)
    report["mock"] = True
    report["source"] = src.name
    (job_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    progress_cb("export", 1.0)
    return {"warnings": warnings}
