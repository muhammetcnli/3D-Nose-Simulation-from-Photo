"""FEI Face Database -> pipeline girdi klasorleri (front / right45 / left45 / right90 / left90).

FEI: kisi basina 14 fotograf (<id>-01..14.jpg). 01 ve 10 profil, arasi ~20 derecelik adimlarla donus, 11 notr on,
12 gulumseyen on, 13-14 farkli isik. Secim protokole gore (bkz. select); her fotografin MediaPipe yaw'i da
yaw.json'a yazilir (preprocess.py ile ayni formul, right = +yaw).

Kullanim:
  python scripts/fei_prepare.py data/fei/part1 data/fei/sets
Cikti: data/fei/sets/<id>/{front,right45,left45,right90,left90}.jpg ve data/fei/sets/yaw.json

FEI lisansi: sadece arastirma, dagitilamaz. data/ git'e girmez.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure_yaw(landmarker, mp, path: Path) -> float | None:
    from backend.preprocess import load_image
    img, _ = load_image(path)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    if not res.face_landmarks:
        return None
    M = np.asarray(res.facial_transformation_matrixes[0], np.float64)
    R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
    return float(np.degrees(np.arctan2(R[2, 0], R[0, 0])))


def select(yaws: dict[int, float | None]) -> dict[str, int]:
    """Poz numarasi -> gorus adi.

    FEI protokolu: 01 -> 10 yaklasik 20 derecelik esit adimlarla profilden profile (+90, +70, +50, +30, +10, -10,
    -30, -50, -70, -90). MediaPipe yaw'i buyuk acilarda yaklasik yariya sikisir (profil ~50, 50 derece ~25 okunur),
    bu yuzden secim protokole gore yapilir: 45 -> 03 / 08, 90 -> 01 / 10, on -> 11. Olculen yaw sadece hangi ucun
    kisinin sagi oldugunu belirler (right = +yaw).
    """
    s3, s8 = yaws.get(3), yaws.get(8)
    right_first = True if s3 is None or s8 is None else s3 > s8
    r45, l45, r90, l90 = (3, 8, 1, 10) if right_first else (8, 3, 10, 1)
    return {"front": 11, "right45": r45, "left45": l45, "right90": r90, "left90": l90}


def main() -> int:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    from backend.preprocess import get_preprocessor
    pre = get_preprocessor()
    landmarker, mp = pre.landmarker, pre._mp
    # alt klasorler de taranir (Kaggle kopyalari part1..4'u ic ice klasorlerde verebiliyor)
    files = {p.stem.lower(): p for p in src.rglob("*.jpg") if p.stem.count("-") == 1 and p.stem.split("-")[0].isdigit()}
    ids = sorted({s.split("-")[0] for s in files}, key=int)
    if not ids:
        print(f"{src} altinda <id>-<poz>.jpg (ornek 1-01.jpg) bulunamadi: FEI 'original images' (14 poz) gerekli.")
        return 1
    summary = {}
    for sid in ids:
        if any(f"{sid}-{k:02d}" not in files for k in (1, 3, 8, 10, 11)):
            print(f"{sid:>4s}: eksik poz, atlandi", flush=True)
            continue
        yaws = {k: measure_yaw(landmarker, mp, files[f"{sid}-{k:02d}"]) if f"{sid}-{k:02d}" in files else None
                for k in range(1, 12)}
        pick = select(yaws)
        out = dst / sid
        out.mkdir(parents=True, exist_ok=True)
        for name, k in pick.items():
            shutil.copyfile(files[f"{sid}-{k:02d}"], out / f"{name}.jpg")
        summary[sid] = {"yaw": {k: (None if y is None else round(y, 1)) for k, y in yaws.items()},
                        "pick": pick}
        sel = "  ".join(f"{n} {k:02d}({'-' if yaws.get(k) is None else f'{yaws[k]:+.0f}'})" for n, k in pick.items())
        print(f"{sid:>4s}: {sel}", flush=True)
    (dst / "yaw.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    missing = [s for s, v in summary.items() if len(v["pick"]) < 3]
    print(f"{len(ids)} kisi, eksik zorunlu gorus: {missing or 'yok'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
