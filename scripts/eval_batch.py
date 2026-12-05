"""Toplu degerlendirme: bir kok klasordeki her kisi klasorunde pipeline'i calistirir, sonuc tablosu ve bindirme gorselleri.

Modeller bir kez yuklenir (sunucudaki gibi). Bir kisi patlarsa digerleri devam eder.

Kullanim:
  python scripts/eval_batch.py data/fei/sets                  # tum kisiler
  python scripts/eval_batch.py data/fei/sets --limit 5        # ilk 5
  python scripts/eval_batch.py data/test-biz --out out/eval/biz
Cikti (out/eval/<ad>/): results.csv, summary.txt, overlay/<kisi>.jpg (mesh fotograf ustunde), worst.jpg

'px@1600': goruntunun uzun kenari 1600 px olsaydi reprojection hatasi (farkli cozunurlukler karsilastirilabilsin).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIEWS = ("front", "right45", "left45", "right90", "left90")


def overlay(out_dir: Path, size: int = 260) -> np.ndarray | None:
    """Kisi basina tek satir: her goruste fotograf + projekte mesh (yuz sari, burun kirmizi), yuze kirpilmis."""
    import cv2

    from backend import texture
    from backend.uv import load_template
    fit = texture.load_fit(out_dir)
    v = fit["vertices"].astype(np.float64)
    _, f, masks = load_template()
    face = np.isin(f, masks["face"]).all(1)
    nose = np.isin(f, masks["nose"]).all(1)
    tiles = []
    for i, n in enumerate(fit["view_names"]):
        n = str(n)
        if n not in VIEWS:
            continue
        K, R, t = fit["K"][i], fit["R"][i], fit["t"][i]
        xc = v @ R.T + t
        px = (xc @ K.T)[:, :2] / xc[:, 2:3]
        img = cv2.cvtColor(fit["images"][i], cv2.COLOR_RGB2BGR).copy()
        s = max(1, round(max(img.shape[:2]) / 900))
        for sel, col in ((face & ~nose, (0, 220, 255)), (nose, (0, 0, 255))):
            e = np.concatenate([f[sel][:, [0, 1]], f[sel][:, [1, 2]], f[sel][:, [2, 0]]])
            e = np.unique(np.sort(e, 1), axis=0)
            for a, b in e:
                cv2.line(img, tuple(px[a].astype(int)), tuple(px[b].astype(int)), col, s, cv2.LINE_AA)
        fp = px[np.unique(f[face])]
        lo, hi = fp.min(0), fp.max(0)
        c, h = (lo + hi) / 2, 0.65 * (hi - lo).max()
        x0, y0 = np.maximum(0, (c - h).astype(int))
        x1, y1 = (c + h).astype(int)
        tile = cv2.resize(img[y0:y1, x0:x1], (size, size))
        cv2.putText(tile, n, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.putText(tile, n, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(tile)
    return np.concatenate(tiles, 1) if tiles else None


def evaluate(person: Path, out_dir: Path) -> dict:
    from backend import pipeline, tools
    from backend.preprocess import find_views
    row: dict = {"kisi": person.name}
    images = {k: str(p) for k, p in find_views(person).items()}
    row["gorus"] = len(images)
    t0 = time.perf_counter()
    try:
        pipeline.run(str(out_dir), images, lambda *a, **k: None)
    except pipeline.PipelineError as e:
        row.update(durum="durdu", hata=e.user_message, sure=round(time.perf_counter() - t0, 1))
        return row
    except Exception as e:                                                   # noqa: BLE001
        row.update(durum="COKTU", hata=f"{type(e).__name__}: {e}", sure=round(time.perf_counter() - t0, 1))
        traceback.print_exc()
        return row
    row["sure"] = round(time.perf_counter() - t0, 1)
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    row["durum"] = "yedek" if rep["fallbacks"] else "tamam"
    row["yedek"] = ";".join(str(f.get("step", f)) for f in rep["fallbacks"])
    row["uyari"] = len(rep["warnings"])
    for vw in rep["views"]:
        row[f"px@1600_{vw['name']}"] = round(vw["reproj_px"] * 1600 / max(vw["width"], vw["height"]), 2)
    acc = rep.get("accuracy", {})
    row["siluet_mm"] = acc.get("silhouette_err_mm")
    row["goz_mm"] = rep.get("intercanthal_mm")
    row["doku_gorulen"] = (rep.get("texture") or {}).get("seen")
    try:
        verts, _, _, _, tj = tools.load_output(str(out_dir))
        m = tools.compute_metrics(verts, tj["ref_vertex"])
        row.update({k: round(v, 3) for k, v in m.items()})
    except Exception as e:                                                   # noqa: BLE001
        row["olcum_hata"] = str(e)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import cv2

    from backend.imio import imwrite
    root = Path(a.root)
    out = Path(a.out) if a.out else ROOT / "out" / "eval" / root.parent.name
    people = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: (len(p.name), p.name))
    if a.limit:
        people = people[:a.limit]
    rows, strips = [], {}
    for i, person in enumerate(people, 1):
        od = out / "jobs" / person.name
        row = evaluate(person, od)
        rows.append(row)
        if row["durum"] in ("tamam", "yedek"):
            try:
                strip = overlay(od)
                if strip is not None:
                    imwrite(out / "overlay" / f"{person.name}.jpg", strip)
                    strips[person.name] = strip
            except Exception as e:                                           # noqa: BLE001
                print("  bindirme hatasi:", e)
        pxs = [v for k, v in row.items() if k.startswith("px@1600_")]
        print(f"[{i}/{len(people)}] {person.name}: {row['durum']} {row.get('sure')} sn"
              f"  px@1600 {' '.join(f'{x:.1f}' for x in pxs)}  {row.get('yedek', '') or row.get('hata', '')}", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    # ozet
    lines = [f"{len(rows)} kisi | tamam {sum(r['durum'] == 'tamam' for r in rows)}, yedek {sum(r['durum'] == 'yedek' for r in rows)},"
             f" durdu {sum(r['durum'] == 'durdu' for r in rows)}, COKTU {sum(r['durum'] == 'COKTU' for r in rows)}"]
    ok = [r for r in rows if r["durum"] in ("tamam", "yedek")]
    if ok:
        t = np.array([r["sure"] for r in ok])
        lines.append(f"sure sn: medyan {np.median(t):.1f}, en uzun {t.max():.1f}")
        for vw in VIEWS:
            x = np.array([r[f"px@1600_{vw}"] for r in ok if f"px@1600_{vw}" in r])
            if len(x):
                lines.append(f"px@1600 {vw:8s}: medyan {np.median(x):5.1f}  p90 {np.percentile(x, 90):5.1f}  en kotu {x.max():5.1f}")
        for k in ("siluet_mm", "goz_mm", "nasolabial_deg", "nasofrontal_deg", "alar_width_mm"):
            x = np.array([r[k] for r in ok if r.get(k) is not None], float)
            if len(x):
                lines.append(f"{k:16s}: medyan {np.median(x):6.2f}  min {x.min():6.2f}  max {x.max():6.2f}")
        score = {r["kisi"]: max(v for k, v in r.items() if k.startswith("px@1600_")) for r in ok}
        worst = sorted(score, key=score.get, reverse=True)[:8]
        lines.append("en kotu (en buyuk gorus hatasi): " + ", ".join(f"{k} ({score[k]:.1f})" for k in worst))
        sel = [strips[k] for k in worst if k in strips]
        if sel:
            wmax = max(s.shape[1] for s in sel)
            sel = [np.pad(s, ((0, 0), (0, wmax - s.shape[1]), (0, 0)), constant_values=255) for s in sel]
            imwrite(out / "worst.jpg", np.concatenate(sel, 0))
    for r in rows:
        if r["durum"] in ("durdu", "COKTU"):
            lines.append(f"{r['durum']}: {r['kisi']} -> {r.get('hata')}")
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("yazildi:", out)
    _ = cv2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
