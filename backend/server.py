"""HTTP sunucusu (rol C). Sözleşme: docs/ARCHITECTURE.md bölüm 3.6.

Çalıştırma (repo kökünden):
    uvicorn backend.server:app --host 0.0.0.0 --port 8000

Ortam değişkenleri:
    NOSE_MOCK=1   gerçek pipeline yerine sahte işi kullan (backend/mock_pipeline.py)
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import re
import shutil
import socket
import tempfile
import threading
import asyncio
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "out" / "jobs"
DIST_DIR = ROOT / "frontend" / "dist"

REQUIRED = ("front", "right45", "left45")
OPTIONAL = ("right90", "left90", "alt", "video")
# Yükleme türü (form alanı "mode"): fotoğraf (üç zorunlu + isteğe bağlı profil / alttan) ya da yalnız video.
# İki iş ayrı: fotoğraf modunda video, video modunda fotoğraflar alınmaz. "mode" yoksa eski davranış: fotoğraflar
# zorunlu, video ek (ön fotoğraf yok ve video varsa video modu).
MODE_FIELDS = {"photo": (REQUIRED, ("right90", "left90", "alt")), "video": (("video",), ())}
FIELD_LABELS = {
    "front": "Ön", "right45": "Sağ 45°", "left45": "Sol 45°",
    "right90": "Sağ 90°", "left90": "Sol 90°", "alt": "Alttan", "video": "Video",
}
MAX_PHOTO_MB = 60
MAX_VIDEO_MB = 200
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm"}
NAME_RE = re.compile(r"^[a-z0-9_]{1,40}$")

app = FastAPI(title="3D Burun Simülasyonu")

# --------------------------------------------------------------------------- pipeline


# Gerçek pipeline'ın ihtiyaç duyduğu dosyalar. Biri eksikse her iş hata verir: sahte pipeline'a düşülür.
REQUIRED_ASSETS = {
    "flame2023_Open.pkl": "FLAME sitesinden (repoda var)",
    "FLAME_masks.pkl": "FLAME sitesinden (repoda var)",
    "mediapipe_landmark_embedding.npz": "FLAME sitesinden (repoda var)",
    "face_landmarker.task": "requirements.txt'deki indirme komutu",
    "selfie_multiclass_256x256.tflite": "requirements.txt'deki indirme komutu",
    "nose_refs.json": "python -m backend.tools --refs",
    "uv.npz": "python -m backend.uv",
}


class _State:
    pipeline = None          # .run(job_dir, images, progress_cb) -> dict
    pipeline_name = ""
    missing_assets: list = []
    warm = "idle"            # idle | running | ready | failed | skipped
    warm_s = None
    photo_warp = None        # .warp(job_dir, view, values) -> np.ndarray (BGR)


def _load_pipeline() -> None:
    use_mock = os.environ.get("NOSE_MOCK", "") == "1"
    assets = ROOT / "assets" / "flame"
    _State.missing_assets = [n for n in REQUIRED_ASSETS if not (assets / n).exists()]
    if not use_mock and _State.missing_assets:
        for n in _State.missing_assets:
            log.warning("Eksik: assets/flame/%s  →  %s", n, REQUIRED_ASSETS[n])
        log.warning("Model dosyaları eksik; SAHTE pipeline kullanılacak.")
        use_mock = True
    if not use_mock:
        try:
            mod = importlib.import_module("backend.pipeline")
            if hasattr(mod, "load_models"):
                t0 = time.perf_counter()
                mod.load_models()
                log.info("Modeller yüklendi (%.1f sn)", time.perf_counter() - t0)
            _State.pipeline, _State.pipeline_name = mod, "backend.pipeline"
        except Exception:
            log.warning("backend.pipeline yüklenemedi, sahte pipeline kullanılacak:\n%s", traceback.format_exc())
            use_mock = True
    if use_mock:
        from backend import mock_pipeline
        _State.pipeline, _State.pipeline_name = mock_pipeline, "backend.mock_pipeline"
    try:
        _State.photo_warp = importlib.import_module("backend.photo_warp")
    except Exception:
        _State.photo_warp = None
    log.info("Pipeline: %s", _State.pipeline_name)


@app.on_event("startup")
def _startup() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    _load_pipeline()
    _schedule_warmup()


# --------------------------------------------------------------------------- ısınma
# İlk iş; MediaPipe, FLAME, UV ve CUDA'yı soğuk yükler, PyTorch çekirdeklerini ilk kez derler.
# Test üretiminde Kişi 1 ilk iş olacağı için açılışta takım fotoğraflarıyla tam bir iş çalıştırılır.
# Aynı tek iş parçacıklı kuyrukta çalışır: ısınma sürerken gelen iş sırada bekler (arayüz bunu gösterir).
WARMUP_KEYS = ("front", "right45", "left45")


def _warmup_images() -> dict[str, str] | None:
    env = os.environ.get("NOSE_WARMUP", "")
    if env == "0":
        return None
    d = Path(env) if env else ROOT / "data" / "test-biz" / "salih"
    if not d.is_absolute():
        d = ROOT / d
    imgs = {}
    for k in WARMUP_KEYS:
        hit = next((p for p in sorted(d.glob(f"{k}.*")) if p.suffix.lower() in PHOTO_EXT), None)
        if hit is None:
            return None
        imgs[k] = str(hit)
    return imgs


def _run_warmup(images: dict[str, str]) -> None:
    _State.warm = "running"
    t0 = time.perf_counter()
    try:
        _State.pipeline.run(str(ROOT / "out" / "warmup"), images, lambda *a, **k: None)
        _State.warm, _State.warm_s = "ready", time.perf_counter() - t0
        log.info("Isınma tamam (%.1f sn): ilk iş artık sıcak başlar.", _State.warm_s)
    except Exception:
        _State.warm, _State.warm_s = "failed", time.perf_counter() - t0
        log.warning("Isınma başarısız (sunucu yine çalışır, ilk iş yavaş olabilir):\n%s", traceback.format_exc())


def _schedule_warmup() -> None:
    if _State.pipeline_name.endswith("mock_pipeline"):
        _State.warm = "skipped"
        return
    images = _warmup_images()
    if images is None:
        _State.warm = "skipped"
        log.info("Isınma atlandı (NOSE_WARMUP=0 ya da data/test-biz/salih eksik).")
        return
    _executor.submit(_run_warmup, images)


# --------------------------------------------------------------------------- işler

_executor = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


def _job_public(job: dict) -> dict:
    elapsed = job["elapsed_s"]
    if job["status"] == "running" and job["started_at"]:
        elapsed = time.perf_counter() - job["started_at"]
    return {
        "job_id": job["id"],
        "status": job["status"],
        "step": job["step"],
        "progress": round(job["progress"], 3),
        "elapsed_s": round(elapsed, 2),
        "timings": {k: round(v, 2) for k, v in job["timings"].items()},
        "warnings": job["warnings"],
        "error": job["error"],
        "pipeline": job["pipeline"],
    }


def _run_job(job_id: str, upload_dir: str, images: dict[str, str]) -> None:
    job = _jobs[job_id]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    step_started = {"name": None, "t": 0.0}

    def progress_cb(step: str, progress: float, warning: str | dict | None = None) -> None:
        now = time.perf_counter()
        with _lock:
            if step != step_started["name"]:
                if step_started["name"] is not None:
                    job["timings"][step_started["name"]] = now - step_started["t"]
                step_started.update(name=step, t=now)
            job["step"] = step
            job["progress"] = max(0.0, min(1.0, float(progress)))
            if warning:
                job["warnings"].append(warning)

    with _lock:
        job["status"] = "running"
        job["started_at"] = time.perf_counter()
    try:
        result = _State.pipeline.run(str(job_dir), images, progress_cb) or {}
        for w in result.get("warnings", []) if isinstance(result, dict) else []:
            if w not in job["warnings"]:
                job["warnings"].append(w)
        report = job_dir / "report.json"
        if report.exists():
            try:
                for w in json.loads(report.read_text(encoding="utf-8")).get("warnings", []):
                    if w not in job["warnings"]:
                        job["warnings"].append(w)
            except Exception:
                pass
        missing = [n for n in ("model.glb", "tools.json") if not (job_dir / n).exists()]
        if missing:
            raise RuntimeError("Pipeline çıktı üretmedi: " + ", ".join(missing))
        status, error = "done", None
    except Exception as e:  # kullanıcıya kısa mesaj, loga ayrıntı
        log.error("İş %s başarısız:\n%s", job_id, traceback.format_exc())
        status = "failed"
        error = getattr(e, "user_message", None) or f"Model üretilemedi: {e}"
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)  # yüklenen fotoğraflar diskte kalmaz

    now = time.perf_counter()
    with _lock:
        if step_started["name"] is not None:
            job["timings"][step_started["name"]] = now - step_started["t"]
        job["elapsed_s"] = now - job["started_at"]
        job["status"], job["error"] = status, error
        job["progress"] = 1.0 if status == "done" else job["progress"]
        job["step"] = "done" if status == "done" else job["step"]
    log.info("İş %s: %s (%.1f sn)", job_id, status, job["elapsed_s"])


def _get_job(job_id: str) -> dict:
    job = _jobs.get(job_id)
    if job is None:
        # sunucu yeniden başlatıldıysa diskteki biten işi yine de sun
        if NAME_RE.match(job_id) and (JOBS_DIR / job_id / "model.glb").exists():
            return {"id": job_id, "status": "done"}
        raise HTTPException(404, "İş bulunamadı.")
    return job


def _job_file(job_id: str, name: str) -> Path:
    job = _get_job(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "Model henüz hazır değil.")
    path = JOBS_DIR / job_id / name
    if not path.exists():
        raise HTTPException(404, f"{name} bulunamadı.")
    return path


# --------------------------------------------------------------------------- uç noktalar


@app.post("/api/jobs")
async def create_job(request: Request):
    form = await request.form()
    errors: dict[str, str] = {}
    files: dict[str, UploadFile] = {}
    has = lambda n: not (form.get(n) is None or isinstance(form.get(n), str) or not form.get(n).filename)
    mode = str(form.get("mode") or "")
    if mode in MODE_FIELDS:
        required, optional = MODE_FIELDS[mode]
    elif has("video") and not has("front"):
        mode, (required, optional) = "video", MODE_FIELDS["video"]
    else:
        mode, required, optional = "photo", REQUIRED, OPTIONAL
    for name in required + optional:
        f = form.get(name)
        if not has(name):
            if name in required:
                errors[name] = "Video eksik." if name == "video" else f"{FIELD_LABELS[name]} fotoğrafı eksik."
            continue
        ext = Path(f.filename).suffix.lower()
        allowed = VIDEO_EXT if name == "video" else PHOTO_EXT
        if ext not in allowed:
            errors[name] = f"{FIELD_LABELS[name]}: desteklenmeyen dosya türü ({ext or 'uzantısız'})."
            continue
        files[name] = f
    if errors:
        return JSONResponse({"detail": "Eksik ya da uygunsuz dosya var.", "errors": errors}, status_code=400)

    upload_dir = tempfile.mkdtemp(prefix="nose_upload_")
    images: dict[str, str] = {}
    try:
        for name, f in files.items():
            limit = (MAX_VIDEO_MB if name == "video" else MAX_PHOTO_MB) * 1024 * 1024
            dest = Path(upload_dir) / f"{name}{Path(f.filename).suffix.lower()}"
            size = 0
            with open(dest, "wb") as out:
                while chunk := await f.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(name)
                    out.write(chunk)
            if size == 0:
                errors[name] = f"{FIELD_LABELS[name]}: dosya boş."
            images[name] = str(dest)
    except ValueError as e:
        name = str(e)
        limit = MAX_VIDEO_MB if name == "video" else MAX_PHOTO_MB
        errors[name] = f"{FIELD_LABELS[name]}: dosya {limit} MB sınırını aşıyor."
    if errors:
        shutil.rmtree(upload_dir, ignore_errors=True)
        return JSONResponse({"detail": "Eksik ya da uygunsuz dosya var.", "errors": errors}, status_code=400)

    job_id = uuid.uuid4().hex[:10]
    with _lock:
        _jobs[job_id] = {
            "id": job_id, "status": "queued", "step": "queued", "progress": 0.0,
            "started_at": None, "elapsed_s": 0.0, "timings": {}, "warnings": [],
            "error": None, "pipeline": _State.pipeline_name, "created_at": time.time(),
        }
    log.info("İş %s kuyrukta (%s: %s)", job_id, mode, ", ".join(sorted(images)))
    _executor.submit(_run_job, job_id, upload_dir, images)
    return {"job_id": job_id}


def _check_photo(slot: str, path: str) -> dict:
    """Yükleme ekranı için tek fotoğraf ön kontrolü: pipeline'ın kendi ön işlemesi (aynı uyarılar) + yön kontrolü."""
    from backend import preprocess as pp
    vd = pp.get_preprocessor().process_view(slot, path)
    rej = pp.reject_reason(vd)
    is90 = slot.endswith("90")
    face = vd.lmk_ok or (is90 and vd.profile is not None)
    warnings = list(vd.warnings)
    checks = [{"id": "face", "ok": bool(face), "label": "Yüz bulundu" if face else "Yüz bulunamadı"}]
    if face and vd.yaw is not None and not is90 and slot != "alt":
        a = abs(vd.yaw)
        if slot == "front":
            ok = a <= pp.REJECT_FRONT_YAW
        else:
            sign = 1.0 if slot == "right45" else -1.0
            ok = pp.YAW_MIN_45 <= a <= pp.YAW_MAX_45 and vd.yaw * sign > 0
            if vd.yaw * sign < -pp.YAW_MIN_45:
                warnings.append(f"{FIELD_LABELS[slot]}: baş ters yöne dönük görünüyor (diğer çapraz fotoğraf olabilir).")
        checks.append({"id": "angle", "ok": bool(ok), "label": f"Açı ~{a:.0f}°"})
    if is90 and vd.profile is not None and vd.face_mask is not None and vd.head_mask is not None:
        left = pp.Preprocessor._facing_left(slot, vd.face_mask, vd.head_mask)
        ok = left == (slot == "right90")
        checks.append({"id": "angle", "ok": ok, "label": "Profil" if ok else "Ters profil"})
        if not ok:
            warnings.append(f"{FIELD_LABELS[slot]}: yüz beklenenin tersi yöne bakıyor (diğer profil olabilir).")
    if vd.sharpness is not None:
        ok = vd.sharpness >= pp.SHARPNESS_MIN
        checks.append({"id": "sharp", "ok": ok, "label": "Net" if ok else "Bulanık"})
    if vd.face_frac is not None and vd.face_frac < pp.FACE_MIN_FRAC:
        checks.append({"id": "size", "ok": False, "label": "Yüz küçük"})
    if rej is not None:                      # reddedilen fotoğrafın uyarıları gösterilmez: neden tek başına yeter
        warnings = []
    return {"available": True, "slot": slot, "checks": checks, "warnings": warnings,
            # reject: bu alana ait değil (yüz / kişi yok, açı açıkça başka alanın); arayüz dosyayı kabul etmez.
            # suggest: ait göründüğü alan (arayüz boşsa oraya taşır)
            "reject": None if rej is None else rej[0], "suggest": None if rej is None else rej[1],
            "yaw": None if vd.yaw is None else round(float(vd.yaw), 1),
            "sharpness": None if vd.sharpness is None else round(float(vd.sharpness), 1)}


@app.post("/api/check_photo")
async def check_photo(request: Request):
    """Fotoğraf seçilince çağrılır (iş başlamadan): yüz, açı, netlik. Gerçek pipeline yoksa {available: false}."""
    form = await request.form()
    slot, f = str(form.get("slot") or ""), form.get("file")
    if slot not in REQUIRED + OPTIONAL or slot == "video" or f is None or isinstance(f, str):
        raise HTTPException(400, "Geçersiz istek.")
    ext = Path(f.filename or "").suffix.lower()
    if ext not in PHOTO_EXT:
        raise HTTPException(400, "Desteklenmeyen dosya türü.")
    if "mock" in (_State.pipeline_name or "") or _State.missing_assets:
        return {"available": False}
    data = await f.read(MAX_PHOTO_MB * 1024 * 1024 + 1)
    if len(data) > MAX_PHOTO_MB * 1024 * 1024:
        raise HTTPException(400, f"Dosya {MAX_PHOTO_MB} MB sınırını aşıyor.")
    tmp = Path(tempfile.mkdtemp(prefix="nose_check_"))
    try:
        path = tmp / f"{slot}{ext}"
        path.write_bytes(data)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_executor, _check_photo, slot, str(path))   # MediaPipe tek iş parçacığında
    except Exception:                                                                 # kontrol yüklemeyi asla engellemez
        log.warning("Fotoğraf kontrolü başarısız:\n%s", traceback.format_exc())
        return {"available": False}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/api/jobs/latest")
def latest_job(since: float = 0.0):
    """En son oluşturulan iş (telefondan başlatılan işi bilgisayar ekranı bununla yakalar).

    since: istemcinin bildiği son zaman (time.time()); daha yeni iş yoksa job_id null döner.
    """
    with _lock:
        jobs = [j for j in _jobs.values() if j.get("created_at", 0) > since]
        if not jobs:
            return {"job_id": None, "server_time": time.time()}
        j = max(jobs, key=lambda x: x["created_at"])
        return {"job_id": j["id"], "created_at": j["created_at"], "status": j["status"], "server_time": time.time()}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = _get_job(job_id)
    if "step" not in job:  # diskten sunulan eski iş
        return {"job_id": job_id, "status": "done", "step": "done", "progress": 1.0,
                "elapsed_s": 0, "timings": {}, "warnings": [], "error": None, "pipeline": "disk"}
    with _lock:
        return _job_public(job)


NO_CACHE = {"Cache-Control": "no-store"}


@app.get("/api/jobs/{job_id}/model.glb")
def job_model(job_id: str):
    return FileResponse(_job_file(job_id, "model.glb"), media_type="model/gltf-binary",
                        filename=f"model_{job_id}.glb", headers=NO_CACHE)


@app.get("/api/jobs/{job_id}/tools.json")
def job_tools(job_id: str):
    return FileResponse(_job_file(job_id, "tools.json"), media_type="application/json", headers=NO_CACHE)


@app.get("/api/jobs/{job_id}/report.json")
def job_report(job_id: str):
    return FileResponse(_job_file(job_id, "report.json"), media_type="application/json", headers=NO_CACHE)


@app.get("/api/jobs/{job_id}/views/{name}.jpg")
def job_view(job_id: str, name: str):
    if not NAME_RE.match(name):
        raise HTTPException(400, "Geçersiz görüş adı.")
    # sözleşme .jpg diyor; preprocess.save_views şu an .png yazıyor: ikisini de sun
    job_dir = JOBS_DIR / job_id
    for ext, mt in ((".jpg", "image/jpeg"), (".png", "image/png")):
        if (job_dir / "views" / f"{name}{ext}").exists():
            return FileResponse(_job_file(job_id, f"views/{name}{ext}"), media_type=mt, headers=NO_CACHE)
    raise HTTPException(404, f"{name} görüşü bulunamadı.")


@app.post("/api/jobs/{job_id}/photo_after")
async def photo_after(job_id: str, request: Request):
    _job_file(job_id, "model.glb")
    if _State.photo_warp is None:
        raise HTTPException(501, "Fotoğrafta sonrası henüz hazır değil.")
    body = await request.json()
    view, values = body.get("view", ""), body.get("values", {})
    if not NAME_RE.match(view or ""):
        raise HTTPException(400, "Geçersiz görüş adı.")
    import cv2  # sadece bu uçta gerekli
    try:
        img = _State.photo_warp.warp(str(JOBS_DIR / job_id), view, values)
    except ValueError as e:  # görüş / kamera / fotoğraf yok: kullanıcıya okunur mesaj
        raise HTTPException(400, str(e))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(500, "Görüntü kodlanamadı.")
    return Response(buf.tobytes(), media_type="image/jpeg", headers=NO_CACHE)


@app.get("/api/lan_url")
def lan_url(request: Request):
    ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # UDP: paket gönderilmez, sadece çıkış arayüzü seçilir
        ip = s.getsockname()[0]
        s.close()
    except OSError:
        pass
    port = request.url.port or 8000
    return {"url": f"http://{ip}:{port}/"}


@app.get("/api/health")
def health():
    return {"ok": True, "pipeline": _State.pipeline_name, "mock": _State.pipeline_name.endswith("mock_pipeline"),
            "photo_warp": _State.photo_warp is not None, "missing_assets": _State.missing_assets,
            "warm": _State.warm, "warm_s": None if _State.warm_s is None else round(_State.warm_s, 1)}


# Derlenmiş ön yüz (npm run build) aynı porttan sunulur. API rotalarından SONRA bağlanmalı.
# check_dir=False: dist sunucu açıldıktan sonra derlense de yeniden başlatmadan sunulur.
app.mount("/", StaticFiles(directory=DIST_DIR, html=True, check_dir=False), name="frontend")
