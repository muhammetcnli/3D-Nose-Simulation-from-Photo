"""Unicode yol guvenli goruntu okuma / yazma.

Windows'ta cv2.imread / cv2.imwrite Turkce karakterli yollarda (ornegin 'Masaustu' yerine 'Masaüstü')
HATA VERMEDEN basarisiz olur. Projede her zaman bu fonksiyonlari kullanin.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """BGR (ya da flags'e gore) goruntu. Okunamazsa FileNotFoundError."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"goruntu okunamadi: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray, params: list[int] | None = None) -> None:
    """Uzantiya gore kodlar (BGR bekler), klasoru gerekirse olusturur. params: cv2.imencode secenekleri."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img, params or [])
    if not ok:
        raise IOError(f"goruntu kodlanamadi: {path}")
    buf.tofile(str(path))
