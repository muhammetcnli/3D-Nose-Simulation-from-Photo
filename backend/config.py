"""Ortak yollar ve sabitler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets" / "flame"
OUT = ROOT / "out"
DEBUG = OUT / "debug"

FLAME_PKL = ASSETS / "flame2023_Open.pkl"
FLAME_MASKS = ASSETS / "FLAME_masks.pkl"
LMK_EMBEDDING = ASSETS / "mediapipe_landmark_embedding.npz"
UV_NPZ = ASSETS / "uv.npz"

TEX_SIZE = 2048          # pisirme dokusu kenari (px): agirliklar, dolgu, kulak / boyun, burun deligi bu boyutta
TEX_DETAIL_SIZE = 4096   # GLB dokusu: 2048'e tam cozunurluklu fotograflardan ince ayrinti eklenir (0 = kapali)
FULL_RES_JPEG_Q = 95     # views/<ad>_full.jpg (dokunun renk kaynagi) JPEG kalitesi
UV_PADDING = 4           # 2048'de UV adalari arasi bosluk (px); TEX_SIZE ile olceklenir

# Standart gorunumler (ARCHITECTURE.md 3.7)
HEAD_CENTER = (0.0, 0.02, 0.03)
VIEW_DIST = 0.45
VIEW_FOV_DEG = 30.0
