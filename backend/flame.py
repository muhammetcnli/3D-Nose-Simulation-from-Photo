"""FLAME 2023 Open baş modeli: yükleme, şekil/ifade forward, maskeler, MediaPipe landmark embedding.

Koordinatlar (docs/ARCHITECTURE.md 3.1): metre, +Y yukarı, +Z ileri (yüzün baktığı yön),
+X kişinin solu. Orta hat x = 0. Mesh hep kanonik kalır; baş pozu kameralara yazılır.

Kullanım:
    from backend.flame import get_flame
    fl = get_flame()                       # bir kez yüklenir, sonra önbellekten
    v = fl.forward(beta, psi)              # torch (türevlenebilir) ya da numpy girdi
    lmk = fl.landmarks_3d(v)               # (..., 105, 3), sırası fl.lmk_mp_index ile aynı

Numpy kısımları torch olmadan da çalışır; torch yalnız torch girdisi verilince import edilir.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS = REPO_ROOT / "assets" / "flame"

N_VERTS = 5023
N_FACES = 9976
N_SHAPE = 100   # kullanılan şekil bileşeni (pkl'da 300 var)
N_EXPR = 50     # kullanılan ifade bileşeni (pkl'da 100 var)
SHAPE_OFFSET = 300  # shapedirs[..., :300] şekil, [..., 300:400] ifade

# MediaPipe FaceMesh'in burun noktaları. Embedding'de bulunanlar fit.py'de x3 ağırlık alır.
# Embedding'deki kesişim (13 nokta): 168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358.
# 1 (burun ucu) embedding'de yok; gerekirse nose.py'de ek nokta olarak bağlanır.
MP_NOSE = (1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 129, 131, 134, 168, 195, 197,
           220, 236, 237, 240, 241, 242, 248, 275, 278, 294, 326, 327, 344, 358, 360, 363,
           440, 456, 457, 460, 461, 462)


def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


class Flame:
    """FLAME şablonu ve ek veriler. Diziler numpy (float32 / int64) olarak tutulur."""

    def __init__(self, assets_dir: str | Path = ASSETS):
        assets_dir = Path(assets_dir)
        need = ["flame2023_Open.pkl", "FLAME_masks.pkl", "mediapipe_landmark_embedding.npz"]
        missing = [n for n in need if not (assets_dir / n).exists()]
        if missing:
            raise FileNotFoundError(
                f"{assets_dir} içinde eksik dosya: {missing}. FLAME sitesinden indirip buraya koyun "
                "(bkz. docs/roadmap/muhammet.md)."
            )

        with open(assets_dir / "flame2023_Open.pkl", "rb") as fh:
            m = pickle.load(fh, encoding="latin1")
        self.v_template = np.asarray(m["v_template"], dtype=np.float32)          # (5023, 3)
        self.faces = np.asarray(m["f"], dtype=np.int64)                          # (9976, 3)
        sd = np.asarray(m["shapedirs"], dtype=np.float32)                        # (5023, 3, 400)
        self.shapedirs = np.ascontiguousarray(sd[..., :N_SHAPE])                 # (5023, 3, 100)
        self.exprdirs = np.ascontiguousarray(sd[..., SHAPE_OFFSET:SHAPE_OFFSET + N_EXPR])
        assert self.v_template.shape == (N_VERTS, 3), self.v_template.shape
        assert self.faces.shape == (N_FACES, 3), self.faces.shape
        assert sd.shape == (N_VERTS, 3, 400), sd.shape

        with open(assets_dir / "FLAME_masks.pkl", "rb") as fh:
            masks = pickle.load(fh, encoding="latin1")
        # anahtarlar: nose, face, eye_region, lips, forehead, scalp, neck, boundary,
        # left/right_eyeball, left/right_ear, left/right_eye_region
        self.masks = {k: np.asarray(v, dtype=np.int64) for k, v in masks.items()}

        emb = np.load(assets_dir / "mediapipe_landmark_embedding.npz")
        self.lmk_face_idx = emb["lmk_face_idx"].astype(np.int64)                 # (105,)
        self.lmk_b_coords = emb["lmk_b_coords"].astype(np.float32)               # (105, 3)
        self.lmk_mp_index = emb["landmark_indices"].astype(np.int64)             # (105,) MediaPipe indeksi
        self.lmk_vert_idx = self.faces[self.lmk_face_idx]                         # (105, 3)
        self.lmk_is_nose = np.isin(self.lmk_mp_index, MP_NOSE)                    # (105,) bool

        for name, idx in self.masks.items():
            assert idx.max() < N_VERTS, name
        assert self.lmk_face_idx.max() < N_FACES

        self._torch_cache: dict = {}
        self._adj = None

    # ------------------------------------------------------------------ forward
    def forward(self, beta=None, psi=None):
        """v = v_template + S·β + E·ψ  (LBS yok, poz kameraya yazılır).

        beta: (..., ≤100), psi: (..., ≤50). None = sıfır. Kısa vektörler kalan bileşenleri 0 sayar.
        Torch girdisi verilirse sonuç torch ve türevlenebilir; aksi halde numpy.
        Dönüş: (..., 5023, 3)
        """
        ref = beta if beta is not None else psi
        if ref is not None and _is_torch(ref):
            return self._forward_torch(beta, psi)
        v = self.v_template.copy()
        if beta is not None:
            beta = np.asarray(beta, dtype=np.float32)
            v = v + np.einsum("vck,...k->...vc", self.shapedirs[..., : beta.shape[-1]], beta)
        if psi is not None:
            psi = np.asarray(psi, dtype=np.float32)
            v = v + np.einsum("vck,...k->...vc", self.exprdirs[..., : psi.shape[-1]], psi)
        return v

    def _t(self, name: str, device, dtype):
        import torch
        key = (name, str(device), dtype)
        if key not in self._torch_cache:
            arr = getattr(self, name)
            t = torch.as_tensor(arr, device=device)
            if t.is_floating_point():
                t = t.to(dtype)
            self._torch_cache[key] = t
        return self._torch_cache[key]

    def _forward_torch(self, beta, psi):
        import torch
        ref = beta if beta is not None else psi
        dev, dt = ref.device, ref.dtype
        v = self._t("v_template", dev, dt)
        if beta is not None:
            S = self._t("shapedirs", dev, dt)[..., : beta.shape[-1]]
            v = v + torch.einsum("vck,...k->...vc", S, beta)
        if psi is not None:
            E = self._t("exprdirs", dev, dt)[..., : psi.shape[-1]]
            v = v + torch.einsum("vck,...k->...vc", E, psi)
        return v

    # ---------------------------------------------------------------- landmarks
    def landmarks_3d(self, verts):
        """Embedding'deki 105 MediaPipe noktasının 3D konumu (barycentric).

        verts: (..., 5023, 3) numpy ya da torch. Dönüş: (..., 105, 3).
        Sıra self.lmk_mp_index ile aynıdır: lmk[i] <-> MediaPipe noktası lmk_mp_index[i].
        """
        if _is_torch(verts):
            idx = self._t("lmk_vert_idx", verts.device, None)
            b = self._t("lmk_b_coords", verts.device, verts.dtype)
        else:
            idx, b = self.lmk_vert_idx, self.lmk_b_coords
        tri = verts[..., idx, :]                          # (..., 105, 3 köşe, 3)
        return (tri * b[..., None]).sum(-2)

    # ------------------------------------------------------------------ maskeler
    def vertex_adjacency(self):
        """Vertex komşuluk matrisi (scipy.sparse csr, simetrik, 0/1)."""
        if self._adj is None:
            import scipy.sparse as sp
            f = self.faces
            i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
            j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
            a = sp.coo_matrix((np.ones_like(i, dtype=np.float32), (i, j)), shape=(N_VERTS, N_VERTS)).tocsr()
            a.data[:] = 1.0
            self._adj = a
        return self._adj

    def dilate(self, idx, rings: int = 1) -> np.ndarray:
        """Vertex kümesini mesh üzerinde `rings` halka genişletir."""
        sel = np.zeros(N_VERTS, dtype=bool)
        sel[np.asarray(idx)] = True
        adj = self.vertex_adjacency()
        for _ in range(rings):
            sel = sel | (adj @ sel.astype(np.float32) > 0)
        return np.flatnonzero(sel)

    def mask_boundary(self, idx) -> np.ndarray:
        """Kümenin dışındaki bir komşusu olan vertex'ler (nose.py'de δ → 0 için)."""
        idx = np.asarray(idx)
        inside = np.zeros(N_VERTS, dtype=bool)
        inside[idx] = True
        outside_nb = self.vertex_adjacency() @ (~inside).astype(np.float32)
        return idx[outside_nb[idx] > 0]


@lru_cache(maxsize=1)
def get_flame(assets_dir: str | None = None) -> Flame:
    """Süreç başına tek yükleme (sunucu açılışında bir kez)."""
    return Flame(assets_dir or ASSETS)


# --------------------------------------------------------------------- debug
def write_ply(path: str | Path, verts, faces, colors=None) -> None:
    """Basit ikili PLY (vertex rengi destekli). MeshLab / Windows 3D Görüntüleyici açar."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(verts)}",
              "property float x", "property float y", "property float z"]
    vdt = [("p", "<f4", 3)]
    if colors is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
        vdt.append(("c", "u1", 3))
    header += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    v = np.empty(len(verts), dtype=vdt)
    v["p"] = verts
    if colors is not None:
        v["c"] = np.asarray(colors, dtype=np.uint8)
    fdata = np.empty(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
    fdata["n"] = 3
    fdata["i"] = faces
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(v.tobytes())
        fh.write(fdata.tobytes())


def debug_random_ply(out_path: str | Path = REPO_ROOT / "out" / "debug" / "flame_random.ply",
                     seed: int = 0, sigma: float = 1.5) -> Path:
    """Bitti kontrolü (roadmap M0): rastgele β ile baş, burun vertex'leri kırmızı."""
    fl = get_flame()
    rng = np.random.default_rng(seed)
    v = fl.forward(rng.normal(0, sigma, N_SHAPE).astype(np.float32))
    col = np.full((N_VERTS, 3), 200, dtype=np.uint8)
    col[fl.masks["nose"]] = (220, 30, 30)
    col[fl.lmk_vert_idx.ravel()] = (30, 30, 220)   # landmark üçgenleri mavi
    write_ply(out_path, v, fl.faces, col)
    return Path(out_path)


if __name__ == "__main__":
    fl = get_flame()
    print("v_template", fl.v_template.shape, "faces", fl.faces.shape)
    print("maskeler:", {k: len(v) for k, v in fl.masks.items()})
    print("embedding:", len(fl.lmk_mp_index), "nokta; burun:", fl.lmk_mp_index[fl.lmk_is_nose].tolist())
    print("yazıldı:", debug_random_ply())
