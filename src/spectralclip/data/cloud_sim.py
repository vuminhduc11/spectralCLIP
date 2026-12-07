"""Controlled cloud occlusion of Sentinel-2 patches (thesis 2.8; theory 1.5.5).

1. A fractal field f is a sum of gradient (Perlin) noise octaves, eq. (1.31),
   with lacunarity l and gain g = l**-H, H the Hurst exponent implied by the
   fractal dimension of cloud fields (D = 2 - H ≈ 1.35).
2. The threshold t is the (1 - c) quantile of f, eq. (1.32), so exactly a
   fraction c of the pixels is covered (defined as opacity > 0.5).
3. Opacity M = sigmoid((f - t) / w) feathers the edge; the patch becomes
   X' = (1 - M) * X + M * s_cloud, eq. (1.119), with s_cloud either a bright
   thick-cloud spectrum ("cloud_like") or the per-band train mean ("missing").

Masks are deterministic: the seed is derived from the patch id and c, so the
same patch always gets the same mask at the same level. Only Sentinel-2 is
modified; shadows are not modelled (stated limitation). Parameters:
configs/data/cloud_sim.yaml.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from spectralclip.data.transforms import BIGEARTHNET_S2_MEAN_REBEN

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "data" / "cloud_sim.yaml"
_GRID = 128  # noise is generated on 128 x 128 (divisible by every octave's cells) and cropped


def load_config(path: Path = CONFIG) -> dict:
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def seed_for(key: str, c: float) -> int:
    """Deterministic 32-bit seed from a patch id and a coverage level."""
    return int.from_bytes(hashlib.sha256(f"{key}|{c:.4f}".encode()).digest()[:4], "little")


def _perlin(cells: int, rng: np.random.Generator) -> np.ndarray:
    """2-D gradient noise on a _GRID x _GRID raster with `cells` lattice cells per side."""
    d = _GRID // cells
    angles = rng.uniform(0, 2 * np.pi, (cells + 1, cells + 1))
    grad = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    lin = (np.arange(_GRID) % d) / d
    fx, fy = np.meshgrid(lin, lin, indexing="ij")
    ix, iy = np.meshgrid(np.arange(_GRID) // d, np.arange(_GRID) // d, indexing="ij")

    def dot(ox, oy):
        g = grad[ix + ox, iy + oy]
        return g[..., 0] * (fx - ox) + g[..., 1] * (fy - oy)

    fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)  # noqa: E731
    u, v = fade(fx), fade(fy)
    top = dot(0, 0) * (1 - u) + dot(1, 0) * u
    bottom = dot(0, 1) * (1 - u) + dot(1, 1) * u
    return top * (1 - v) + bottom * v


def fractal_field(rng: np.random.Generator, size: int, noise: dict) -> np.ndarray:
    """Sum of octaves, eq. (1.31); standardised to zero mean, unit variance."""
    gain = noise["lacunarity"] ** -noise["hurst"]
    f = np.zeros((_GRID, _GRID))
    for k in range(noise["octaves"]):
        cells = int(noise["base_cells"] * noise["lacunarity"] ** k)
        f += gain ** k * _perlin(cells, rng)
    f = f[:size, :size]
    return (f - f.mean()) / f.std()


def opacity(c: float, key: str, cfg: dict, size: int = 120) -> np.ndarray:
    """Cloud opacity M in [0, 1], shape (size, size); fraction(M > 0.5) == c up to one pixel."""
    if c <= 0:
        return np.zeros((size, size), dtype=np.float32)
    if c >= 1:
        return np.ones((size, size), dtype=np.float32)
    f = fractal_field(np.random.default_rng(seed_for(key, c)), size, cfg["noise"])
    t = np.quantile(f, 1.0 - c)
    return (1.0 / (1.0 + np.exp(-(f - t) / cfg["noise"]["edge_width"]))).astype(np.float32)


def cloud_values(variant: str, shape: tuple[int, int], cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """s_cloud of eq. (1.119): (12, H, W) DN."""
    if variant == "cloud_like":
        base = np.asarray(cfg["cloud_like"]["dn"], dtype=np.float32)[:, None, None]
        return base + rng.normal(0, cfg["cloud_like"]["noise_std_dn"], (len(base), *shape)).astype(np.float32)
    if variant == "missing":
        return np.broadcast_to(np.asarray(BIGEARTHNET_S2_MEAN_REBEN, dtype=np.float32)[:, None, None],
                               (12, *shape)).copy()
    raise ValueError(f"variant must be 'cloud_like' or 'missing', got {variant!r}")


def occlude(s2: torch.Tensor, m: np.ndarray, variant: str, cfg: dict, rng: np.random.Generator) -> torch.Tensor:
    """Eq. (1.119) on a (12, H, W) DN tensor."""
    fill = torch.from_numpy(cloud_values(variant, s2.shape[1:], cfg, rng))
    mt = torch.from_numpy(m)
    return (1 - mt) * s2 + mt * fill


class CloudOcclusion:
    """Deterministic evaluation transform: fixed coverage c, mask seeded by the patch id."""

    def __init__(self, c: float, variant: str = "cloud_like", cfg: dict | None = None) -> None:
        self.c, self.variant, self.cfg = c, variant, cfg or load_config()

    def __call__(self, sample: dict) -> dict:
        key = sample["patch_id"]
        m = opacity(self.c, key, self.cfg, sample["s2"].shape[-1])
        rng = np.random.default_rng(seed_for(key + "|fill", self.c))
        sample["s2"] = occlude(sample["s2"], m, self.variant, self.cfg, rng)
        sample["cloud_cover"] = float((m > 0.5).mean())
        return sample


class RandomCloudAugment:
    """Training augmentation (2.6.4): with probability q, clouds at c ~ U(lo, hi). Not deterministic."""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg or load_config()
        self.aug = self.cfg["train_augmentation"]

    def __call__(self, sample: dict) -> dict:
        rng = np.random.default_rng()
        c = 0.0
        if rng.random() < self.aug["probability"]:
            c = float(rng.uniform(*self.aug["coverage"]))
            m = opacity(c, f"{sample['patch_id']}|{rng.integers(1 << 30)}", self.cfg, sample["s2"].shape[-1])
            sample["s2"] = occlude(sample["s2"], m, self.aug["variant"], self.cfg, rng)
        sample["cloud_cover"] = c
        return sample
