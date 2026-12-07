"""Common transforms for 12-band Sentinel-2 imagery.

These transforms are deliberately small wrappers over torch ops so they can
be composed in Hydra configs without depending on ``torchvision.transforms``
or ``kornia``. They run on CPU during dataloading (workers) and on GPU later
if the user moves them inside the model.

Two normalisation modes are supported:

- **per-channel z-score** (recommended): each band is normalised by its own
  mean/std computed on the BigEarthNet train split — see
  ``scripts/precompute_band_stats.py``.
- **scaled-to-unit** (fallback): divide raw DN values by a fixed scale
  (default 10000, which is the Sentinel-2 L2A reflectance scale).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


# BigEarthNet **v1** statistics (Sumbul et al. 2019). Every phase-1 result was
# produced with these, so they stay the default of ``NormalizeBands`` and the
# Sentinel-2-only config keeps using them — changing them would silently make the
# published numbers irreproducible. Phase 2 uses the measured reBEN constants
# below instead.
BIGEARTHNET_S2_MEAN: tuple[float, ...] = (
    340.76769064,   # B01
    429.9430203,    # B02
    614.21682446,   # B03
    590.23569706,   # B04
    950.68368468,   # B05
    1792.46290469,  # B06
    2075.46795189,  # B07
    2218.94553375,  # B08
    2266.46036911,  # B8A
    2246.0605464,   # B09
    1594.42694882,  # B11
    1009.32729131,  # B12
)
BIGEARTHNET_S2_STD: tuple[float, ...] = (
    554.81258967,   # B01
    572.41639287,   # B02
    582.87945694,   # B03
    675.88746967,   # B04
    729.89827633,   # B05
    1096.01480586,  # B06
    1273.45393088,  # B07
    1365.45589904,  # B08
    1356.13789355,  # B8A
    1302.3292881,   # B09
    1079.19066363,  # B11
    818.86747235,   # B12
)


# Sentinel-2 statistics MEASURED on reBEN itself — 20 000 random train patches,
# 288,000,000 pixels per channel.
# Source: ``_band_stats_bigearthnet_v2.json`` (scripts/precompute_band_stats.py).
#
# These are what the phase-2 multi-modal path uses. The BigEarthNet v1 constants
# above stay in place for the Sentinel-2-only path so published phase-1 numbers
# remain reproducible — the two differ by 1-5 % on the means, which is small but
# not nothing.
BIGEARTHNET_S2_MEAN_REBEN: tuple[float, ...] = (
    358.279323,    # B01
    436.087288,    # B02
    611.962734,    # B03
    586.370389,    # B04
    941.532732,    # B05
    1771.238286,   # B06
    2051.822914,   # B07
    2195.574398,   # B08
    2237.830944,   # B8A
    2243.876990,   # B09
    1570.926041,   # B11
    999.508889,    # B12
)
BIGEARTHNET_S2_STD_REBEN: tuple[float, ...] = (
    552.632587,    # B01
    592.556888,    # B02
    590.014353,    # B03
    673.639146,    # B04
    716.687851,    # B05
    1081.820580,   # B06
    1258.046828,   # B07
    1366.861859,   # B08
    1339.641628,   # B8A
    1293.750542,   # B09
    1061.362496,   # B11
    804.513331,    # B12
)


@dataclass
class NormalizeBands:
    """Z-score normalise a 12-band Sentinel-2 stack."""

    mean: Sequence[float] = BIGEARTHNET_S2_MEAN
    std: Sequence[float] = BIGEARTHNET_S2_STD

    def __post_init__(self) -> None:
        self._mean = torch.tensor(self.mean, dtype=torch.float32).view(1, -1, 1, 1)
        self._std = torch.tensor(self.std, dtype=torch.float32).view(1, -1, 1, 1)
        if self._mean.shape[1] != self._std.shape[1]:
            raise ValueError("mean and std must have the same length.")

    def __call__(self, image: Tensor) -> Tensor:
        if image.dim() == 3:
            return ((image - self._mean[0]) / self._std[0]).to(image.dtype)
        return ((image - self._mean) / self._std).to(image.dtype)


# Sentinel-1 statistics measured on 20 000 random train patches
# (287 998 878 pixels per channel) by ``scripts/precompute_band_stats.py``.
# Source: ``_band_stats_bigearthnet_v2_s1.json`` -> ``clipped["p0.5_p99.5"]``.
#
# ``configs/data/bigearthnet_v2_mm.yaml`` is the authoritative copy and carries
# the rationale; these mirror it so that a bare ``NormalizeS1()`` is still
# correct rather than merely plausible.
BIGEARTHNET_S1_MEAN: tuple[float, ...] = (-12.6300, -19.3371)  # VV, VH — dB, post-clip
BIGEARTHNET_S1_STD: tuple[float, ...] = (5.0556, 5.5409)

# 0.5/99.5 percentiles. Wider than the project plan's provisional bounds
# (VV [-25, 0], VH [-30, -5]), which measurement showed clip away open water:
# over 1 % of VV pixels fall below -29.5 dB.
BIGEARTHNET_S1_CLIP: tuple[tuple[float, float], ...] = (
    (-31.1523, -1.5820),
    (-35.0195, -8.4961),
)


@dataclass
class NormalizeS1:
    """Clip Sentinel-1 dB backscatter per channel, then z-score.

    reBEN stores Sentinel-1 as float32 sigma-nought **already in decibels**
    (measured range VV [−23.4, +0.5], VH [−28.2, −4.5]), so this transform
    deliberately has **no** ``10*log10`` step — applying one would take the log
    of a negative number. This is the whole of the "tiền xử lý dB" the plan
    calls for.

    Clipping runs before the z-score so corner-reflector outliers (ships, metal
    roofs, which reach well above 0 dB) cannot drag the statistics.

    Channel order is :data:`spectralclip.data.bigearthnet_v2.S1_BAND_ORDER`,
    i.e. (VV, VH).
    """

    mean: Sequence[float] = BIGEARTHNET_S1_MEAN
    std: Sequence[float] = BIGEARTHNET_S1_STD
    clip: Sequence[tuple[float, float]] = BIGEARTHNET_S1_CLIP

    def __post_init__(self) -> None:
        self._mean = torch.tensor(self.mean, dtype=torch.float32).view(1, -1, 1, 1)
        self._std = torch.tensor(self.std, dtype=torch.float32).view(1, -1, 1, 1)
        bounds = torch.tensor(self.clip, dtype=torch.float32)
        if bounds.dim() != 2 or bounds.shape[1] != 2:
            raise ValueError("clip must be a sequence of (low, high) pairs.")
        if not self._mean.shape[1] == self._std.shape[1] == bounds.shape[0]:
            raise ValueError("mean, std and clip must describe the same channel count.")
        if bool((bounds[:, 0] >= bounds[:, 1]).any()):
            raise ValueError("each clip pair must satisfy low < high.")
        self._lo = bounds[:, 0].view(1, -1, 1, 1)
        self._hi = bounds[:, 1].view(1, -1, 1, 1)

    def __call__(self, image: Tensor) -> Tensor:
        squeeze = image.dim() == 3
        lo, hi = (self._lo[0], self._hi[0]) if squeeze else (self._lo, self._hi)
        mean, std = (self._mean[0], self._std[0]) if squeeze else (self._mean, self._std)
        dev = image.device  # stats live on CPU; follow the input (GPU batches in block B)
        lo, hi, mean, std = lo.to(dev), hi.to(dev), mean.to(dev), std.to(dev)
        clipped = torch.minimum(torch.maximum(image, lo), hi)
        return ((clipped - mean) / std).to(image.dtype)


def scale_reflectance(image: Tensor, scale: float = 10000.0) -> Tensor:
    """Divide raw Sentinel-2 DN values by ``scale`` to get reflectance in [0, 1].

    Sentinel-2 L2A is stored as ``int16`` with a 10000 scale factor; some
    datasets convert beforehand and some don't.
    """
    return image.to(torch.float32) / scale


def split_resolution_streams(stack: Tensor) -> dict[str, Tensor]:
    """Split a 12-band stack into the three Sentinel-2 native resolution streams.

    Returns:
        Dict with keys ``"10m"``, ``"20m"``, ``"60m"`` pointing to tensors
        ``(B, 4, H, W)``, ``(B, 6, H, W)``, ``(B, 2, H, W)`` respectively.

    Note:
        At dataloading time BigEarthNet bands are already up-sampled to the
        smallest resolution (10m), so this function only re-groups them by
        their *native* resolution — the downstream module is free to
        downsample 20m/60m streams again if needed.
    """
    if stack.shape[-3] != 12:
        raise ValueError(f"Expected 12 bands, got {stack.shape[-3]}.")

    # Indices follow the canonical band order: B01, B02, B03, B04, B05, B06,
    # B07, B08, B8A, B09, B11, B12.
    idx_10m = [1, 2, 3, 7]            # B02, B03, B04, B08
    idx_20m = [4, 5, 6, 8, 10, 11]    # B05, B06, B07, B8A, B11, B12
    idx_60m = [0, 9]                  # B01, B09

    return {
        "10m": stack.index_select(-3, torch.tensor(idx_10m, device=stack.device)),
        "20m": stack.index_select(-3, torch.tensor(idx_20m, device=stack.device)),
        "60m": stack.index_select(-3, torch.tensor(idx_60m, device=stack.device)),
    }
