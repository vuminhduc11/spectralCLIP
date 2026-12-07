"""Spectral indices computed from Sentinel-2 surface-reflectance bands.

All functions accept either ``torch.Tensor`` or ``numpy.ndarray`` and return the
same type. Inputs are expected to be reflectance values (no specific scaling
required as long as ratios are preserved); a small ``eps`` guards against
division by zero in regions of low reflectance.

Sentinel-2 band reference (BigEarthNet v2.0 keeps 12 of the 13 bands, dropping
B10 which is only used for cirrus correction):

============ ============= ============ =============================================
Band         Wavelength    Resolution   Description
============ ============= ============ =============================================
B01          ~443 nm       60 m         Coastal aerosol
B02          ~490 nm       10 m         Blue
B03          ~560 nm       10 m         Green
B04          ~665 nm       10 m         Red
B05          ~705 nm       20 m         Red Edge 1
B06          ~740 nm       20 m         Red Edge 2
B07          ~783 nm       20 m         Red Edge 3
B08          ~842 nm       10 m         NIR (broad)
B8A          ~865 nm       20 m         NIR (narrow)
B09          ~945 nm       60 m         Water vapour
B11          ~1610 nm      20 m         SWIR 1
B12          ~2190 nm      20 m         SWIR 2
============ ============= ============ =============================================
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch

ArrayLike = Union[torch.Tensor, np.ndarray]

EPS = 1e-6


def _safe_divide(num: ArrayLike, den: ArrayLike, eps: float = EPS) -> ArrayLike:
    if isinstance(num, torch.Tensor):
        return num / (den + eps)
    return num / (den + eps)


def ndvi(nir: ArrayLike, red: ArrayLike, eps: float = EPS) -> ArrayLike:
    """Normalised Difference Vegetation Index = (NIR - Red) / (NIR + Red)."""
    return _safe_divide(nir - red, nir + red, eps)


def ndwi(green: ArrayLike, nir: ArrayLike, eps: float = EPS) -> ArrayLike:
    """McFeeters Normalised Difference Water Index = (Green - NIR) / (Green + NIR).

    Positive for water; negative for vegetation and built-up.
    """
    return _safe_divide(green - nir, green + nir, eps)


def ndbi(swir1: ArrayLike, nir: ArrayLike, eps: float = EPS) -> ArrayLike:
    """Normalised Difference Built-up Index = (SWIR1 - NIR) / (SWIR1 + NIR).

    Sensitive to impervious surfaces / built-up cover.
    """
    return _safe_divide(swir1 - nir, swir1 + nir, eps)


def ndmi(nir: ArrayLike, swir1: ArrayLike, eps: float = EPS) -> ArrayLike:
    """Normalised Difference Moisture Index = (NIR - SWIR1) / (NIR + SWIR1).

    Tracks canopy water content (Gao 1996).
    """
    return _safe_divide(nir - swir1, nir + swir1, eps)


def savi(nir: ArrayLike, red: ArrayLike, soil_factor: float = 0.5, eps: float = EPS) -> ArrayLike:
    """Soil-Adjusted Vegetation Index (Huete 1988).

    SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L)
    L=0.5 is the standard moderate-vegetation soil-brightness correction factor.
    """
    return _safe_divide(nir - red, nir + red + soil_factor, eps) * (1.0 + soil_factor)


def evi(
    nir: ArrayLike,
    red: ArrayLike,
    blue: ArrayLike,
    gain: float = 2.5,
    c1: float = 6.0,
    c2: float = 7.5,
    l: float = 1.0,
    eps: float = EPS,
) -> ArrayLike:
    """Enhanced Vegetation Index (Huete et al. 2002).

    EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)
    """
    return gain * _safe_divide(nir - red, nir + c1 * red - c2 * blue + l, eps)


def bsi(swir1: ArrayLike, red: ArrayLike, nir: ArrayLike, blue: ArrayLike, eps: float = EPS) -> ArrayLike:
    """Bare Soil Index (Rikimaru 2002).

    BSI = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))
    """
    plus = swir1 + red
    minus = nir + blue
    return _safe_divide(plus - minus, plus + minus, eps)


# Band-index conventions for the 12-band BigEarthNet/Sentinel-2 stack used by
# this project. The order matches torchgeo's BigEarthNet loader after we drop
# B10 (cirrus): [B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12].
BAND_INDEX = {
    "B01": 0,
    "B02": 1,
    "B03": 2,
    "B04": 3,
    "B05": 4,
    "B06": 5,
    "B07": 6,
    "B08": 7,
    "B8A": 8,
    "B09": 9,
    "B11": 10,
    "B12": 11,
}

# Convenience aliases for common spectral roles.
BLUE = BAND_INDEX["B02"]
GREEN = BAND_INDEX["B03"]
RED = BAND_INDEX["B04"]
NIR = BAND_INDEX["B08"]
NIR_NARROW = BAND_INDEX["B8A"]
SWIR1 = BAND_INDEX["B11"]
SWIR2 = BAND_INDEX["B12"]


def spectral_indices(stack: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Compute a stack of common spectral indices from a 12-band Sentinel-2 image.

    Args:
        stack: tensor of shape ``(..., 12, H, W)`` with the canonical
            BigEarthNet band order (B01, B02, B03, B04, B05, B06, B07, B08,
            B8A, B09, B11, B12).
        eps: numerical stability constant.

    Returns:
        Tensor of shape ``(..., 6, H, W)`` containing
        ``[NDVI, NDWI, NDBI, NDMI, SAVI, EVI]`` in that order.
    """
    if stack.shape[-3] != 12:
        raise ValueError(
            f"spectral_indices() expected a 12-band stack on dim -3, got {stack.shape[-3]}."
        )

    blue = stack[..., BLUE, :, :]
    green = stack[..., GREEN, :, :]
    red = stack[..., RED, :, :]
    nir = stack[..., NIR, :, :]
    swir1 = stack[..., SWIR1, :, :]

    ndvi_v = ndvi(nir, red, eps)
    ndwi_v = ndwi(green, nir, eps)
    ndbi_v = ndbi(swir1, nir, eps)
    ndmi_v = ndmi(nir, swir1, eps)
    savi_v = savi(nir, red, soil_factor=0.5, eps=eps)
    evi_v = evi(nir, red, blue, eps=eps)

    return torch.stack([ndvi_v, ndwi_v, ndbi_v, ndmi_v, savi_v, evi_v], dim=-3)
