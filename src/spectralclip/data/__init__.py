"""Data loading and preprocessing for SpectralCLIP.

Submodules are imported lazily by users to avoid pulling heavy optional
dependencies (torchgeo, rasterio) when only the lightweight modules
(spectral_indices, transforms) are needed.
"""
