"""BigEarthNet v2.0 (reBEN) 19-class label schema with spectral descriptors.

The reBEN label nomenclature (Clasen et al., IGARSS 2025) collapses the original
43 CORINE-derived classes into 19 high-level land-cover categories that better
match the spectral and spatial granularity of Sentinel-2 imagery.

Class order is canonical and must remain stable across the codebase — most
multi-label targets and prompt tensors are indexed positionally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class SpectralProfile:
    """Hand-crafted spectral profile used by the Spectral-Text Prompt module.

    Ranges are typical Sentinel-2 surface-reflectance values for healthy /
    representative samples of the class. They are used to build natural-language
    descriptors at prompt time, not as classification cutoffs.
    """

    ndvi: tuple[float, float]
    ndwi: tuple[float, float]
    ndbi: tuple[float, float]
    swir1: tuple[float, float]
    descriptor: str  # short natural-language spectral fingerprint


REBEN_CLASS_NAMES: Final[tuple[str, ...]] = (
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
)

REBEN_NUM_CLASSES: Final[int] = len(REBEN_CLASS_NAMES)
assert REBEN_NUM_CLASSES == 19, "reBEN must have exactly 19 classes."


REBEN_CLASS_DESCRIPTIONS: Final[dict[str, str]] = {
    "Urban fabric": (
        "Dense or discontinuous human settlements with buildings, paved surfaces, "
        "and a mosaic of rooftops and roads. Limited vegetation cover."
    ),
    "Industrial or commercial units": (
        "Large impervious surfaces such as factories, warehouses, ports, airports, "
        "shopping centres, and parking lots."
    ),
    "Arable land": (
        "Cultivated land used for annual crops; bare soil in winter, dense canopy "
        "in growing season, often arranged in regular field geometry."
    ),
    "Permanent crops": (
        "Vineyards, orchards, olive groves, and other woody crops planted in rows "
        "and not rotated."
    ),
    "Pastures": (
        "Managed grasslands grazed by livestock; relatively uniform low canopy."
    ),
    "Complex cultivation patterns": (
        "Heterogeneous mosaic of small fields, gardens, and orchards typical of "
        "small-scale farming landscapes."
    ),
    "Land principally occupied by agriculture, with significant areas of natural vegetation": (
        "Mixed landscapes where agriculture is dominant but interleaved with "
        "patches of forest, shrubs, or natural grassland."
    ),
    "Agro-forestry areas": (
        "Areas combining permanent crops or pasture with scattered or systematic "
        "tree cover (e.g. dehesa, parkland)."
    ),
    "Broad-leaved forest": (
        "Deciduous or evergreen broadleaf canopy with strong seasonal NDVI."
    ),
    "Coniferous forest": (
        "Dense needle-leaved evergreen canopy with stable, high NDVI year-round."
    ),
    "Mixed forest": (
        "Heterogeneous canopy combining broad-leaved and coniferous species."
    ),
    "Natural grassland and sparsely vegetated areas": (
        "Unmanaged grasslands, alpine pastures, and sparsely vegetated rocky or "
        "sandy surfaces."
    ),
    "Moors, heathland and sclerophyllous vegetation": (
        "Low shrubby vegetation adapted to dry or acidic soils; common in "
        "Mediterranean and Atlantic climates."
    ),
    "Transitional woodland, shrub": (
        "Recently disturbed or regrowing forest, scrubland, and ecotones between "
        "forest and grassland."
    ),
    "Beaches, dunes, sands": (
        "Coastal or inland sandy surfaces with high reflectance across visible "
        "and SWIR bands and very low NDVI."
    ),
    "Inland wetlands": (
        "Marshes, peat bogs, and floodplains saturated for most of the year; "
        "mixed water and vegetation signatures."
    ),
    "Coastal wetlands": (
        "Salt marshes, lagoons, mangroves, and intertidal flats with strongly "
        "variable water content."
    ),
    "Inland waters": (
        "Lakes, rivers, reservoirs, and canals; very low NIR, strongly negative NDVI."
    ),
    "Marine waters": (
        "Open sea, estuaries, and coastal waters; low SWIR, low NIR, low NDVI."
    ),
}

assert set(REBEN_CLASS_DESCRIPTIONS.keys()) == set(REBEN_CLASS_NAMES), (
    "Every reBEN class must have a description."
)


# Spectral signatures used by the Spectral-Text Prompt Learning module
# (Đóng góp 2). Ranges are deliberately wide so the descriptor remains true on
# average. They are sanity-checked against published Sentinel-2 statistics
# (e.g. Karasiak et al. 2022 for CORINE, BigEarthNet papers).
REBEN_SPECTRAL_PROFILES: Final[dict[str, SpectralProfile]] = {
    "Urban fabric": SpectralProfile(
        ndvi=(0.05, 0.35),
        ndwi=(-0.40, -0.05),
        ndbi=(0.05, 0.30),
        swir1=(0.18, 0.40),
        descriptor=(
            "high SWIR and visible-band reflectance, low to moderate NDVI, and a "
            "strongly positive NDBI typical of built-up impervious surfaces"
        ),
    ),
    "Industrial or commercial units": SpectralProfile(
        ndvi=(0.00, 0.25),
        ndwi=(-0.45, -0.10),
        ndbi=(0.10, 0.40),
        swir1=(0.20, 0.50),
        descriptor=(
            "very high SWIR reflectance, near-zero NDVI, and the largest NDBI "
            "signatures of all classes, indicative of large impervious facilities"
        ),
    ),
    "Arable land": SpectralProfile(
        ndvi=(0.15, 0.80),
        ndwi=(-0.55, -0.10),
        ndbi=(-0.20, 0.10),
        swir1=(0.10, 0.30),
        descriptor=(
            "highly seasonal NDVI ranging from bare soil to dense canopy, moderate "
            "SWIR1, and clear field-scale geometric patterns"
        ),
    ),
    "Permanent crops": SpectralProfile(
        ndvi=(0.25, 0.65),
        ndwi=(-0.50, -0.10),
        ndbi=(-0.10, 0.15),
        swir1=(0.12, 0.28),
        descriptor=(
            "moderate NDVI year-round with woody-crop row structure and intermediate "
            "SWIR1 reflectance"
        ),
    ),
    "Pastures": SpectralProfile(
        ndvi=(0.30, 0.70),
        ndwi=(-0.55, -0.15),
        ndbi=(-0.20, 0.05),
        swir1=(0.10, 0.25),
        descriptor=(
            "relatively uniform mid-to-high NDVI throughout the growing season and "
            "low NDBI typical of managed grasslands"
        ),
    ),
    "Complex cultivation patterns": SpectralProfile(
        ndvi=(0.20, 0.70),
        ndwi=(-0.55, -0.10),
        ndbi=(-0.15, 0.15),
        swir1=(0.10, 0.30),
        descriptor=(
            "heterogeneous NDVI mosaic across small fields with intermediate SWIR1"
        ),
    ),
    "Land principally occupied by agriculture, with significant areas of natural vegetation": SpectralProfile(
        ndvi=(0.30, 0.75),
        ndwi=(-0.55, -0.15),
        ndbi=(-0.15, 0.10),
        swir1=(0.10, 0.25),
        descriptor=(
            "mixed agricultural and semi-natural NDVI signatures with patches of "
            "forest vegetation interleaved with crops"
        ),
    ),
    "Agro-forestry areas": SpectralProfile(
        ndvi=(0.35, 0.75),
        ndwi=(-0.55, -0.15),
        ndbi=(-0.20, 0.05),
        swir1=(0.10, 0.22),
        descriptor=(
            "moderately high NDVI throughout the year and scattered woody-canopy "
            "signatures combined with pasture-like understorey"
        ),
    ),
    "Broad-leaved forest": SpectralProfile(
        ndvi=(0.55, 0.90),
        ndwi=(-0.65, -0.25),
        ndbi=(-0.30, -0.05),
        swir1=(0.08, 0.18),
        descriptor=(
            "very high NDVI in summer, strong seasonal cycle, and low SWIR1 due "
            "to high canopy moisture"
        ),
    ),
    "Coniferous forest": SpectralProfile(
        ndvi=(0.55, 0.85),
        ndwi=(-0.65, -0.30),
        ndbi=(-0.35, -0.10),
        swir1=(0.07, 0.17),
        descriptor=(
            "persistently high NDVI year-round, very low SWIR1, and a dense "
            "needle-leaved canopy signature"
        ),
    ),
    "Mixed forest": SpectralProfile(
        ndvi=(0.55, 0.88),
        ndwi=(-0.65, -0.25),
        ndbi=(-0.30, -0.05),
        swir1=(0.07, 0.18),
        descriptor=(
            "high NDVI throughout the year with intermediate seasonality blending "
            "broadleaf and conifer spectral responses"
        ),
    ),
    "Natural grassland and sparsely vegetated areas": SpectralProfile(
        ndvi=(0.15, 0.55),
        ndwi=(-0.45, -0.10),
        ndbi=(-0.10, 0.20),
        swir1=(0.12, 0.30),
        descriptor=(
            "low-to-moderate NDVI, exposed soil or rock, and moderately high SWIR1"
        ),
    ),
    "Moors, heathland and sclerophyllous vegetation": SpectralProfile(
        ndvi=(0.20, 0.55),
        ndwi=(-0.45, -0.15),
        ndbi=(-0.20, 0.10),
        swir1=(0.10, 0.25),
        descriptor=(
            "moderate NDVI with a dry-shrub spectral signature and elevated SWIR2"
        ),
    ),
    "Transitional woodland, shrub": SpectralProfile(
        ndvi=(0.30, 0.75),
        ndwi=(-0.55, -0.15),
        ndbi=(-0.25, 0.00),
        swir1=(0.09, 0.20),
        descriptor=(
            "intermediate NDVI between grassland and mature forest, with strong "
            "spatial heterogeneity"
        ),
    ),
    "Beaches, dunes, sands": SpectralProfile(
        ndvi=(-0.10, 0.20),
        ndwi=(-0.30, 0.20),
        ndbi=(-0.05, 0.25),
        swir1=(0.25, 0.55),
        descriptor=(
            "very high reflectance across visible and SWIR bands, very low NDVI, "
            "and characteristic bright sandy texture"
        ),
    ),
    "Inland wetlands": SpectralProfile(
        ndvi=(0.10, 0.55),
        ndwi=(-0.15, 0.30),
        ndbi=(-0.30, 0.00),
        swir1=(0.05, 0.20),
        descriptor=(
            "mixed water and vegetation signatures with moderately positive NDWI "
            "and low SWIR1 due to saturated soils"
        ),
    ),
    "Coastal wetlands": SpectralProfile(
        ndvi=(0.05, 0.50),
        ndwi=(-0.10, 0.40),
        ndbi=(-0.30, 0.00),
        swir1=(0.05, 0.20),
        descriptor=(
            "intertidal mixture of water and salt-marsh vegetation; NDWI close to "
            "zero with strong temporal variability"
        ),
    ),
    "Inland waters": SpectralProfile(
        ndvi=(-0.30, 0.10),
        ndwi=(0.20, 0.70),
        ndbi=(-0.50, -0.10),
        swir1=(0.00, 0.10),
        descriptor=(
            "strongly positive NDWI, very low NIR and SWIR, and a smooth dark "
            "water surface"
        ),
    ),
    "Marine waters": SpectralProfile(
        ndvi=(-0.30, 0.05),
        ndwi=(0.20, 0.70),
        ndbi=(-0.50, -0.15),
        swir1=(0.00, 0.08),
        descriptor=(
            "deep, smooth water with strongly positive NDWI and near-zero NIR/SWIR "
            "reflectance"
        ),
    ),
}

assert set(REBEN_SPECTRAL_PROFILES.keys()) == set(REBEN_CLASS_NAMES), (
    "Every reBEN class must have a spectral profile."
)


def class_index(name: str) -> int:
    """Return the canonical 0-based index of a class name."""
    return REBEN_CLASS_NAMES.index(name)
