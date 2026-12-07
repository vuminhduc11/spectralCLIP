"""Prompt construction utilities for SpectralCLIP — Contribution 2 (Đóng góp 2).

The Spectral-Text Prompt Learning module fuses two ingredients:

1. **Hand-crafted spectral prompts** — natural-language sentences that embed
   the spectral fingerprint of each class (NDVI / NDWI / SWIR ranges) so that
   even a frozen CLIP text encoder produces a more discriminative class
   embedding than the bare class name. These prompts are deterministic and
   editable in :mod:`spectralclip.prompts.reben_classes`.

2. **Learnable spectral tokens** — a ``(num_classes, num_tokens, embed_dim)``
   parameter table that is concatenated with the encoder input. They are
   inspired by DualCoOp (NeurIPS 2022) and LMPT (ACL 2024) but conditioned
   per-class so each class can learn its own spectral context.

This module provides only the *textual* side of the construction. The
companion :mod:`spectralclip.models.spectral_text_encoder` (to be added in
Phase 2) consumes these strings and the learnable tokens to produce text
embeddings.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from spectralclip.prompts.reben_classes import (
    REBEN_CLASS_DESCRIPTIONS,
    REBEN_CLASS_NAMES,
    REBEN_SPECTRAL_PROFILES,
)

# Standard CLIP prompt template used as the RGB baseline.
RGB_PROMPT_TEMPLATE: Final[str] = "A satellite image of {class_name}."

# Single-sentence spectral-aware template. Keeps token count low while still
# carrying the spectral signal — good fallback when the encoder context
# window is tight.
SPECTRAL_PROMPT_TEMPLATE_SHORT: Final[str] = (
    "A Sentinel-2 satellite image of {class_name} with {descriptor}."
)

# Longer prompt template that includes a class description and explicit
# spectral-index ranges. Use when the encoder supports ≥77 tokens.
SPECTRAL_PROMPT_TEMPLATE_LONG: Final[str] = (
    "A Sentinel-2 satellite image of {class_name}. "
    "{description} "
    "Spectral fingerprint: NDVI roughly {ndvi_low:.2f} to {ndvi_high:.2f}, "
    "NDWI {ndwi_low:.2f} to {ndwi_high:.2f}, "
    "NDBI {ndbi_low:.2f} to {ndbi_high:.2f}, "
    "SWIR1 reflectance {swir1_low:.2f} to {swir1_high:.2f}."
)


def rgb_prompts(class_names: Sequence[str] = REBEN_CLASS_NAMES) -> list[str]:
    """Standard RGB CLIP zero-shot prompts."""
    return [RGB_PROMPT_TEMPLATE.format(class_name=name) for name in class_names]


def spectral_prompts_short(class_names: Sequence[str] = REBEN_CLASS_NAMES) -> list[str]:
    """Single-sentence spectral prompts using the descriptor field."""
    out = []
    for name in class_names:
        profile = REBEN_SPECTRAL_PROFILES[name]
        out.append(
            SPECTRAL_PROMPT_TEMPLATE_SHORT.format(
                class_name=name,
                descriptor=profile.descriptor,
            )
        )
    return out


def spectral_prompts_shuffled(class_names: Sequence[str] = REBEN_CLASS_NAMES) -> list[str]:
    """CONTROL prompts: the short spectral template, but each class is given
    ANOTHER class's spectral descriptor.

    This is the sanity control for Contribution 2: it keeps the prompt format,
    length and token count of :func:`spectral_prompts_short` identical, but
    breaks the class-to-fingerprint correspondence, so any drop versus the
    correct spectral prompts is attributable to the spectral *content* rather
    than to the extra words or capacity. The mismatch is a deterministic
    derangement -- a cyclic shift of the descriptor index by 7. Because the
    number of reBEN classes (19) is prime, a shift of 7 has no fixed point, so
    no class keeps its own descriptor.
    """
    names = list(class_names)
    n = len(names)
    shift = 7 % n if n else 0
    out = []
    for i, name in enumerate(names):
        donor = names[(i + shift) % n]
        descriptor = REBEN_SPECTRAL_PROFILES[donor].descriptor
        out.append(
            SPECTRAL_PROMPT_TEMPLATE_SHORT.format(class_name=name, descriptor=descriptor)
        )
    return out


def spectral_prompts_long(class_names: Sequence[str] = REBEN_CLASS_NAMES) -> list[str]:
    """Verbose spectral prompts including description and index ranges."""
    out = []
    for name in class_names:
        profile = REBEN_SPECTRAL_PROFILES[name]
        out.append(
            SPECTRAL_PROMPT_TEMPLATE_LONG.format(
                class_name=name,
                description=REBEN_CLASS_DESCRIPTIONS[name],
                ndvi_low=profile.ndvi[0],
                ndvi_high=profile.ndvi[1],
                ndwi_low=profile.ndwi[0],
                ndwi_high=profile.ndwi[1],
                ndbi_low=profile.ndbi[0],
                ndbi_high=profile.ndbi[1],
                swir1_low=profile.swir1[0],
                swir1_high=profile.swir1[1],
            )
        )
    return out


# --------------------------------------------------------------------------
# Mechanism-level spectral descriptions (thesis section 2.3.2).
#
# Built from Table 1.9 (diagnostic curve shape + informative Sentinel-2
# bands) and Table 1.10 (shape exploited by each index) of chapter 1, under
# three rules stated there: (i) describe the physical mechanism, never an
# index value or threshold; (ii) the three forest classes are described by
# canopy structure and shortwave-infrared behaviour, because NDVI saturates
# over dense canopy (1.2.9a); (iii) aggregated CORINE classes list the
# mechanisms of their components. Bands are named in words because the CLIP
# tokenizer has no meaning for "B11". Several sentences per class are
# averaged in embedding space, eq. (1.75).
# --------------------------------------------------------------------------
MECHANISM_DESCRIPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "Urban fabric": (
        "built-up roofs, asphalt and concrete with no red edge and a flat spectrum from visible to shortwave infrared",
        "shortwave infrared reflectance higher than near-infrared, the reverse of vegetation",
        "a fine mixture of impervious materials with small patches of vegetation",
    ),
    "Industrial or commercial units": (
        "large roofs and paved yards bright across visible and shortwave infrared",
        "almost no vegetation signal, with no red absorption trough and no near-infrared plateau",
        "heterogeneous materials such as metal sheets, concrete and bitumen",
    ),
    "Arable land": (
        "fields alternating between bare soil and green crop canopy with the season",
        "bare soil with a smooth reflectance rising from visible to shortwave infrared and no red edge",
        "growing crops with a deep red absorption and a steep red edge to a high near-infrared plateau",
    ),
    "Permanent crops": (
        "orchards and vineyards of regularly spaced woody plants over soil or grass",
        "a vegetation red edge diluted by exposed background between rows",
        "moderate near-infrared and shortwave infrared from a mixture of canopy and soil",
    ),
    "Pastures": (
        "continuous low grass cover with a clear red absorption trough and a steep red edge",
        "a high near-infrared plateau and moderate shortwave infrared from leaf water",
        "a homogeneous green surface without the shadowing of a tall canopy",
    ),
    "Complex cultivation patterns": (
        "a mosaic of small parcels mixing bare soil, crops and grass",
        "vegetation and soil spectra alternating over short distances",
        "red edge and near-infrared response varying from parcel to parcel",
    ),
    "Land principally occupied by agriculture, with significant areas of natural vegetation": (
        "farmland interleaved with patches of natural vegetation and woodland",
        "crop and bare soil spectra mixed with denser canopy spectra",
        "uneven near-infrared and shortwave infrared response across the area",
    ),
    "Agro-forestry areas": (
        "scattered trees over grassland or crops",
        "a vegetation red edge combined with shadowed tree crowns",
        "lower shortwave infrared under tree crowns than over the open understorey",
    ),
    "Broad-leaved forest": (
        "a closed canopy of broad leaves with very strong near-infrared scattering",
        "low shortwave infrared reflectance from water held in thick leaves",
        "a bright, smooth canopy compared with darker needle-leaved forest",
    ),
    "Coniferous forest": (
        "a dense needle-leaved canopy darkened by crown shadowing in visible and near-infrared",
        "lower near-infrared than broad-leaved forest of similar greenness",
        "very low shortwave infrared reflectance from canopy water and shadow",
    ),
    "Mixed forest": (
        "a closed canopy combining broad-leaved and needle-leaved trees",
        "near-infrared between that of broad-leaved and coniferous forest",
        "low shortwave infrared reflectance from a moist, shaded canopy",
    ),
    "Natural grassland and sparsely vegetated areas": (
        "sparse vegetation over exposed soil or rock",
        "a weak red edge on a soil-like curve rising toward the shortwave infrared",
        "high shortwave infrared reflectance from dry material",
    ),
    "Moors, heathland and sclerophyllous vegetation": (
        "low dry shrubs with a weak red edge",
        "elevated shortwave infrared reflectance from low leaf water content",
        "patchy cover with soil showing between shrubs",
    ),
    "Transitional woodland, shrub": (
        "young trees and shrubs between grassland and forest",
        "a vegetation red edge with uneven canopy cover",
        "near-infrared and shortwave infrared between those of grassland and forest",
    ),
    "Beaches, dunes, sands": (
        "bright bare sand with high reflectance from visible to shortwave infrared",
        "a smooth curve without a red absorption trough or a red edge",
        "little or no vegetation, often next to water",
    ),
    "Inland wetlands": (
        "saturated soil and marsh vegetation mixed with open water",
        "a damped red edge and low shortwave infrared because of water",
        "near-infrared lower than dry vegetation because of standing water",
    ),
    "Coastal wetlands": (
        "salt marshes and tidal flats along the sea",
        "a mixture of wet sediment, water and salt-tolerant vegetation",
        "near-infrared and shortwave infrared strongly reduced by water",
    ),
    "Inland waters": (
        "open fresh water absorbing strongly from the near-infrared onward",
        "reflectance falling toward zero in near-infrared and shortwave infrared",
        "a dark, smooth surface with a small visible peak in green",
    ),
    "Marine waters": (
        "open sea water with near-zero near-infrared and shortwave infrared reflectance",
        "a dark, uniform surface brighter only in blue and green",
        "no vegetation or soil signal",
    ),
}

#: Sentence frame shared by A0b, A1 and A2 so they differ only in the description.
SENTINEL2_FRAME: Final[str] = "A Sentinel-2 image of {class_name}"
#: Frame of the radar sentences (block H, H36).
SENTINEL1_FRAME: Final[str] = "A Sentinel-1 radar image of {class_name}"

# --------------------------------------------------------------------------
# Block H (approved 13/10/2026, docs/plan/mo-ta-bo-sung-vn-radar.md). Same three
# rules as above: mechanisms, never values or dB numbers; polarisations in words.
# --------------------------------------------------------------------------
#: C-band scattering mechanisms per reBEN class (H36, family "mechanism_radar").
RADAR_DESCRIPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "Urban fabric": (
        "bright radar returns from double bounce between building walls and the ground",
        "strong co-polarised backscatter with a speckled, high-contrast texture",
    ),
    "Industrial or commercial units": (
        "very bright radar points from large metal roofs and structures",
        "double bounce from buildings next to dark smooth paved surfaces",
    ),
    "Arable land": (
        "radar backscatter that changes with soil moisture, roughness and crop growth through the season",
        "smooth bare fields dark in cross-polarised radar",
    ),
    "Permanent crops": (
        "regular rows of trees giving moderate volume scattering in cross-polarised radar",
        "a periodic radar texture from the row structure",
    ),
    "Pastures": (
        "low to moderate radar backscatter from a smooth, short grass surface",
        "weak cross-polarised return because there is little vegetation volume",
    ),
    "Complex cultivation patterns": (
        "radar backscatter varying sharply between neighbouring parcels",
        "a patchwork of smooth and rough surfaces",
    ),
    "Land principally occupied by agriculture, with significant areas of natural vegetation": (
        "a mixture of field returns and stronger volume scattering from woodland patches",
        "uneven cross-polarised backscatter across the area",
    ),
    "Agro-forestry areas": (
        "isolated tree crowns giving bright radar spots over a darker field background",
        "a mixture of volume and surface scattering",
    ),
    "Broad-leaved forest": (
        "strong volume scattering in cross-polarised radar from the canopy",
        "a homogeneous, moderately bright radar texture",
    ),
    "Coniferous forest": (
        "strong cross-polarised volume scattering from dense needle-leaved crowns",
        "a stable radar return that changes little between seasons",
    ),
    "Mixed forest": (
        "strong cross-polarised volume scattering from a closed canopy",
        "a homogeneous radar texture like other forests",
    ),
    "Natural grassland and sparsely vegetated areas": (
        "weak radar backscatter from sparse vegetation over soil or rock",
        "rough rocky surfaces brighter in co-polarised radar",
    ),
    "Moors, heathland and sclerophyllous vegetation": (
        "low shrubs giving weak volume scattering in cross-polarised radar",
        "surface scattering from soil between shrubs",
    ),
    "Transitional woodland, shrub": (
        "cross-polarised backscatter between that of grassland and forest",
        "an irregular radar texture from uneven young trees",
    ),
    "Beaches, dunes, sands": (
        "dry sand dark and smooth in radar",
        "a sharp radar boundary with the adjacent water or vegetation",
    ),
    "Inland wetlands": (
        "dark specular water patches mixed with brighter vegetation in radar",
        "bright double bounce where vegetation stands in water",
    ),
    "Coastal wetlands": (
        "dark tidal water and wet flats in radar, changing with the tide",
        "brighter returns from marsh vegetation standing in water",
    ),
    "Inland waters": (
        "a very dark radar return because calm water reflects the signal away from the sensor",
        "smooth water with bright edges at the banks",
    ),
    "Marine waters": (
        "a dark radar surface that brightens with wind-roughened waves",
        "a uniform texture with no volume scattering",
    ),
}

#: Vietnamese landscapes per ESA WorldCover group of block D (H37, cell D4); keys = scripts/eval_worldcover.GROUPS.
VIETNAM_GROUP_DESCRIPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "built-up": (
        "dense rows of narrow houses with metal and tile roofs, with no red edge and a flat spectrum",
        "villages of houses and gardens embedded among rice fields",
        "roads, industrial zones and concrete yards bright across visible and shortwave infrared",
    ),
    "cropland": (
        "flooded rice paddies early in the season, dark in near-infrared and shortwave infrared because of standing water",
        "rice canopy at full growth with a deep red absorption and a steep red edge to a high near-infrared plateau",
        "small parcels separated by narrow earthen bunds, alternating between water, green rice and harvested stubble",
        "upland annual crops such as maize and cassava over reddish bare soil",
    ),
    "grassland": (
        "open grass and herbaceous cover with a red edge but no tall canopy shadowing",
        "dry grassland on hills with elevated shortwave infrared in the dry season",
        "grassy dikes, fallow land and abandoned fields",
    ),
    "tree": (
        "closed natural forest canopy with strong near-infrared scattering and low shortwave infrared",
        "rubber and cashew plantations of evenly spaced trees in regular rows",
        "coffee and pepper gardens of dense shrubs and shade trees over reddish basalt soil",
        "acacia and eucalyptus plantations in blocks of uniform canopy",
    ),
    "shrubland": (
        "low shrubs and regrowth after forest clearing, with uneven canopy cover",
        "a vegetation red edge mixed with exposed soil between bushes",
        "degraded hill vegetation between grassland and forest",
    ),
    "bare": (
        "sand bars along rivers and sandy beaches bright from visible to shortwave infrared",
        "bare reddish soil of cleared land and construction sites with no red edge",
        "a smooth soil curve rising toward the shortwave infrared without vegetation",
    ),
    "water": (
        "rivers carrying suspended sediment, brownish and brighter in visible light than clear water",
        "rectangular aquaculture ponds for shrimp and fish separated by thin dikes",
        "lakes and reservoirs absorbing strongly from the near-infrared onward",
    ),
    "wetland": (
        "mangrove forest along the coast with a vegetation red edge over tidal water",
        "tidal mudflats and marshes mixing wet sediment, water and salt-tolerant plants",
        "seasonally flooded wetland vegetation with near-infrared and shortwave infrared reduced by water",
    ),
}


def _derange(names: list[str], shift: int = 7) -> list[str]:
    """Donor class per class: cyclic shift by 7 of 19 (prime) -> no fixed point."""
    n = len(names)
    return [names[(i + shift % n) % n] for i in range(n)] if n else []


def prompt_sets(family: str, class_names: Sequence[str] = REBEN_CLASS_NAMES) -> list[list[str]]:
    """Sentences per class, to be averaged in embedding space (eq. 1.75).

    - ``msclip``: the backbone's own zero-shot templates (A0, protocol baseline).
    - ``frame``: the bare frame "A Sentinel-2 image of {class}." (A0b).
    - ``mechanism``: the frame + each mechanism sentence of the class (A1).
    - ``mechanism_shuffled``: same, with another class's sentences (A2 control).
    - any :data:`PROMPT_FAMILIES` name: its single sentence per class.
    """
    names = list(class_names)
    if family == "msclip":
        # Read the file directly: importing msclip.inference pulls in its GIS stack.
        import importlib.util
        import runpy
        from pathlib import Path

        pkg = Path(importlib.util.find_spec("msclip").submodule_search_locations[0])
        templates = runpy.run_path(str(pkg / "inference" / "classname_and_prompt" / "MSCLIP.py"))["templates"]
        return [[t.format(c=name.lower()) for t in templates] for name in names]
    if family == "frame":
        return [[SENTINEL2_FRAME.format(class_name=name) + "."] for name in names]
    if family == "mechanism_radar":  # H36: the A1 sentences + the radar sentences of the same class
        return [
            [f"{SENTINEL2_FRAME.format(class_name=name)}: {d}." for d in MECHANISM_DESCRIPTIONS[name]]
            + [f"{SENTINEL1_FRAME.format(class_name=name)}: {d}." for d in RADAR_DESCRIPTIONS[name]]
            for name in names
        ]
    if family in ("mechanism", "mechanism_shuffled"):
        donors = names if family == "mechanism" else _derange(names)
        return [
            [f"{SENTINEL2_FRAME.format(class_name=name)}: {d}." for d in MECHANISM_DESCRIPTIONS[donor]]
            for name, donor in zip(names, donors)
        ]
    return [[s] for s in get_prompts(family, names)]


PROMPT_FAMILIES: Final[dict[str, callable]] = {
    "rgb": rgb_prompts,
    "spectral_short": spectral_prompts_short,
    "spectral_long": spectral_prompts_long,
    "spectral_shuffled": spectral_prompts_shuffled,  # control (mismatched descriptors)
}


def get_prompts(family: str, class_names: Sequence[str] = REBEN_CLASS_NAMES) -> list[str]:
    """Look up a prompt family by name."""
    if family not in PROMPT_FAMILIES:
        raise KeyError(
            f"Unknown prompt family '{family}'. Options: {sorted(PROMPT_FAMILIES)}."
        )
    return PROMPT_FAMILIES[family](class_names)
