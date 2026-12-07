"""Load the IBM Llama3-MS-CLIP-Base backbone and expose a clean interface.

MS-CLIP (Marimo et al., arxiv:2503.15969) is the Sentinel-2 multispectral
CLIP fine-tuned from LAION CLIP-ViT-B/16 on SSL4EO-S12 with Llama-3
captions. SpectralCLIP uses it as the frozen image-encoder backbone in
Contribution 2 (Spectral-Text Prompt Learning) and Contribution 3
(CB-ACL loss). The published checkpoint takes 10 of the 12 canonical
Sentinel-2 bands (drops B01 + B09), so callers always pass 12-band stacks
and the loader's `preprocess_image` does the band selection + normalisation.

The IBM `msclip` package wraps the open_clip ViT-B/16 with a custom
`CLIPDualEncoderModel` that swaps the patch-embedding conv from 3-channel
to 10-channel and re-initialises the BGR-mapped slice from the laion2b
weights (see scripts/reproduce_msclip.py for the full background). We
import only `msclip.model.model_arch` and `msclip.model.factory`, which
do not pull in `msclip.inference`'s GIS dependencies. The msclip package
itself must be installed separately (`pip install --no-deps
git+https://github.com/IBM/MS-CLIP`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spectralclip.data.spectral_indices import BAND_INDEX

# Default HuggingFace location for the Llama3-MS-CLIP-Base weights as of
# 2026-05-23. IBM has rotated this identifier before;
# pass the actual current location through `hf_repo` / `hf_file`
# if a future release moves it again.
MSCLIP_HF_REPO = "ibm-esa-geospatial/Llama3-MS-CLIP-base"
MSCLIP_HF_FILE = "Llama3_MS_CLIP_weights.pt"
MSCLIP_BASE_MODEL = "ViT-B-16"
MSCLIP_IMAGE_SIZE = 224

# 10-band MS-CLIP selection: canonical (B01, B02, B03, B04, B05, B06, B07,
# B08, B8A, B09, B11, B12) minus B01 + B09. Stats are the raw Sentinel-2
# L2A DN means / stds published in msclip.inference.utils under the 'ms'
# key (NOT divided by 10000 -- MS-CLIP normalises raw DN directly).
MSCLIP_10BAND_INDICES: tuple[int, ...] = (
    BAND_INDEX["B02"], BAND_INDEX["B03"], BAND_INDEX["B04"], BAND_INDEX["B05"],
    BAND_INDEX["B06"], BAND_INDEX["B07"], BAND_INDEX["B08"], BAND_INDEX["B8A"],
    BAND_INDEX["B11"], BAND_INDEX["B12"],
)
MSCLIP_10BAND_MEAN: tuple[float, ...] = (
    925.161, 1183.128, 1338.041, 1667.254, 2233.633,
    2460.96, 2555.569, 2619.542, 2406.497, 1841.645,
)
MSCLIP_10BAND_STD: tuple[float, ...] = (
    1205.586, 1223.713, 1399.638, 1403.298, 1378.513,
    1434.924, 1491.141, 1454.089, 1473.248, 1365.08,
)

# 12-band selection ("ms_all" in IBM's checkpoint dict) is a separate
# pretrained variant. Kept here for completeness so a future loader can
# switch on `channels=12`.
MSCLIP_12BAND_INDICES: tuple[int, ...] = tuple(range(12))
MSCLIP_12BAND_MEAN: tuple[float, ...] = (
    794.311, 925.161, 1183.128, 1338.041, 1667.254, 2233.633,
    2460.96, 2555.569, 2619.542, 2703.298, 2406.497, 1841.645,
)
MSCLIP_12BAND_STD: tuple[float, ...] = (
    1164.883, 1205.586, 1223.713, 1399.638, 1403.298, 1378.513,
    1434.924, 1491.141, 1454.089, 1660.395, 1473.248, 1365.08,
)


@dataclass
class MSCLIPBundle:
    """The pieces a downstream module needs to use MS-CLIP as a frozen backbone."""

    model: nn.Module                   # inner open_clip ViT-B/16 with extended conv1
    tokenizer: Callable                # open_clip tokenizer
    image_preprocess: Callable[[Tensor], Tensor]  # (B, 12, H, W) raw DN -> (B, C, 224, 224) ready
    channels: int                      # 10 or 12
    embed_dim: int                     # CLIP shared embedding dim, 512 for ViT-B/16
    logit_scale: float                 # CLIP's exp(logit_scale), ~100
    checkpoint_path: str               # for logging / provenance


def _make_preprocess(channels: int, device: torch.device | None = None) -> Callable[[Tensor], Tensor]:
    if channels == 10:
        idx = MSCLIP_10BAND_INDICES
        mean = MSCLIP_10BAND_MEAN
        std = MSCLIP_10BAND_STD
    elif channels == 12:
        idx = MSCLIP_12BAND_INDICES
        mean = MSCLIP_12BAND_MEAN
        std = MSCLIP_12BAND_STD
    else:
        raise ValueError(f"MS-CLIP supports channels in {{10, 12}}, got {channels}.")

    # Pre-build the band-selection list and mean/std tensors; the call site
    # only does an indexed slice + (x - mean) / std + bicubic resize.
    idx_list = list(idx)
    mean_buf = torch.tensor(mean, dtype=torch.float32).view(1, channels, 1, 1)
    std_buf = torch.tensor(std, dtype=torch.float32).view(1, channels, 1, 1)
    if device is not None:
        mean_buf = mean_buf.to(device)
        std_buf = std_buf.to(device)

    def preprocess(image_12: Tensor) -> Tensor:
        if image_12.shape[-3] != 12:
            raise ValueError(
                f"MS-CLIP preprocess expects 12-band input, got {image_12.shape[-3]} bands."
            )
        x = image_12[:, idx_list, :, :].to(torch.float32)
        x = F.interpolate(
            x, size=(MSCLIP_IMAGE_SIZE, MSCLIP_IMAGE_SIZE),
            mode="bicubic", align_corners=False, antialias=True,
        )
        m = mean_buf.to(x.device)
        s = std_buf.to(x.device)
        return (x - m) / s

    return preprocess


def load_msclip(
    channels: int = 10,
    hf_repo: str = MSCLIP_HF_REPO,
    hf_file: str = MSCLIP_HF_FILE,
    device: torch.device | str | None = None,
    base_model: str = MSCLIP_BASE_MODEL,
) -> MSCLIPBundle:
    """Build an MS-CLIP backbone and return everything callers need to use it.

    Args:
        channels: 10 (default, matches the Llama3-MS-CLIP-Base checkpoint) or 12
            (the "ms_all" variant).
        hf_repo / hf_file: override if IBM has moved the checkpoint on HuggingFace.
        device: where to place the model; None leaves it on CPU.
        base_model: open_clip architecture name; the published checkpoint
            uses ViT-B/16.
    """
    # Lazy import so that `from spectralclip.models import msclip_loader` does
    # not fail just because the optional `msclip` package isn't installed.
    import open_clip
    from huggingface_hub import hf_hub_download
    from msclip.model.model_arch import CLIPDualEncoderModel

    # Quiet pytorch_lightning's chatty INFO logs during inference.
    logging.getLogger("lightning").setLevel(logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

    if device is not None and not isinstance(device, torch.device):
        device = torch.device(device)

    # 1) Build the architecture (no weights yet -- ckpt=None tells the
    #    factory not to load LAION weights since we are going to overwrite
    #    the full state_dict with the MS-CLIP one below).
    dual = CLIPDualEncoderModel(
        base_model_str=base_model,
        ckpt="laion2b_s34b_b88K",  # base config; weights are replaced below
        channels=channels,
        clone_weights=True,
    )

    # 2) Pull the MS-CLIP weights from HF (cached after the first call) and
    #    load them strict -- matching build_model() in msclip.inference.utils.
    ckpt_path = hf_hub_download(repo_id=hf_repo, filename=hf_file)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    dual.load_state_dict(state_dict, strict=True)
    dual.eval()
    if device is not None:
        dual = dual.to(device)

    inner = dual.clip_base_model.model  # open_clip CLIP with the extended conv1
    tokenizer = open_clip.get_tokenizer(base_model)
    preprocess = _make_preprocess(channels=channels, device=device)
    logit_scale = float(inner.logit_scale.exp().item())

    # Output dimension: open_clip CLIP's shared embed space.
    embed_dim = int(inner.text_projection.shape[1]) if hasattr(inner, "text_projection") else 512

    return MSCLIPBundle(
        model=inner,
        tokenizer=tokenizer,
        image_preprocess=preprocess,
        channels=channels,
        embed_dim=embed_dim,
        logit_scale=logit_scale,
        checkpoint_path=str(ckpt_path),
    )
