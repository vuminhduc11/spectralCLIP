"""Cached embeddings must equal direct encoding, in dataset order — CPU only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_image_embeddings import MaskNonRGB, encode_dataset  # noqa: E402

from spectralclip.data.spectral_indices import BAND_INDEX  # noqa: E402


class _Fake(torch.utils.data.Dataset):
    def __init__(self, n=37):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, 12, 8, 8, generator=g) * 3000

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"s2": self.x[i], "label": torch.zeros(19)}


def test_cache_matches_per_sample_encoding_in_order():
    torch.manual_seed(0)
    proj = torch.nn.Linear(12 * 8 * 8, 16)
    encode = lambda s2: proj(s2.flatten(1))  # noqa: E731
    ds = _Fake()
    cached = encode_dataset(encode, ds, batch_size=10)  # 37 = 3 full batches + remainder
    direct = np.stack([F.normalize(encode(ds[i]["s2"][None]), dim=-1)[0].detach().numpy() for i in range(len(ds))])
    assert cached.shape == (37, 16) and cached.dtype == np.float32
    np.testing.assert_allclose(cached, direct, atol=1e-6)


def test_rgb_only_mask_keeps_rgb_and_flattens_the_rest():
    x = torch.rand(12, 8, 8) * 3000
    out = MaskNonRGB()({"s2": x.clone()})["s2"]
    for band in ("B02", "B03", "B04", "B01", "B09"):
        assert torch.equal(out[BAND_INDEX[band]], x[BAND_INDEX[band]])
    for band in ("B05", "B06", "B07", "B08", "B8A", "B11", "B12"):
        plane = out[BAND_INDEX[band]]
        assert (plane == plane.flatten()[0]).all()


def test_cache_names_keep_every_cloud_level_distinct():
    """Regression: Path.with_suffix collapsed c0.25/c0.50/c0.75 onto one file (06/10/2026)."""
    from cache_image_embeddings import cache_stem
    names = {cache_stem("val", "full", c, v) for c in (0.25, 0.5, 0.75, 1.0) for v in ("cloud_like", "missing")}
    assert len(names) == 8
    assert cache_stem("val", "full", 0.25, "cloud_like") == "msclip10_val_full_c0.25_cloud_like"
    assert cache_stem("val", "full") == "msclip10_val_full"
