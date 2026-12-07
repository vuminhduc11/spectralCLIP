"""Sentinel-1 side of the BigEarthNet v2.0 loader — CPU only, synthetic data.

Việc 2 (giai đoạn A), việc nhỏ D1–D2.

No real dataset is touched: a 1-row ``metadata.parquet`` and 14 tiny GeoTIFFs
are written into ``tmp_path``, matching the reBEN directory layout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from spectralclip.data.bigearthnet_v2 import (
    PATCH_SIZE,
    BigEarthNetV2Config,
    BigEarthNetV2Module,
    S1_BAND_ORDER,
    S2_BAND_ORDER,
    ReBENMultiModalDataset,
)
from spectralclip.data.transforms import (
    BIGEARTHNET_S2_MEAN,
    BIGEARTHNET_S2_MEAN_REBEN,
    NormalizeS1,
)
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES, REBEN_NUM_CLASSES

PATCH_ID = "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57"
S1_NAME = "S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57"
LABELS = ["Arable land", "Inland waters"]

# The exact value that exposed the torchgeo int32 bug on real data.
VV_FILL = -16.3912
VH_FILL = -7.5


def _write_tif(path, value, dtype) -> None:
    """Write an 8x8 single-band GeoTIFF filled with ``value``.

    Source size is deliberately smaller than :data:`PATCH_SIZE` so the loader's
    bilinear resample path is exercised; a constant field resamples to the same
    constant, so the expected value stays exact.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=1,
        dtype=dtype,
        crs="EPSG:32633",
        transform=from_origin(0, 0, 10, 10),
    ) as dataset:
        dataset.write(np.full((8, 8), value, dtype=dtype), 1)


@pytest.fixture
def reben_root(tmp_path):
    """A minimal reBEN tree with one patch pair."""
    pd.DataFrame(
        {
            "patch_id": [PATCH_ID],
            "s1_name": [S1_NAME],
            "labels": [LABELS],
            "split": ["train"],
        }
    ).to_parquet(tmp_path / "metadata.parquet")

    s2_dir = tmp_path / "BigEarthNet-S2" / "_".join(PATCH_ID.split("_")[:-2]) / PATCH_ID
    for i, band in enumerate(S2_BAND_ORDER):
        _write_tif(s2_dir / f"{PATCH_ID}_{band}.tif", 100 + i, "int16")

    s1_dir = tmp_path / "BigEarthNet-S1" / "_".join(S1_NAME.split("_")[:-3]) / S1_NAME
    _write_tif(s1_dir / f"{S1_NAME}_VV.tif", VV_FILL, "float32")
    _write_tif(s1_dir / f"{S1_NAME}_VH.tif", VH_FILL, "float32")
    return tmp_path


# --------------------------------------------------------------- dataset shape

def test_sample_has_paired_keys_and_shapes(reben_root):
    sample = ReBENMultiModalDataset(reben_root, "train")[0]

    assert set(sample) == {"s1", "s2", "label", "patch_id"}, "the CLC mask must not be loaded"
    assert sample["s2"].shape == (len(S2_BAND_ORDER), *PATCH_SIZE)
    assert sample["s1"].shape == (len(S1_BAND_ORDER), *PATCH_SIZE)
    assert sample["label"].shape == (REBEN_NUM_CLASSES,)
    assert sample["s1"].dtype is torch.float32
    assert sample["s2"].dtype is torch.float32


def test_label_is_multi_hot_in_canonical_order(reben_root):
    label = ReBENMultiModalDataset(reben_root, "train")[0]["label"]

    expected = torch.zeros(REBEN_NUM_CLASSES, dtype=torch.int64)
    for name in LABELS:
        expected[REBEN_CLASS_NAMES.index(name)] = 1
    assert torch.equal(label, expected)


def test_s1_channel_order_is_vv_then_vh(reben_root):
    """torchgeo sorts the two files alphabetically, which puts VH first."""
    s1 = ReBENMultiModalDataset(reben_root, "train")[0]["s1"]

    assert S1_BAND_ORDER == ("VV", "VH")
    assert s1[0].mean().item() == pytest.approx(VV_FILL, abs=1e-4)
    assert s1[1].mean().item() == pytest.approx(VH_FILL, abs=1e-4)


def test_s2_band_order_follows_the_frozen_stack(reben_root):
    s2 = ReBENMultiModalDataset(reben_root, "train")[0]["s2"]

    for i in range(len(S2_BAND_ORDER)):
        assert s2[i].mean().item() == pytest.approx(100 + i, abs=1e-4)


def test_empty_split_is_not_an_error(reben_root):
    assert len(ReBENMultiModalDataset(reben_root, "test")) == 0


def test_unknown_split_is_rejected(reben_root):
    with pytest.raises(ValueError, match="split must be one of"):
        ReBENMultiModalDataset(reben_root, "holdout")


# ------------------------------------------------------- int32 regression (D2)

def test_s1_keeps_fractional_db_values(reben_root):
    """Regression guard for the torchgeo ``out_dtype='int32'`` truncation.

    Upstream reads every band as int32, which turns −16.3912 into −16 and
    collapses Sentinel-1's ~30 dB dynamic range onto ~30 discrete levels. This
    is the only test that fails if the workaround is ever removed.
    """
    vv = ReBENMultiModalDataset(reben_root, "train")[0]["s1"][0]

    assert vv.mean().item() == pytest.approx(VV_FILL, abs=1e-4)
    assert not torch.equal(vv, vv.round()), "values were truncated to integers"


# ------------------------------------------------------------------ NormalizeS1

def test_normalize_s1_is_zero_at_the_mean():
    norm = NormalizeS1(mean=(-11.0, -17.0), std=(4.0, 4.0))
    image = torch.stack([torch.full((4, 4), -11.0), torch.full((4, 4), -17.0)])

    assert torch.allclose(norm(image), torch.zeros_like(image), atol=1e-6)


def test_normalize_s1_clips_both_ends():
    norm = NormalizeS1(
        mean=(0.0, 0.0), std=(1.0, 1.0), clip=((-25.0, 0.0), (-30.0, -5.0))
    )
    image = torch.stack([torch.tensor([[-99.0, 99.0]]), torch.tensor([[-99.0, 99.0]])])

    out = norm(image)
    assert out[0].tolist() == [[-25.0, 0.0]]
    assert out[1].tolist() == [[-30.0, -5.0]]


def test_normalize_s1_has_no_log_step():
    """dB values are already logarithmic; a log10 step would produce NaN."""
    out = NormalizeS1()(torch.full((2, 4, 4), -16.3912))

    assert torch.isfinite(out).all()


def test_normalize_s1_handles_batched_and_unbatched():
    norm = NormalizeS1()
    single = torch.full((2, 4, 4), -12.0)

    assert torch.allclose(norm(single), norm(single.unsqueeze(0))[0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean": (-11.0,), "std": (4.0, 4.0)},                # channel mismatch
        {"clip": ((0.0, -25.0), (-30.0, -5.0))},              # low >= high
        {"clip": ((-25.0, 0.0, 3.0), (-30.0, -5.0, 3.0))},    # not (low, high) pairs
    ],
)
def test_normalize_s1_rejects_inconsistent_config(kwargs):
    with pytest.raises(ValueError):
        NormalizeS1(**kwargs)


# ------------------------------------------------- Sentinel-2 statistics by path

def test_multimodal_path_uses_measured_reben_statistics():
    """Phase 2 must not normalise with statistics borrowed from BigEarthNet v1."""
    module = BigEarthNetV2Module(BigEarthNetV2Config(bands="all", data_root="."))

    assert tuple(module._normalize.mean) == BIGEARTHNET_S2_MEAN_REBEN


def test_sentinel2_only_path_keeps_the_phase1_constants():
    """Changing these would silently make published phase-1 numbers irreproducible."""
    module = BigEarthNetV2Module(BigEarthNetV2Config(bands="s2", data_root="."))

    assert tuple(module._normalize.mean) == BIGEARTHNET_S2_MEAN


def test_config_statistics_override_the_path_default():
    custom = [1.0] * len(S2_BAND_ORDER)
    module = BigEarthNetV2Module(
        BigEarthNetV2Config(bands="all", data_root=".", s2_mean=custom, s2_std=custom)
    )

    assert tuple(module._normalize.mean) == tuple(custom)
