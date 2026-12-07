"""Packed arrays must reproduce the file-based loader — CPU only, synthetic data.

Proves the packing step changes nothing beyond its documented rounding:
S2 exact (the loader already yields whole DN), S1 ≤ 0.0156 dB (float16, |dB| < 64).
"""

from __future__ import annotations

import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import zstandard
from rasterio.transform import from_origin

from spectralclip.data.bigearthnet_v2 import (
    S1_BAND_ORDER,
    S2_BAND_ORDER,
    PackedReBENDataset,
    ReBENMultiModalDataset,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pack_reben import pack  # noqa: E402

TILE = "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP"
S1_TILE = "S1B_IW_GRDH_1SDV_20170612T165809"
PATCHES = [  # patch_id suffix, split, cloudy?
    ("26_57", "train", False, ["Arable land", "Inland waters"]),
    ("26_58", "validation", False, ["Urban fabric"]),
    ("26_59", "validation", True, ["Coniferous forest"]),
]


def _write_tif(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
                       count=1, dtype=array.dtype, crs="EPSG:32633",
                       transform=from_origin(0, 0, 10, 10)) as dataset:
        dataset.write(array, 1)


def _tar_zst(root: Path, folder: str) -> None:
    with (root / f"{folder}.tar.zst").open("wb") as fh:
        with zstandard.ZstdCompressor().stream_writer(fh) as zfh:
            with tarfile.open(fileobj=zfh, mode="w|") as tar:
                tar.add(root / folder, arcname=folder)


@pytest.fixture
def reben_root(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "bigearthnet_v2"
    official, cloudy = [], []
    for suffix, split, is_cloudy, labels in PATCHES:
        patch_id, s1_name = f"{TILE}_{suffix}", f"{S1_TILE}_33UUP_{suffix}"
        for band in S2_BAND_ORDER:  # 8x8 source -> bilinear upsample to 120x120
            _write_tif(root / "BigEarthNet-S2" / TILE / patch_id / f"{patch_id}_{band}.tif",
                       rng.integers(0, 3000, (8, 8)).astype("int16"))
        for band in S1_BAND_ORDER:
            _write_tif(root / "BigEarthNet-S1" / S1_TILE / s1_name / f"{s1_name}_{band}.tif",
                       rng.uniform(-35, 5, (8, 8)).astype("float32"))
        row = {"patch_id": patch_id, "s1_name": s1_name, "labels": labels, "split": split}
        if is_cloudy:
            cloudy.append({**row, "contains_cloud_or_shadow": True, "contains_seasonal_snow": False})
        else:
            official.append(row)
    pd.DataFrame(official).to_parquet(root / "metadata.parquet")
    pd.DataFrame(cloudy).to_parquet(root / "metadata_for_patches_with_snow_cloud_or_shadow.parquet")
    _tar_zst(root, "BigEarthNet-S2")
    _tar_zst(root, "BigEarthNet-S1")
    return root


@pytest.fixture
def packed(reben_root):
    out = reben_root.with_name("bigearthnet_v2_packed")
    report = pack(reben_root, out, workers=0)
    assert report["incomplete"] == {"train": 0, "val": 0, "test": 0, "cloudy": 0}
    return out


@pytest.mark.parametrize("split", ["train", "val"])
def test_packed_matches_file_loader(reben_root, packed, split):
    files = ReBENMultiModalDataset(reben_root, split)
    arrays = PackedReBENDataset(packed, split)
    assert len(files) == len(arrays) == 1
    a, b = files[0], arrays[0]
    # GDAL resamples in the source integer dtype, so S2 is whole DN and uint16 is lossless.
    assert (a["s2"] == b["s2"]).all()
    # float16 spacing is 2**-5 dB for |x| in [32, 64) -> max error 2**-6 = 0.0156 dB
    assert (a["s1"] - b["s1"]).abs().max() <= 2**-6
    assert not (a["s1"] == a["s1"].round()).all(), "S1 must stay fractional dB"
    assert (a["label"] == b["label"]).all()


def test_cloudy_set_holds_only_cloud_patches_and_filters_by_split(packed):
    cloudy = PackedReBENDataset(packed, "cloudy", only_split="val")
    assert len(cloudy) == 1
    assert cloudy.labels == [["Coniferous forest"]]
    assert len(PackedReBENDataset(packed, "cloudy", only_split="train")) == 0


def test_rerun_resumes_without_work(reben_root, packed):
    report = pack(reben_root, packed, workers=0)
    assert report["todo"] == {"train": 0, "val": 0, "test": 0, "cloudy": 0}


def test_incomplete_pack_is_refused(packed):
    done = np.load(packed / "val_done.npy", mmap_mode="r+")
    done[0] = 3
    done.flush()
    del done
    with pytest.raises(RuntimeError, match="incomplete"):
        PackedReBENDataset(packed, "val")


def test_subsample_keeps_rows_and_labels(packed):
    ds = PackedReBENDataset(packed, "cloudy").subsample([0])
    assert ds.rows == [0] and len(ds) == 1
    assert ds[0]["s2"].shape == (12, 120, 120)
