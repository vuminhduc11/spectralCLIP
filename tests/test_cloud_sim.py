"""Cloud occlusion protocol (thesis 2.8) — exact coverage, determinism, edge cases."""

import numpy as np
import pytest
import torch

from spectralclip.data.cloud_sim import (
    CloudOcclusion,
    RandomCloudAugment,
    load_config,
    occlude,
    opacity,
)
from spectralclip.data.transforms import BIGEARTHNET_S2_MEAN_REBEN

CFG = load_config()
PIXELS = 120 * 120


@pytest.mark.parametrize("c", [0.25, 0.5, 0.75])
def test_coverage_is_exact(c):
    for key in ("patchA", "patchB", "patchC"):
        covered = (opacity(c, key, CFG) > 0.5).mean()
        assert abs(covered - c) <= 2 / PIXELS


def test_masks_are_deterministic_per_patch_and_level():
    assert np.array_equal(opacity(0.5, "p1", CFG), opacity(0.5, "p1", CFG))
    assert not np.array_equal(opacity(0.5, "p1", CFG), opacity(0.5, "p2", CFG))
    assert not np.array_equal(opacity(0.5, "p1", CFG), opacity(0.25, "p1", CFG))


def test_edges_are_feathered_not_binary():
    m = opacity(0.5, "p1", CFG)
    assert ((m > 0.05) & (m < 0.95)).any()


def test_zero_and_full_coverage():
    s2 = torch.rand(12, 120, 120) * 3000
    rng = np.random.default_rng(0)
    assert torch.equal(occlude(s2, opacity(0.0, "p", CFG), "cloud_like", CFG, rng), s2)
    full = occlude(s2, opacity(1.0, "p", CFG), "missing", CFG, rng)
    expected = torch.tensor(BIGEARTHNET_S2_MEAN_REBEN, dtype=torch.float32)[:, None, None].expand_as(s2)
    torch.testing.assert_close(full, expected)


def test_cloud_like_is_bright_with_low_swir():
    s2 = torch.zeros(12, 120, 120)
    out = occlude(s2, opacity(1.0, "p", CFG), "cloud_like", CFG, np.random.default_rng(0))
    vis_nir = out[1:9].mean()  # B02..B8A
    swir = out[10:12].mean()   # B11, B12
    assert vis_nir > 4000 and swir < vis_nir


def test_eval_transform_reports_coverage_and_leaves_s1_alone():
    sample = {"s2": torch.rand(12, 120, 120) * 3000, "s1": torch.randn(2, 120, 120), "patch_id": "x"}
    s1 = sample["s1"].clone()
    out = CloudOcclusion(0.5)(sample)
    assert abs(out["cloud_cover"] - 0.5) <= 2 / PIXELS
    assert torch.equal(out["s1"], s1)


def test_gain_follows_hurst_exponent():
    noise = CFG["noise"]
    assert noise["lacunarity"] ** -noise["hurst"] == pytest.approx(0.637, abs=0.001)


def test_train_augment_respects_probability_and_range():
    aug = RandomCloudAugment(CFG)
    covers = [aug({"s2": torch.zeros(12, 120, 120), "patch_id": "p"})["cloud_cover"] for _ in range(300)]
    clouded = [c for c in covers if c > 0]
    lo, hi = CFG["train_augmentation"]["coverage"]
    assert 0.15 < len(clouded) / len(covers) < 0.45
    assert all(lo <= c <= hi for c in clouded)
