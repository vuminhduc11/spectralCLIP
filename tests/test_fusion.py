"""Block-B encoders start exactly at the optical-only model (thesis 2.7.3) — needs GPU + MS-CLIP weights."""

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def bundle():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from spectralclip.models.msclip_loader import load_msclip
    return load_msclip(channels=10, device="cuda")


@pytest.fixture(scope="module")
def batch():
    g = torch.Generator().manual_seed(0)
    s2 = (torch.rand(4, 12, 120, 120, generator=g) * 3000).cuda()
    s1_db = (torch.rand(4, 2, 120, 120, generator=g) * -25).cuda()
    return s2, (s1_db + 15) / 5, s1_db


def _enc(bundle, mode, **kw):
    from spectralclip.models.fusion import MultiSourceEncoder, RadarTowerA
    radar = RadarTowerA(bundle.model.visual).cuda() if mode not in ("s2_only", "early") else None
    return MultiSourceEncoder(mode, bundle.model.visual, bundle.image_preprocess, radar, **kw).cuda().eval()


@torch.no_grad()
def test_early_fusion_starts_as_optical_only(bundle, batch):
    ref, _ = _enc(bundle, "s2_only")(*batch)
    out, _ = _enc(bundle, "early")(*batch)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_mid_fusion_optical_stream_starts_unchanged(bundle, batch):
    ref, _ = _enc(bundle, "s2_only")(*batch)
    _, aux = _enc(bundle, "mid")(*batch)
    torch.testing.assert_close(aux["h_s2"], ref, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_late_gate_starts_near_optical(bundle, batch):
    _, aux = _enc(bundle, "late", gate_bias=4.0)(*batch)
    assert torch.allclose(aux["alpha"], torch.full_like(aux["alpha"], torch.sigmoid(torch.tensor(4.0)).item()))


@torch.no_grad()
def test_absent_optical_uses_absence_vector_and_full_cover(bundle, batch):
    s2, s1n, s1db = batch
    _, aux = _enc(bundle, "late")(None, s1n, s1db)
    assert torch.all(aux["c_hat"] == 1)
    drop = torch.tensor([True, False, True, False], device="cuda")
    _, aux = _enc(bundle, "late")(s2, s1n, s1db, drop_s2=drop)
    assert torch.all(aux["c_hat"][drop] == 1)


def test_cloud_estimate_counts_bright_pixels():
    from spectralclip.models.fusion import cloud_estimate
    s2 = torch.zeros(1, 12, 10, 10)
    s2[:, 1:4, :5] = 5000  # half the rows bright in B02-B04
    assert cloud_estimate(s2, 2000.0).item() == pytest.approx(0.5)
