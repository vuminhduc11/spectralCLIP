"""Multi-source (Sentinel-1 + Sentinel-2) image encoders for block B (thesis 2.5, 2.6).

All encoders map a batch to one L2-normalised image embedding in MS-CLIP's
512-d space, so the frozen text side (prompt learner of A6) is unchanged:

- ``s2_only``  : frozen MS-CLIP image tower (reference, alpha == 1).
- ``s1_only``  : radar tower alone (option A or B).
- ``late``     : F3, h = a * h_S2 + (1 - a) * h_S1, a = sigmoid(W[h_S2; h_S1; c_hat] + b), eq. (1.103)-(1.104).
- ``early``    : F1, one ViT whose conv1 takes 10 S2 + 2 S1 channels (S1 weights start at 0).
- ``mid``      : F2, two token streams to block k, bidirectional cross-attention, rest of the blocks, then the F3 gate.

Modality dropout (1.115): with probability p the optical embedding is replaced by
a learned absence vector g and c_hat is set to 1. Design choices are registered in
docs/plan/gia-thuyet-va-thi-nghiem.md ("Thiết kế khối B").
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MSCLIP_SIZE = 224


def cloud_estimate(s2_raw: Tensor, threshold_dn: float) -> Tensor:
    """c_hat (2.5.4): fraction of pixels whose B02, B03, B04 all exceed `threshold_dn`. (B,12,H,W) -> (B,)."""
    return (s2_raw[:, 1:4].amin(dim=1) > threshold_dn).float().mean(dim=(1, 2))


def _resize(x: Tensor) -> Tensor:
    return F.interpolate(x, size=(MSCLIP_SIZE, MSCLIP_SIZE), mode="bicubic", align_corners=False, antialias=True)


def _with_conv1(visual: nn.Module, in_ch: int, keep: int | None) -> nn.Module:
    """Copy of an open_clip ViT with a new `in_ch`-channel patch embedding.

    keep=None: radar tower (option A) — every new channel starts as the mean of the
    original kernels x (10 / in_ch), preserving activation scale. keep=k: early fusion —
    the first k channels keep the original kernels, the rest start at zero.
    """
    v = copy.deepcopy(visual)
    old = v.conv1.weight.data  # (768, 10, 16, 16)
    conv = nn.Conv2d(in_ch, old.shape[0], old.shape[2:], stride=v.conv1.stride, bias=False)
    with torch.no_grad():
        if keep is None:
            conv.weight.copy_(old.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1) * (old.shape[1] / in_ch))
        else:
            conv.weight.zero_()
            conv.weight[:, :keep] = old
    v.conv1 = conv.to(old.device)
    return v


class RadarTowerA(nn.Module):
    """Option A: MS-CLIP ViT copy with a 2-channel (VV, VH) patch embedding."""

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.vit = _with_conv1(visual, 2, keep=None)
        for p in self.vit.parameters():
            p.requires_grad_(True)

    def forward(self, s1_norm: Tensor) -> Tensor:
        return self.vit(_resize(s1_norm))


class RadarTowerB(nn.Module):
    """Option B: frozen CROMA SAR encoder (its own [-30, 0] dB -> [0, 1] scaling) + linear projection."""

    def __init__(self, croma: nn.Module, dim: int = 512, croma_dim: int = 768) -> None:
        super().__init__()
        self.croma = croma.eval()
        for p in self.croma.parameters():
            p.requires_grad_(False)
        self.proj = nn.Linear(croma_dim, dim)

    def forward(self, s1_db: Tensor) -> Tensor:
        x = (s1_db.clamp(-30.0, 0.0) + 30.0) / 30.0
        with torch.no_grad():
            feat = self.croma(x_sar=x)["sar_GAP"]
        return self.proj(feat.float())


def build_radar(kind: str, visual: nn.Module, device) -> nn.Module:
    """Radar tower of option A (copy of `visual`) or B (CROMA SAR encoder via torchgeo)."""
    if kind == "A":
        return RadarTowerA(visual)
    from torchgeo.models import CROMABase_Weights, croma_base
    return RadarTowerB(croma_base(weights=CROMABase_Weights.CROMA_VIT, modalities=["sar"]).to(device))


class Gate(nn.Module):
    """Dimension-wise gate of eq. (1.104); W = 0 and b = b0 at init so a starts near sigmoid(b0)."""

    def __init__(self, dim: int, bias_init: float) -> None:
        super().__init__()
        self.lin = nn.Linear(2 * dim + 1, dim)
        nn.init.zeros_(self.lin.weight)
        nn.init.constant_(self.lin.bias, bias_init)

    def forward(self, h2: Tensor, h1: Tensor, c_hat: Tensor) -> Tensor:
        return torch.sigmoid(self.lin(torch.cat([h2, h1, c_hat[:, None]], dim=1)))


class CrossAttention(nn.Module):
    """One bidirectional cross-attention exchange between two token streams (F2)."""

    def __init__(self, width: int, heads: int = 12) -> None:
        super().__init__()
        self.ln_a, self.ln_b = nn.LayerNorm(width), nn.LayerNorm(width)
        self.a_from_b = nn.MultiheadAttention(width, heads, batch_first=True)
        self.b_from_a = nn.MultiheadAttention(width, heads, batch_first=True)
        for m in (self.a_from_b, self.b_from_a):  # start as identity: zero output projection
            nn.init.zeros_(m.out_proj.weight)
            nn.init.zeros_(m.out_proj.bias)

    def forward(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        na, nb = self.ln_a(a), self.ln_b(b)
        return a + self.a_from_b(na, nb, nb, need_weights=False)[0], b + self.b_from_a(nb, na, na, need_weights=False)[0]


def _vit_tokens(vit: nn.Module, x: Tensor, blocks: slice) -> Tensor:
    tr = vit.transformer
    if not getattr(tr, "batch_first", True):
        x = x.transpose(0, 1)
    for r in tr.resblocks[blocks]:
        x = r(x)
    if not getattr(tr, "batch_first", True):
        x = x.transpose(0, 1)
    return x


def _vit_head(vit: nn.Module, x: Tensor) -> Tensor:
    pooled, _ = vit._pool(x)
    return pooled @ vit.proj if vit.proj is not None else pooled


class MultiSourceEncoder(nn.Module):
    """Image side of block B. `forward` returns (embedding, aux) with aux = {alpha, h_s1, h_s2, c_hat}."""

    def __init__(self, mode: str, s2_visual: nn.Module, s2_preprocess, radar: nn.Module | None = None,
                 dim: int = 512, gate_bias: float = 4.0, cloud_threshold_dn: float = 2000.0,
                 mid_block: int = 8, s2_trainable: bool = False) -> None:
        super().__init__()
        if mode not in {"s2_only", "s1_only", "late", "early", "mid"}:
            raise ValueError(f"unknown fusion mode {mode!r}")
        self.mode, self.thr, self.k = mode, cloud_threshold_dn, mid_block
        # s2_trainable: capacity-matched optical reference (fine-tune the optical ViT like the radar tower).
        # The caller re-enables its gradients after building the prompt learner, which freezes all of CLIP.
        self.s2_trainable = s2_trainable
        self.s2 = s2_visual.eval()
        for q in self.s2.parameters():
            q.requires_grad_(False)
        self.pre = s2_preprocess
        self.radar = radar
        self.gate = Gate(dim, gate_bias) if mode in {"late", "mid"} else None
        self.absent = nn.Parameter(torch.zeros(dim)) if mode in {"late", "mid"} else None
        if mode == "early":
            self.vit = _with_conv1(s2_visual, 12, keep=10)
            for q in self.vit.parameters():
                q.requires_grad_(False)
            self.vit.conv1.weight.requires_grad_(True)
        if mode == "mid":
            self.xattn = CrossAttention(s2_visual.conv1.weight.shape[0])

    def _optical(self, s2_raw: Tensor) -> Tensor:
        if self.s2_trainable:
            return self.s2(self.pre(s2_raw))
        with torch.no_grad():
            return self.s2(self.pre(s2_raw))

    def forward(self, s2_raw: Tensor | None, s1_norm: Tensor, s1_db: Tensor, drop_s2: Tensor | None = None):
        """s2_raw (B,12,H,W) DN or None (optical absent); s1_norm z-scored; s1_db raw dB (option B)."""
        b = s1_norm.shape[0]
        aux: dict = {}
        if self.mode == "s2_only":
            return F.normalize(self._optical(s2_raw).float(), dim=-1), aux
        radar_in = s1_db if isinstance(self.radar, RadarTowerB) else s1_norm
        if self.mode == "s1_only":
            return F.normalize(self.radar(radar_in).float(), dim=-1), aux
        if self.mode == "early":
            x = torch.cat([self.pre(s2_raw), _resize(s1_norm)], dim=1)
            return F.normalize(self.vit(x).float(), dim=-1), aux

        if self.mode == "late":
            h1 = F.normalize(self.radar(radar_in).float(), dim=-1)
            h2 = None if s2_raw is None else F.normalize(self._optical(s2_raw).float(), dim=-1)
        else:  # mid: optical stream frozen up to block k, radar stream trainable
            r = self.radar.vit
            t1 = _vit_tokens(r, r._embeds(_resize(s1_norm)), slice(0, self.k))
            if s2_raw is None:
                h2 = None
                h1 = F.normalize(_vit_head(r, _vit_tokens(r, t1, slice(self.k, None))).float(), dim=-1)
            else:
                with torch.no_grad():
                    t2 = _vit_tokens(self.s2, self.s2._embeds(self.pre(s2_raw)), slice(0, self.k))
                t2, t1 = self.xattn(t2, t1)
                h2 = F.normalize(_vit_head(self.s2, _vit_tokens(self.s2, t2, slice(self.k, None))).float(), dim=-1)
                h1 = F.normalize(_vit_head(r, _vit_tokens(r, t1, slice(self.k, None))).float(), dim=-1)

        c_hat = torch.ones(b, device=h1.device) if s2_raw is None else cloud_estimate(s2_raw, self.thr)
        if h2 is None:
            h2 = self.absent.expand(b, -1)
        if drop_s2 is not None and drop_s2.any():
            h2 = torch.where(drop_s2[:, None], self.absent.expand(b, -1), h2)
            c_hat = torch.where(drop_s2, torch.ones_like(c_hat), c_hat)
        alpha = self.gate(h2, h1, c_hat)
        aux.update(alpha=alpha, h_s1=h1, h_s2=h2, c_hat=c_hat)
        return F.normalize(alpha * h2 + (1 - alpha) * h1, dim=-1), aux
