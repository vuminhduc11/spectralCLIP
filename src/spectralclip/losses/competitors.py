"""Competitor long-tailed multi-label losses, re-implemented on our backbone.

These are faithful re-implementations of the published losses that Contribution
3 must be compared against, wrapped to the SpectralCLIP contrastive signature
``forward(image_features, text_features, targets)`` so they drop into the same
trainer / ablation harness as :mod:`spectralclip.losses.cb_acl`. Each computes
per-class logits ``scale * (image_features @ text_features.T)`` with a
(learnable) temperature, then applies the published loss on those logits.

Implemented:

- :class:`DistributionBalancedLoss` -- Distribution-Balanced Loss (Wu et al.,
  ECCV 2020 Spotlight; https://github.com/wutong16/DistributionBalancedLoss).
  Re-balanced weighting + negative-tolerant regularization + class-balanced
  focal term. This is also the loss family used by CapNet (arxiv:2511.20641),
  whose contribution is architectural (GCN label propagation) on top of a
  distribution-balanced focal loss -- so this row stands in for both.

- :class:`BalancedAsymmetricLoss` -- the Balanced Asymmetric Loss (BAL) of
  LM-CLIP (Timmermann et al., IEEE Access 2025;
  https://github.com/damilab/lm-clip). ASL with a positive focusing term
  (gamma_pos=1) and max-logit normalisation, which is what "emphasises the
  gradients of rare, uncertain positives".

Hyperparameter defaults follow each paper's reference implementation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _logit_scale_param(base_temperature: float, learnable: bool) -> nn.Parameter | Tensor:
    log_inv_tau = torch.log(torch.tensor(1.0 / base_temperature))
    return nn.Parameter(log_inv_tau) if learnable else log_inv_tau


class DistributionBalancedLoss(nn.Module):
    """Distribution-Balanced Loss (Wu et al., ECCV 2020) on contrastive logits.

    Faithful to the official ResampleLoss: rebalance weighting
    ``w = sigmoid(map_beta * (pos_weight - map_gamma)) + map_alpha`` with
    ``pos_weight = freq_inv / repeat_rate``; negative-tolerant regularization
    that adds a per-class ``init_bias`` and scales negative logits/weights by
    ``neg_scale``; and a class-balanced focal term (gamma=2, balance_param=2).

    Args mirror the paper's defaults. ``class_frequencies`` is the per-class
    positive count on the train split and ``train_num`` the number of training
    images (both needed for the rebalance weight and init_bias).
    """

    def __init__(
        self,
        class_frequencies: Tensor | Sequence[float],
        train_num: int,
        map_alpha: float = 10.0,
        map_beta: float = 0.2,
        map_gamma: float = 0.1,
        neg_scale: float = 5.0,
        init_bias: float = 0.1,
        focal_gamma: float = 2.0,
        balance_param: float = 2.0,
        base_temperature: float = 0.07,
        learnable_temperature: bool = True,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unknown reduction '{reduction}'.")
        self.map_alpha, self.map_beta, self.map_gamma = map_alpha, map_beta, map_gamma
        self.neg_scale = neg_scale
        self.focal_gamma, self.balance_param = focal_gamma, balance_param
        self.eps, self.reduction = eps, reduction

        freq = torch.as_tensor(class_frequencies, dtype=torch.float64)
        freq = torch.where(freq > 0, freq, torch.ones_like(freq))
        self.num_classes = int(freq.numel())
        self.register_buffer("freq_inv", (1.0 / freq).to(torch.float32))

        # Per-class negative-tolerant bias: rare classes get a large negative
        # prior bias. init_bias_c = -log(N/freq_c - 1) * init_bias / neg_scale.
        ratio = (float(train_num) / freq - 1.0).clamp(min=1e-6)
        nt_bias = (-torch.log(ratio) * init_bias / neg_scale).to(torch.float32)
        self.register_buffer("init_bias", nt_bias)

        self.log_inv_tau = _logit_scale_param(base_temperature, learnable_temperature)

    def _rebalance_weight(self, targets: Tensor) -> Tensor:
        # repeat_rate per sample = sum over its positive classes of freq_inv.
        repeat_rate = (targets * self.freq_inv.unsqueeze(0)).sum(dim=1, keepdim=True)
        repeat_rate = repeat_rate.clamp(min=self.eps)
        pos_weight = self.freq_inv.unsqueeze(0) / repeat_rate            # (B, C)
        return torch.sigmoid(self.map_beta * (pos_weight - self.map_gamma)) + self.map_alpha

    def forward(self, image_features: Tensor, text_features: Tensor, targets: Tensor) -> Tensor:
        if text_features.shape[0] != self.num_classes:
            raise ValueError(
                f"text_features has {text_features.shape[0]} classes but loss expects {self.num_classes}."
            )
        targets = targets.to(image_features.dtype)
        logits = (image_features @ text_features.t()) * torch.exp(self.log_inv_tau)

        weight = self._rebalance_weight(targets)                         # (B, C)

        # Negative-tolerant regularization: per-class bias + asymmetric scaling
        # of the negative logits and their weights.
        logits = logits + self.init_bias.unsqueeze(0)
        logits = logits * (1.0 - targets) * self.neg_scale + logits * targets
        weight = weight / self.neg_scale * (1.0 - targets) + weight * targets

        # Class-balanced focal BCE.
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)                                            # prob of the correct label
        loss = self.balance_param * torch.pow(1.0 - pt, self.focal_gamma) * bce * weight

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class BalancedAsymmetricLoss(nn.Module):
    """Balanced Asymmetric Loss (LM-CLIP, Timmermann et al., IEEE Access 2025).

    ASL with a positive focusing term (gamma_pos=1, vs plain ASL's 0) and
    max-logit normalisation ``x / x.max()`` before the sigmoid, which is the
    "balanced" adaptation that emphasises rare, uncertain positives. Contrastive
    signature; the auxiliary contrastive regulariser in the paper is omitted --
    this is the classification loss that is the method's headline.
    """

    def __init__(
        self,
        gamma_pos: float = 1.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        base_temperature: float = 0.07,
        learnable_temperature: bool = True,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unknown reduction '{reduction}'.")
        self.gamma_pos, self.gamma_neg, self.clip = gamma_pos, gamma_neg, clip
        self.eps, self.reduction = eps, reduction
        self.log_inv_tau = _logit_scale_param(base_temperature, learnable_temperature)

    def forward(self, image_features: Tensor, text_features: Tensor, targets: Tensor) -> Tensor:
        targets = targets.to(image_features.dtype)
        x = (image_features @ text_features.t()) * torch.exp(self.log_inv_tau)

        # Max-logit normalisation (LM-CLIP): scale the logits by their max so the
        # sigmoid operates in a compressed, batch-relative range.
        x_max = x.max().clamp(min=self.eps)
        x_norm = x / x_max

        xs_pos = torch.sigmoid(x_norm)
        xs_neg = 1.0 - xs_pos
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))

        pt0 = xs_pos * targets
        pt1 = xs_neg * (1.0 - targets)
        w_pos = torch.pow(1.0 - pt0, self.gamma_pos * targets)
        w_neg = torch.pow(1.0 - pt1, self.gamma_neg * (1.0 - targets))
        loss = -(los_pos * w_pos + los_neg * w_neg)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
