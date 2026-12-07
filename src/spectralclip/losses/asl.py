"""Asymmetric Loss for multi-label classification (Ben-Baruch et al., ICCV 2021).

The loss decouples the focusing parameter for positive (``gamma_pos``) and
negative (``gamma_neg``) samples so that easy negatives are suppressed harder
than easy positives — useful when each image carries only a handful of
positive labels out of many possible classes.

Reference implementation: https://github.com/Alibaba-MIIL/ASL
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class AsymmetricLossConfig:
    gamma_pos: float = 0.0
    gamma_neg: float = 4.0
    clip: float = 0.05  # negative probability margin (m in the paper)
    eps: float = 1e-8


class AsymmetricLoss(nn.Module):
    """Multi-label Asymmetric Loss with a probability shift on the negative side."""

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unknown reduction '{reduction}'.")
        self.cfg = AsymmetricLossConfig(
            gamma_pos=gamma_pos, gamma_neg=gamma_neg, clip=clip, eps=eps
        )
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Compute the asymmetric loss.

        Args:
            logits: pre-sigmoid scores ``(N, C)``.
            targets: binary multi-label targets ``(N, C)``.
        """
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits {tuple(logits.shape)} and targets {tuple(targets.shape)} must match."
            )

        targets = targets.to(logits.dtype)
        prob = logits.sigmoid()
        prob_pos = prob
        prob_neg = 1.0 - prob

        # Probability shifting on the negative side suppresses very confident
        # mislabelled negatives (Ben-Baruch et al. 2021, eq. 4).
        if self.cfg.clip > 0:
            prob_neg = (prob_neg + self.cfg.clip).clamp(max=1.0)

        log_pos = torch.log(prob_pos.clamp(min=self.cfg.eps))
        log_neg = torch.log(prob_neg.clamp(min=self.cfg.eps))

        loss_pos = targets * log_pos
        loss_neg = (1.0 - targets) * log_neg

        # Asymmetric focusing.
        if self.cfg.gamma_pos > 0 or self.cfg.gamma_neg > 0:
            pt_pos = prob_pos * targets
            pt_neg = prob_neg * (1.0 - targets)
            pt = pt_pos + pt_neg
            asym_gamma = (
                self.cfg.gamma_pos * targets + self.cfg.gamma_neg * (1.0 - targets)
            )
            focusing = torch.pow(1.0 - pt, asym_gamma)
        else:
            focusing = torch.ones_like(loss_pos)

        loss = -focusing * (loss_pos + loss_neg)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
