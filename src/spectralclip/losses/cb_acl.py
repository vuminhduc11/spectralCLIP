"""Class-Balanced Asymmetric Contrastive Loss (CB-ACL) — SpectralCLIP Contribution 3.

CB-ACL is a multi-label image–text contrastive loss that combines three
complementary mechanisms tailored to long-tailed remote sensing:

1. **Effective-Number class re-weighting** (Cui et al., CVPR 2019) — boosts
   the gradient contribution of tail classes without going to the full
   inverse-frequency extreme.

2. **Asymmetric Loss focusing** (Ben-Baruch et al., ICCV 2021) — suppresses
   easy negatives more aggressively than easy positives, which matters when
   most images label fewer than 5 of 19 possible classes.

3. **Class-aware temperature** — each class gets its own (learnable)
   temperature; tail classes are initialised with a softer (larger)
   temperature so the model is not penalised for hedging when positive
   samples are rare. This is the contrastive analogue of logit adjustment
   (Menon et al., ICLR 2021) applied to multi-label CLIP-style training.

The closest published works are LM-CLIP (IEEE Access 2025) and CapNet
(arxiv:2511.20641, Nov 2025), which combine pairs of these mechanisms on
natural-image multi-label benchmarks. CB-ACL is — to the best of our
literature review — the first published combination of all three applied to
remote-sensing multi-label contrastive learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from spectralclip.losses.cb_loss import class_balanced_weights


@dataclass
class CBACLConfig:
    beta: float = 0.9999
    gamma_pos: float = 0.0
    gamma_neg: float = 4.0
    clip_neg: float = 0.05
    base_temperature: float = 0.07
    temperature_offset_scale: float = 0.03
    learnable_temperature: bool = True
    class_aware_temperature: bool = True
    margin_scale: float = 0.0
    margin_mode: str = "all"          # "all" (balanced-sigmoid) | "positive" (LDAM-style)
    eps: float = 1e-8


class ClassBalancedAsymmetricContrastiveLoss(nn.Module):
    """Multi-label contrastive loss with class-balanced, asymmetric, class-aware-temperature design.

    Forward pass receives L2-normalised image embeddings ``image_features``
    of shape ``(B, D)``, L2-normalised class prompt embeddings
    ``text_features`` of shape ``(C, D)``, and a binary multi-label target
    ``(B, C)``.

    Per-class logits are
    ``logits[:, c] = (image_features @ text_features.T)[:, c] / tau_c``.

    With ``tau_c`` initialised from the frequency of class ``c``:

        ``tau_c = base_temperature + temperature_offset_scale * log(max_freq / freq_c)``

    so the *tail* classes get a softer (larger) temperature. When
    ``learnable_temperature=True`` we parameterise it as ``log(1 / tau_c)``
    (matching the OpenAI CLIP convention).

    Per-element ASL focusing weights are applied identically to ``AsymmetricLoss``
    but with the additional per-class scaling ``class_balanced_weights``.
    """

    def __init__(
        self,
        class_frequencies: Tensor | Sequence[float],
        beta: float = 0.9999,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip_neg: float = 0.05,
        base_temperature: float = 0.07,
        temperature_offset_scale: float = 0.03,
        learnable_temperature: bool = True,
        class_aware_temperature: bool = True,
        margin_scale: float = 0.0,
        margin_mode: str = "all",
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unknown reduction '{reduction}'.")
        if margin_mode not in {"all", "positive"}:
            raise ValueError(f"margin_mode must be 'all' or 'positive', got {margin_mode!r}.")
        self.cfg = CBACLConfig(
            beta=beta,
            gamma_pos=gamma_pos,
            gamma_neg=gamma_neg,
            clip_neg=clip_neg,
            base_temperature=base_temperature,
            temperature_offset_scale=temperature_offset_scale,
            learnable_temperature=learnable_temperature,
            class_aware_temperature=class_aware_temperature,
            margin_scale=margin_scale,
            margin_mode=margin_mode,
            eps=eps,
        )
        self.reduction = reduction

        freq = torch.as_tensor(class_frequencies, dtype=torch.float64)
        if (freq <= 0).any():
            # Avoid -inf / nan from log of zero-frequency classes.
            freq = torch.where(freq > 0, freq, torch.ones_like(freq))
        weights = class_balanced_weights(freq, beta=beta, normalise=True)
        self.register_buffer("class_weights", weights)

        # Class-aware logit MARGIN (logit adjustment / balanced-sigmoid, done in
        # the *correct* direction for long-tail -- the replacement for the
        # class-aware-temperature mechanism that Ablation 2 showed was backwards).
        # margin_c = margin_scale * log(max_freq / freq_c) >= 0, larger for rarer
        # classes. In forward we SUBTRACT it from the per-class logit, so a
        # positive of a rare class must drive its similarity higher to overcome
        # the shift -> a stronger training gradient exactly where it is needed.
        # margin_scale=0 (default) reproduces the no-margin behaviour. The margin
        # is an additive per-class constant, so it leaves per-class eval ranking
        # (and therefore per-class AP) unchanged -- it acts purely through the
        # training gradient, like the temperature it replaces.
        max_freq = freq.max()
        class_margin = (margin_scale * torch.log(max_freq / freq)).to(torch.float32)  # (C,)
        self.register_buffer("class_margin", class_margin)

        # Temperature initialisation, stored as log(1/tau) to match OpenAI CLIP.
        #   class_aware_temperature=True  -> one temperature PER CLASS, with tail
        #     classes initialised softer (larger tau) via the frequency offset.
        #     This is Contribution 3's class-aware-temperature mechanism.
        #   class_aware_temperature=False -> a SINGLE shared scalar temperature
        #     at base_temperature (the standard CLIP / InfoNCE behaviour). Used
        #     as the "class-temp OFF" arm of the Ablation-2 factorial.
        if class_aware_temperature:
            max_freq = freq.max()
            tau = base_temperature + temperature_offset_scale * torch.log(max_freq / freq)
            log_inv_tau = torch.log(1.0 / tau).to(torch.float32)  # (C,)
        else:
            log_inv_tau = torch.log(torch.tensor(1.0 / base_temperature)).to(torch.float32)  # scalar
        if learnable_temperature:
            self.log_inv_tau = nn.Parameter(log_inv_tau)
        else:
            self.register_buffer("log_inv_tau", log_inv_tau)

        self.num_classes = int(freq.numel())

    @property
    def temperatures(self) -> Tensor:
        """Current per-class temperature τ_c."""
        return torch.exp(-self.log_inv_tau)

    def forward(
        self,
        image_features: Tensor,
        text_features: Tensor,
        targets: Tensor,
    ) -> Tensor:
        if image_features.shape[-1] != text_features.shape[-1]:
            raise ValueError("image_features and text_features must share the embedding dimension.")
        if text_features.shape[0] != self.num_classes:
            raise ValueError(
                f"text_features has {text_features.shape[0]} classes but the loss was "
                f"initialised with {self.num_classes}."
            )
        if targets.shape != (image_features.shape[0], text_features.shape[0]):
            raise ValueError(
                f"targets must have shape (B, C)=({image_features.shape[0]}, "
                f"{text_features.shape[0]}); got {tuple(targets.shape)}."
            )

        # Per-class logits with class-aware temperature.
        sim = image_features @ text_features.t()  # (B, C)
        logit_scale = torch.exp(self.log_inv_tau)  # (C,)
        logits = sim * logit_scale.unsqueeze(0)

        targets = targets.to(logits.dtype)

        # Class-aware logit margin: shift the logit down by margin_c (>=0, larger
        # for rarer classes) so rare-class positives need a higher similarity to
        # be satisfied. No-op when margin_scale=0.
        #   margin_mode="all"      -> shift every logit of class c (balanced-
        #     sigmoid). Strong tail signal but inflates rare-class absolute
        #     similarity, degrading cross-class calibration (micro mAP).
        #   margin_mode="positive" -> shift ONLY the positive entries (LDAM-
        #     style enforced margin). Negatives -- which set the cross-class
        #     ranking -- are untouched, so micro is preserved while rare-class
        #     positives still get the stronger gradient.
        if self.cfg.margin_scale != 0.0:
            margin = self.class_margin.unsqueeze(0)  # (1, C)
            if self.cfg.margin_mode == "positive":
                logits = logits - margin * targets
            else:
                logits = logits - margin
        prob_pos = logits.sigmoid()
        prob_neg = 1.0 - prob_pos
        if self.cfg.clip_neg > 0:
            prob_neg = (prob_neg + self.cfg.clip_neg).clamp(max=1.0)

        log_pos = torch.log(prob_pos.clamp(min=self.cfg.eps))
        log_neg = torch.log(prob_neg.clamp(min=self.cfg.eps))

        # Asymmetric focusing factor: (1 - pt)^gamma where pt is the probability
        # of the correct class.
        pt = prob_pos * targets + prob_neg * (1.0 - targets)
        asym_gamma = (
            self.cfg.gamma_pos * targets + self.cfg.gamma_neg * (1.0 - targets)
        )
        focusing = torch.pow(1.0 - pt, asym_gamma)

        loss = -focusing * (targets * log_pos + (1.0 - targets) * log_neg)

        # Class-balanced re-weighting (broadcast over batch).
        loss = loss * self.class_weights.unsqueeze(0)

        if self.reduction == "mean":
            # Mean over batch and classes — keeps the magnitude on the same
            # scale as the InfoNCE baseline.
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
