"""Multi-label adaptation of InfoNCE used as a baseline for the CB-ACL loss.

In a multi-label setting we cannot use the standard image-to-text softmax-CE
because each image may align with several class prompts. We fall back to a
per-class BCE over the cosine-similarity logits — this is the implicit
contrastive baseline used by MS-CLIP and RemoteCLIP when evaluating
multi-label datasets.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MultiLabelInfoNCE(nn.Module):
    """Per-class BCE on cosine-similarity logits with a (learnable) temperature.

    The default temperature 0.07 matches the OpenAI CLIP initialisation.
    Setting ``learnable_temperature=True`` mirrors the CLIP convention of
    parameterising it as ``log(1 / tau)``.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        learnable_temperature: bool = False,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unknown reduction '{reduction}'.")
        self.reduction = reduction
        if learnable_temperature:
            # log(1/temperature) initialisation — standard CLIP practice.
            self.logit_scale = nn.Parameter(torch.tensor(1.0 / temperature).log())
        else:
            self.register_buffer("logit_scale", torch.tensor(1.0 / temperature).log())

    def temperature(self) -> Tensor:
        return torch.exp(-self.logit_scale)

    def forward(
        self,
        image_features: Tensor,
        text_features: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """Compute the loss.

        Args:
            image_features: ``(B, D)`` L2-normalised image embeddings.
            text_features: ``(C, D)`` L2-normalised class prompt embeddings.
            targets: ``(B, C)`` binary multi-label targets.
        """
        if image_features.shape[-1] != text_features.shape[-1]:
            raise ValueError("image_features and text_features must share the embedding dimension.")
        if targets.shape != (image_features.shape[0], text_features.shape[0]):
            raise ValueError(
                f"targets must have shape (B={image_features.shape[0]}, C={text_features.shape[0]}); "
                f"got {tuple(targets.shape)}."
            )

        logits = image_features @ text_features.t()
        logits = logits * self.logit_scale.exp()
        loss = F.binary_cross_entropy_with_logits(
            logits, targets.to(logits.dtype), reduction="none"
        )
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
