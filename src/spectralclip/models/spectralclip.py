"""SpectralCLIP -- the full model that ties Contributions 1, 2, 3 together.

Phase 2 lands the minimum viable model: a frozen MS-CLIP image encoder, the
:class:`SpectralPromptLearner` (Contribution 2), and a learnable temperature
that mirrors CLIP's ``logit_scale``. Contribution 1 (multi-resolution
Spectral Patch Embedding) and Contribution 3 (CB-ACL loss) plug in here
without changing the public interface:

  - To swap in the Spectral Patch Embedding, replace ``image_encoder`` with
    a module that takes a 12-band stack and emits a (B, embed_dim) feature.
  - The CB-ACL loss consumes ``forward(image_12)`` logits and the binary
    target tensor, so the wrapper does not need to know about it.

The wrapper deliberately does NOT call ``MSCLIPBundle.image_preprocess``
inside its own ``encode_image`` -- preprocessing (band selection + resize +
normalisation) is the data pipeline's job. Keeping the wrapper
preprocess-free means the same module accepts MS-CLIP-ready 10-band
tensors today and will accept the SPE-aware 12-band tensors next phase
without an API change.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from spectralclip.models.msclip_loader import MSCLIPBundle
from spectralclip.models.spectral_text_encoder import SpectralPromptLearner


class SpectralCLIP(nn.Module):
    """The SpectralCLIP model: image encoder + spectral-text prompt learner + temperature.

    Args:
        image_encoder: any module exposing ``encode_image(image) -> (B, embed_dim)``.
            For Phase 2 this is the inner open_clip CLIP from
            :class:`MSCLIPBundle.model`; later phases may replace it with the
            multi-resolution Spectral Patch Embedding model.
        prompt_learner: the Contribution 2 module returning
            ``(num_classes, embed_dim)`` text embeddings.
        logit_scale_init: initial value of ``log(1/tau)``. The default
            matches the CLIP / MS-CLIP convention of starting at
            ``log(100) ≈ 4.6052``.
        learnable_logit_scale: when True the temperature is learnt jointly
            with the prompt learner; when False it stays frozen at the init.

    The forward pass returns ``(B, num_classes)`` logits ready for either
    BCE / focal / asymmetric / CB-ACL losses.
    """

    def __init__(
        self,
        image_encoder: nn.Module,
        prompt_learner: SpectralPromptLearner,
        logit_scale_init: float = 4.6052,
        learnable_logit_scale: bool = True,
    ) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.prompt_learner = prompt_learner

        # Store log-space so the optimiser sees gradients on the full real line.
        # exp(4.6052) ~= 100, matching CLIP's published init.
        scale = torch.tensor(float(logit_scale_init))
        if learnable_logit_scale:
            self.logit_scale = nn.Parameter(scale)
        else:
            self.register_buffer("logit_scale", scale)

    # -------------------------------------------------------- factory helper

    @classmethod
    def from_bundle(
        cls,
        bundle: MSCLIPBundle,
        prompt_learner: SpectralPromptLearner,
        learnable_logit_scale: bool = True,
    ) -> "SpectralCLIP":
        """Convenience constructor that uses :class:`MSCLIPBundle.model` as
        the image encoder and seeds ``logit_scale`` from the bundle.

        The bundle's preprocessed (band selection + normalise + resize) call
        is the dataloader's responsibility; this wrapper assumes the caller
        has already done that.
        """
        import math
        log_init = math.log(max(bundle.logit_scale, 1e-6))
        return cls(
            image_encoder=bundle.model,
            prompt_learner=prompt_learner,
            logit_scale_init=log_init,
            learnable_logit_scale=learnable_logit_scale,
        )

    # ----------------------------------------------------------- core API

    def encode_image(self, image: Tensor) -> Tensor:
        """Return L2-normalised image embeddings of shape (B, embed_dim)."""
        feat = self.image_encoder.encode_image(image)
        return F.normalize(feat, dim=-1)

    def encode_text(self) -> Tensor:
        """Return L2-normalised class text embeddings of shape (num_classes, embed_dim).

        The prompt learner normalises by default; we don't double-normalise.
        """
        txt = self.prompt_learner()
        if not self.prompt_learner.cfg.normalize_output:
            txt = F.normalize(txt, dim=-1)
        return txt

    def forward(self, image: Tensor) -> Tensor:
        """Return per-class logits of shape (B, num_classes).

        Computes ``logit_scale.exp() * (image @ text.T)`` so downstream
        losses can apply sigmoid / BCE-with-logits / asymmetric directly.
        """
        img = self.encode_image(image)
        txt = self.encode_text()
        return self.logit_scale.exp() * (img @ txt.T)

    # ---------------------------------------------------- optimiser helpers

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only parameters with ``requires_grad=True``.

        Useful when wiring an optimiser in Stage 1 (only the prompt learner's
        ``ctx`` + optionally ``logit_scale``) or Stage 2 (everything).
        """
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_groups(self, ctx_lr: float, scale_lr: float | None = None,
                         backbone_lr: float | None = None) -> list[dict]:
        """Per-parameter-group config for optimisers that want different LRs.

        Groups (only the groups with at least one trainable parameter are
        emitted):
          - ``ctx``: the learnable prompt context.
          - ``logit_scale``: the temperature, if it is a Parameter.
          - ``backbone``: image encoder + frozen-or-not text encoder
            parameters.
        """
        groups: list[dict] = []
        ctx_params = [self.prompt_learner.ctx]
        if any(p.requires_grad for p in ctx_params):
            groups.append({"params": ctx_params, "lr": ctx_lr, "name": "ctx"})

        if isinstance(self.logit_scale, nn.Parameter) and self.logit_scale.requires_grad:
            lr = scale_lr if scale_lr is not None else ctx_lr
            groups.append({"params": [self.logit_scale], "lr": lr, "name": "logit_scale"})

        backbone_params = [
            p for n, p in self.named_parameters()
            if p.requires_grad and n not in {"logit_scale"}
            and not n.startswith("prompt_learner.ctx")
        ]
        if backbone_params:
            lr = backbone_lr if backbone_lr is not None else ctx_lr
            groups.append({"params": backbone_params, "lr": lr, "name": "backbone"})

        return groups

    def extra_repr(self) -> str:
        sc = self.logit_scale.detach()
        return (
            f"num_classes={self.prompt_learner.num_classes}, "
            f"num_ctx={self.prompt_learner.num_ctx}, "
            f"logit_scale=exp({sc.item():.3f})~={sc.exp().item():.1f}, "
            f"logit_scale_learnable={isinstance(self.logit_scale, nn.Parameter)}"
        )


# ----------------------------------------------------- module convenience

def freeze_module(m: nn.Module, frozen: bool = True) -> None:
    """Set requires_grad on every parameter of `m`. Sugar for trainer code."""
    for p in m.parameters():
        p.requires_grad_(not frozen)


def count_parameters(params: Iterable[nn.Parameter]) -> int:
    return sum(int(p.numel()) for p in params)
