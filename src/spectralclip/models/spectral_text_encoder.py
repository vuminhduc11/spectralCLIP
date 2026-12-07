"""Contribution 2 -- Spectral-Text Prompt Learning module.

Each of the 19 reBEN classes carries a hand-crafted spectral fingerprint
(NDVI / NDWI / NDBI / SWIR ranges) in
:mod:`spectralclip.prompts.reben_classes`, and that fingerprint already
gives a frozen CLIP text encoder a stronger class embedding than the bare
class name does. The Spectral-Text Prompt module sits on top of that:

  - The hand-crafted spectral prompt provides the *fixed* textual signal
    (e.g. "A Sentinel-2 satellite image of Coniferous forest with persistently
    high NDVI year-round and very low SWIR1.").
  - A per-class table of learnable context tokens, shape
    ``(num_classes, num_ctx, transformer_width)``, sits just after the
    [SOT] token. It is initialised to small Gaussian noise (CoOp default)
    or to the token-embedding of an initialiser phrase (e.g. ``"a
    spectral remote-sensing image of"``), and is the only thing trained
    in Stage 1.

This mirrors DualCoOp (NeurIPS 2022) and LMPT (ACL 2024), with the
difference that the *context that is learnt* is conditioned on the
spectral profile rather than just the class name. The forward pass runs
the CLIP text transformer end-to-end so the spectral semantics propagate
through every layer instead of being squashed at the final projection.

The module is backbone-agnostic as long as the CLIP-style text encoder
exposes ``token_embedding``, ``positional_embedding``, ``transformer``,
``ln_final``, ``text_projection`` and ``attn_mask`` -- this is the
open_clip convention used by Llama3-MS-CLIP, OpenAI CLIP, RemoteCLIP and
similar models.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class SpectralPromptConfig:
    """All knobs the SpectralPromptLearner cares about. Defaults follow CoOp."""

    num_ctx: int = 4                # number of learnable tokens per class
    ctx_init_std: float = 0.02       # Gaussian init std when no init phrase
    ctx_init_phrase: str | None = None  # if set, init ctx from this phrase's token embeddings
    freeze_backbone: bool = True     # set False for Stage-2 end-to-end fine-tune
    normalize_output: bool = True    # L2 normalise the final text embeddings


class SpectralPromptLearner(nn.Module):
    """Learnable spectral prompts on top of a frozen CLIP-style text encoder.

    Args:
        clip_text_backbone: a CLIP-style nn.Module exposing ``token_embedding``,
            ``positional_embedding``, ``transformer``, ``ln_final``,
            ``text_projection`` and ``attn_mask``. The whole open_clip CLIP
            model (e.g. the inner model from `MSCLIPBundle.model`) works.
        tokenizer: callable that maps ``list[str] -> LongTensor (N, T)``,
            using the same vocabulary as ``clip_text_backbone``. open_clip's
            ``get_tokenizer(...)`` output is the expected shape.
        class_prompts: one prompt per class (hand-crafted spectral or the
            simple "A satellite image of {class}" fallback). The placeholder
            for the learnable context is prepended automatically.
        config: see :class:`SpectralPromptConfig`.

    Forward returns a tensor of shape ``(num_classes, embed_dim)`` with the
    text embeddings the image encoder should match against. Set
    ``config.normalize_output=False`` if you want to apply the temperature
    scaling yourself downstream.
    """

    def __init__(
        self,
        clip_text_backbone: nn.Module,
        tokenizer: Callable[[Sequence[str]], Tensor],
        class_prompts: Sequence[str],
        config: SpectralPromptConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or SpectralPromptConfig()
        self.clip = clip_text_backbone
        self.num_classes = len(class_prompts)
        if self.num_classes == 0:
            raise ValueError("class_prompts must contain at least one prompt.")
        self.num_ctx = self.cfg.num_ctx

        # Tokenize the class prompts WITH a placeholder prefix of `num_ctx`
        # tokens. We use single-letter placeholders separated by spaces so the
        # BPE tokenizer emits one token per placeholder reliably; the *content*
        # of these tokens does not matter because we overwrite their
        # embeddings with self.ctx at every forward pass.
        #
        # A class may carry several sentences (e.g. several spectral
        # descriptions); they share the class's context and their embeddings
        # are averaged, eq. (1.75). A plain string is a one-sentence class.
        sentences, group = [], []
        for c, p in enumerate(class_prompts):
            for s in ([p] if isinstance(p, str) else list(p)):
                sentences.append(s)
                group.append(c)
        self.grouped = len(sentences) != self.num_classes
        placeholder = " ".join(["X"] * self.num_ctx)
        prompts_with_prefix = [f"{placeholder} {p}" for p in sentences]
        tokens = tokenizer(prompts_with_prefix)
        if tokens.dim() != 2 or tokens.shape[0] != len(sentences):
            raise ValueError(
                f"tokenizer returned shape {tuple(tokens.shape)}; expected "
                f"({len(sentences)}, context_length)."
            )
        self.register_buffer("tokens", tokens, persistent=False)
        self.register_buffer("group", torch.tensor(group), persistent=False)

        # Sanity-check the placeholder really produced `num_ctx` distinct
        # tokens after [SOT]. The tokenizer keeps [SOT] at index 0, then
        # emits one BPE token per "X" placeholder.
        if tokens.shape[1] < 1 + self.num_ctx + 1:
            raise ValueError(
                f"Tokenized prompts are too short ({tokens.shape[1]}) to fit "
                f"[SOT] + {self.num_ctx} context tokens + content + [EOT]. "
                "Reduce num_ctx or shorten the class prompts."
            )

        # Allocate the learnable context table.
        token_embed_dim = self._infer_token_embed_dim()
        ctx = torch.empty(self.num_classes, self.num_ctx, token_embed_dim)
        if self.cfg.ctx_init_phrase is None:
            nn.init.normal_(ctx, std=self.cfg.ctx_init_std)
        else:
            init = self._init_ctx_from_phrase(tokenizer, self.cfg.ctx_init_phrase)
            ctx[:] = init  # broadcast (num_ctx, D) across classes
        self.ctx = nn.Parameter(ctx)

        if self.cfg.freeze_backbone:
            for p in self.clip.parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------------ utils

    def _infer_token_embed_dim(self) -> int:
        if not hasattr(self.clip, "token_embedding"):
            raise AttributeError(
                "clip_text_backbone is missing `token_embedding`; pass an "
                "open_clip CLIP model (or a compatible wrapper)."
            )
        emb: nn.Embedding = self.clip.token_embedding
        return int(emb.embedding_dim)

    def _init_ctx_from_phrase(self, tokenizer, phrase: str) -> Tensor:
        """Initialise context from the token embeddings of a reference phrase.

        Picks the first `num_ctx` non-special tokens of the phrase (skipping
        [SOT] at position 0). If the phrase has fewer than `num_ctx`
        content tokens, pads the rest with Gaussian noise. Matches the
        ``ctx_init`` recipe in DualCoOp / CoOp.

        Caller may have already moved `self.clip` onto a CUDA device while
        the tokenizer still emits a CPU LongTensor; we move the tokens to
        the clip's device for the embedding lookup and bring the result back
        to CPU so it can seed the (currently CPU-side) `self.ctx` parameter
        without a device mismatch.
        """
        phrase_tokens = tokenizer([phrase])  # (1, T) on CPU
        clip_device = next(self.clip.parameters()).device
        phrase_tokens = phrase_tokens.to(clip_device)
        with torch.no_grad():
            emb = self.clip.token_embedding(phrase_tokens)[0]  # (T, D)
        emb = emb.detach().cpu()
        # Skip [SOT] at index 0; take up to num_ctx content tokens.
        candidate = emb[1 : 1 + self.num_ctx]
        if candidate.shape[0] < self.num_ctx:
            pad = torch.empty(
                self.num_ctx - candidate.shape[0], emb.shape[1],
            )
            nn.init.normal_(pad, std=self.cfg.ctx_init_std)
            candidate = torch.cat([candidate, pad], dim=0)
        return candidate.clone()

    # ----------------------------------------------------------------- forward

    def forward(self) -> Tensor:
        """Encode all class prompts. Returns ``(num_classes, embed_dim)``."""
        text = self.tokens  # (N, T)
        x = self.clip.token_embedding(text)  # (N, T, D)
        # Replace the embedding slots [1 : 1+num_ctx] with self.ctx so that
        # [SOT] stays at position 0 and the actual class prompt + [EOT] stay
        # at positions [1+num_ctx : ...]. EOT's position (and therefore the
        # argmax over text) is unchanged.
        x = torch.cat(
            [
                x[:, :1, :],
                self.ctx[self.group].to(x.dtype),  # each sentence gets its class's context
                x[:, 1 + self.num_ctx :, :],
            ],
            dim=1,
        )
        # Add positional embedding and run the rest of the CLIP text encoder.
        # open_clip >= 3.x uses `batch_first=True` in its text transformer, so
        # we pass (N, L, D) directly. Older code (and our test stub before
        # 2026-05-25) used `batch_first=False` and required a (L, N, D)
        # permute -- if you adapt this to such a backbone, you need to undo
        # the change here.
        x = x + self.clip.positional_embedding[: x.shape[1]].to(x.dtype)
        x = self.clip.transformer(x, attn_mask=self.clip.attn_mask)
        x = self.clip.ln_final(x)
        # Take the embedding at the [EOT] position. EOT is the largest token
        # ID in the CLIP vocabulary, so argmax over the un-replaced `text`
        # finds it. The batch index needs to live on the same device as `x`
        # (a CPU-side `torch.arange` here triggers the "tensors on different
        # devices" RuntimeError when the rest of the module is on CUDA).
        eot_idx = text.argmax(dim=-1)
        batch_idx = torch.arange(x.shape[0], device=x.device)
        x = x[batch_idx, eot_idx]
        x = x @ self.clip.text_projection
        if self.grouped:  # eq. (1.75): mean of normalised sentence embeddings per class
            x = F.normalize(x, dim=-1)
            x = torch.zeros(self.num_classes, x.shape[1], device=x.device, dtype=x.dtype).index_add_(0, self.group, x)
            x = x / torch.bincount(self.group, minlength=self.num_classes).unsqueeze(1).to(x.dtype)
        if self.cfg.normalize_output:
            x = F.normalize(x, dim=-1)
        return x

    # --------------------------------------------------------------- helpers

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Returns just self.ctx when freeze_backbone=True; convenience for optimizer setup."""
        return [p for p in self.parameters() if p.requires_grad]

    def extra_repr(self) -> str:
        return (
            f"num_classes={self.num_classes}, num_ctx={self.num_ctx}, "
            f"ctx_init_phrase={self.cfg.ctx_init_phrase!r}, "
            f"freeze_backbone={self.cfg.freeze_backbone}"
        )
