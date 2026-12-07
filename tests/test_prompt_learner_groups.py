"""Several sentences per class: shared context + mean of normalised embeddings (eq. 1.75)."""

import torch
import torch.nn.functional as F
from torch import nn

from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner

D, T = 8, 12


class _FakeClip(nn.Module):
    """Minimal open_clip-like text tower: attention-free, so each token's output depends on its input."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.token_embedding = nn.Embedding(100, D)
        self.positional_embedding = nn.Parameter(torch.randn(T, D))
        self.mix = nn.Linear(D, D)
        self.ln_final = nn.Identity()
        self.text_projection = nn.Parameter(torch.randn(D, D))
        self.attn_mask = None

    def transformer(self, x, attn_mask=None):
        return x + self.mix(x.mean(dim=1, keepdim=True))  # lets the context affect the EOT token


def _tokenizer(texts):
    out = torch.zeros(len(texts), T, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [1] + [2 + (ord(w[0]) % 90) for w in t.split()] + [99]  # 99 = EOT (largest id)
        out[i, : len(ids)] = torch.tensor(ids)
    return out


def test_grouped_class_is_mean_of_its_sentences_with_shared_context():
    clip = _FakeClip()
    cfg = SpectralPromptConfig(num_ctx=2, ctx_init_phrase=None, freeze_backbone=True)
    grouped = SpectralPromptLearner(clip, _tokenizer, [["alpha beta", "gamma"], "delta"], cfg)
    single = SpectralPromptLearner(clip, _tokenizer, ["alpha beta", "gamma", "delta"], cfg)
    with torch.no_grad():
        single.ctx.copy_(grouped.ctx[[0, 0, 1]])  # same context as the class each sentence belongs to
    out, ref = grouped(), single()
    assert out.shape == (2, D)
    expected0 = F.normalize(F.normalize(ref[:2], dim=-1).mean(0), dim=-1)
    torch.testing.assert_close(out[0], expected0)
    torch.testing.assert_close(out[1], ref[2])
    assert grouped.ctx.shape == (2, 2, D), "one context per class, not per sentence"


def test_plain_string_prompts_are_unchanged():
    clip = _FakeClip()
    cfg = SpectralPromptConfig(num_ctx=2, ctx_init_phrase=None)
    learner = SpectralPromptLearner(clip, _tokenizer, ["alpha", "beta", "gamma"], cfg)
    assert not learner.grouped and learner().shape == (3, D)
