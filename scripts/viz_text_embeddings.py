"""Separability of the 19 class text vectors under the block-A prompt settings (thesis 3.3.3).

For each setting the class vectors t_1..t_19 are built exactly as in block A and the 19 x 19 cosine-similarity
matrix is reported: mean off-diagonal similarity (lower = class prototypes further apart) and the closest class
pairs. Settings:

  A0   MS-CLIP's 50 zero-shot templates          A0b  bare frame "A Sentinel-2 image of {class}."
  A1   frame + the 3 mechanism descriptions       A3   frame + learned context (seed 0)
  A6   mechanism descriptions + learned context, ASL + positive margin (seed 0)

Runs the frozen MS-CLIP text tower (CPU is enough). Writes docs/data/text_separability.json and
docs/data/figures/text_similarity.png.

  python scripts/viz_text_embeddings.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from spectralclip.models.msclip_loader import load_msclip
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

from train_block_a import CONFIG as BLOCK_A
from zeroshot_eval import class_vectors

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    device = torch.device("cpu")
    acfg = OmegaConf.to_container(OmegaConf.load(BLOCK_A), resolve=True)
    bundle = load_msclip(channels=10, device=device)
    vecs = {
        "A0": class_vectors(bundle.model, bundle.tokenizer, prompt_sets("msclip"), device),
        "A0b": class_vectors(bundle.model, bundle.tokenizer, prompt_sets("frame"), device),
        "A1": class_vectors(bundle.model, bundle.tokenizer, prompt_sets("mechanism"), device),
    }
    for cell in ("A3", "A6"):
        learner = SpectralPromptLearner(
            bundle.model, bundle.tokenizer, prompt_sets(acfg["cells"][cell]["prompt_family"]),
            SpectralPromptConfig(num_ctx=acfg["prompt"]["num_ctx"], ctx_init_phrase=acfg["prompt"]["ctx_init_phrase"],
                                 freeze_backbone=True)).to(device)
        learner.ctx.data.copy_(torch.load(ROOT / "paper" / "tables" / "block_a" / f"{cell}_s0.ctx.pt")["ctx"])
        with torch.no_grad():
            vecs[cell] = F.normalize(learner().float(), dim=-1)

    names = list(REBEN_CLASS_NAMES)
    off = ~torch.eye(len(names), dtype=torch.bool)
    out = {}
    for k, v in vecs.items():
        v = F.normalize(v.float().cpu(), dim=-1)
        vecs[k] = v
        sim = v @ v.T
        iu = torch.triu_indices(len(names), len(names), 1)
        pairs = sorted(zip(sim[iu[0], iu[1]].tolist(), iu[0].tolist(), iu[1].tolist()), reverse=True)[:5]
        out[k] = {"mean_off_diagonal_cos": float(sim[off].mean()), "max_off_diagonal_cos": float(sim[off].max()),
                  "closest_pairs": [(round(s, 3), names[i], names[j]) for s, i, j in pairs]}
        print(k, round(out[k]["mean_off_diagonal_cos"], 3), out[k]["closest_pairs"][:2], flush=True)
    (ROOT / "docs" / "data" / "text_separability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(1, len(vecs), figsize=(4 * len(vecs), 4.2))
    for a, (k, v) in zip(ax, vecs.items()):
        im = a.imshow((v @ v.T).numpy(), vmin=0.3, vmax=1.0, cmap="viridis")
        a.set_title(f"{k}: mean off-diag {out[k]['mean_off_diagonal_cos']:.3f}", fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.8, label="cosine similarity")
    fig.savefig(ROOT / "docs" / "data" / "figures" / "text_similarity.png", dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    main()
