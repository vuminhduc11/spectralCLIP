"""Two-source embedding space of the final model (thesis 3.10.3).

Loads the C1_ft checkpoint (block C) and, for a fixed random sample of test
patches, computes the optical embedding h2, the radar embedding h1, the fused
embedding h and the optical-absent embedding (absence vector, c_hat = 1). Writes

- docs/data/fusion_embeddings.json: cos(h1, h2) for the same patch vs a random
  other patch; mAP of each embedding on its own through the class text vectors;
  mean cosine of each embedding to its positive vs negative class vectors.
- docs/data/figures/fusion_embeddings_tsne.png: t-SNE of h2, h1 and the 19 class
  vectors, coloured by source and by land-cover group.

    python scripts/viz_fusion_embeddings.py --n 3000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.eval.metrics import mean_average_precision
from spectralclip.models.fusion import MultiSourceEncoder
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

from train_block_a import CONFIG as BLOCK_A
from train_block_b import CONFIG, ROOT, build_radar, s1_normalizer

GROUPS = {  # coarse land-cover groups for colouring (indices into REBEN_CLASS_NAMES)
    "urban": (0, 1), "agriculture": (2, 3, 4, 5, 6, 7), "forest": (8, 9, 10, 13),
    "natural vegetation": (11, 12, 14), "wetland / water": (15, 16, 17, 18),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", default="C1_ft")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    acfg = OmegaConf.to_container(OmegaConf.load(BLOCK_A), resolve=True)
    mc, cell, device = cfg["model"], cfg["cells"][args.cell], torch.device("cuda")
    a6 = acfg["cells"][cfg["text_from_block_a"]]
    packed = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed"

    from spectralclip.models.msclip_loader import load_msclip

    bundle = load_msclip(channels=10, device=device)
    enc = MultiSourceEncoder(cell["mode"], bundle.model.visual, bundle.image_preprocess,
                             build_radar(cell["radar"], bundle.model.visual, device),
                             gate_bias=mc["gate_bias"], cloud_threshold_dn=mc["cloud_threshold_dn"],
                             mid_block=mc["mid_block"], s2_trainable=cell.get("s2_trainable", False)).to(device)
    learner = SpectralPromptLearner(
        bundle.model, bundle.tokenizer, prompt_sets(a6["prompt_family"]),
        SpectralPromptConfig(num_ctx=acfg["prompt"]["num_ctx"], ctx_init_phrase=acfg["prompt"]["ctx_init_phrase"],
                             freeze_backbone=True)).to(device)
    ck = torch.load(ROOT / "paper" / "tables" / "block_c" / f"{args.cell}.ckpt.pt", map_location=device)
    missing = enc.load_state_dict(ck["encoder"], strict=False).missing_keys
    assert all(k.startswith("s2.") for k in missing) and (not cell.get("s2_trainable") or not missing), missing
    learner.ctx.data.copy_(ck["ctx"].to(device))
    enc.eval()

    ds = PackedReBENDataset(packed, "test")
    rows = np.sort(np.random.default_rng(args.seed).choice(len(ds), args.n, replace=False)).tolist()
    norm, out = s1_normalizer(), {"h2": [], "h1": [], "h": [], "absent": [], "y": []}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        text = F.normalize(learner().float(), dim=-1)
        for b in DataLoader(ds.subsample(rows), batch_size=128, num_workers=4):
            s2, s1 = b["s2"].to(device), b["s1"].to(device)
            h, aux = enc(s2, norm(s1), s1)
            ha, _ = enc(None, norm(s1), s1)
            out["h"].append(h.float().cpu()); out["absent"].append(ha.float().cpu())
            out["h2"].append(aux["h_s2"].float().cpu()); out["h1"].append(aux["h_s1"].float().cpu())
            out["y"].append(b["label"].long())
    e = {k: torch.cat(v) for k, v in out.items()}
    y, text = e.pop("y"), text.cpu()

    perm = torch.roll(torch.arange(len(y)), 1)
    stats = {"cell": args.cell, "n": len(y), "cos_h1_h2_same_patch": float((e["h1"] * e["h2"]).sum(1).mean()),
             "cos_h1_h2_other_patch": float((e["h1"] * e["h2"][perm]).sum(1).mean()), "per_embedding": {}}
    for k, v in e.items():
        sim = v @ text.T
        pos = (sim * y).sum(1) / y.sum(1).clamp(min=1)
        neg = (sim * (1 - y)).sum(1) / (1 - y).sum(1).clamp(min=1)
        r = mean_average_precision(sim, y)
        stats["per_embedding"][k] = {"mAP_macro": r.macro, "mAP_micro": r.micro,
                                     "cos_to_positive_classes": float(pos.mean()), "cos_to_negative_classes": float(neg.mean())}
    (ROOT / "docs" / "data" / "fusion_embeddings.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))

    pts = torch.cat([e["h2"], e["h1"], text]).numpy()
    xy = TSNE(n_components=2, metric="cosine", init="pca", random_state=args.seed, perplexity=40).fit_transform(pts)
    n = len(y)
    group = np.array([max(GROUPS, key=lambda g: (int(y[i, list(GROUPS[g])].sum()), -list(GROUPS).index(g)))
                      for i in range(n)])
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].scatter(*xy[:n].T, s=3, alpha=.4, label="optical $h_2$")
    ax[0].scatter(*xy[n:2 * n].T, s=3, alpha=.4, label="radar $h_1$")
    ax[0].scatter(*xy[2 * n:].T, s=60, marker="*", c="k", label="class text vectors")
    ax[0].set_title("by source"); ax[0].legend(markerscale=3)
    for g in GROUPS:
        m = group == g
        ax[1].scatter(*np.concatenate([xy[:n][m], xy[n:2 * n][m]]).T, s=3, alpha=.4, label=g)
    for i, (px, py) in enumerate(xy[2 * n:]):
        ax[1].annotate(str(i + 1), (px, py), fontsize=7, weight="bold")
    ax[1].scatter(*xy[2 * n:].T, s=60, marker="*", c="k")
    ax[1].set_title("by dominant land-cover group (numbers: class index)"); ax[1].legend(markerscale=3)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{args.cell}: t-SNE of {n} test patches (cosine)")
    fig.tight_layout()
    dest = ROOT / "docs" / "data" / "figures" / "fusion_embeddings_tsne.png"
    fig.savefig(dest, dpi=150)
    print("legend:", {i + 1: c for i, c in enumerate(REBEN_CLASS_NAMES)})
    print(f"Written to {dest}")


if __name__ == "__main__":
    main()
