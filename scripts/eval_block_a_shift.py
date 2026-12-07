"""Score a trained block-A cell on any cached embedding set (clouds, real clouds, masked bands).

Rebuilds the cell's prompt learner, loads the context saved by
scripts/train_block_a.py for each seed, and scores cached image embeddings
``msclip10_<emb>.npy`` against it (cosine, as in training). Targets come from the
packed index of ``--set``; ``--only-split`` keeps one source split (e.g. the
validation part of the real-cloud set).

    python scripts/eval_block_a_shift.py --cell A6 --emb val_full_c0.50_cloud_like --tag A6_c0.50_cloud_like
    python scripts/eval_block_a_shift.py --cell A6 --set cloudy --emb cloudy_full --only-split validation --tag A6_realcloud_val
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from spectralclip.eval.metrics import bucketed_map, head_tail_split, mean_average_precision
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets

from train_block_a import CONFIG
from zeroshot_eval import multi_hot


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--set", default="val")
    p.add_argument("--emb", required=True, help="cached embedding stem after 'msclip10_'")
    p.add_argument("--only-split", default=None, help="keep rows whose source split equals this (e.g. validation)")
    p.add_argument("--tag", required=True)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--runs", type=Path, default=Path("paper/tables/block_a"))
    p.add_argument("--out", type=Path, default=Path("paper/tables/shift"))
    args = p.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    cell = cfg["cells"][args.cell]
    packed = args.data_dir / "bigearthnet_v2_packed"
    index = pd.read_parquet(packed / f"{args.set}_index.parquet", columns=["split"])
    keep = np.ones(len(index), bool) if args.only_split is None else (index["split"] == args.only_split).to_numpy()
    device = torch.device("cuda")
    image = torch.from_numpy(np.load(args.data_dir / "embeddings" / f"msclip10_{args.emb}.npy")[keep]).to(device)
    targets = multi_hot(packed / f"{args.set}_index.parquet")[torch.from_numpy(keep)]
    split = head_tail_split(multi_hot(packed / "train_index.parquet").sum(0), 0.2, 0.2)

    from spectralclip.models.msclip_loader import load_msclip

    bundle = load_msclip(channels=10, device=device)
    learner = SpectralPromptLearner(
        bundle.model, bundle.tokenizer, prompt_sets(cell["prompt_family"]),
        SpectralPromptConfig(num_ctx=cfg["prompt"]["num_ctx"], ctx_init_phrase=None, freeze_backbone=True),
    ).to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    split_d = {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)}
    for seed in args.seeds:
        state = torch.load(args.runs / f"{args.cell}_s{seed}.ctx.pt", weights_only=False)
        with torch.no_grad():
            learner.ctx.copy_(state["ctx"].to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["train"]["amp"] == "bf16"):
                text = learner().float()
        scores = (image @ text.T).float().cpu()
        res = mean_average_precision(scores, targets.long())
        tag = f"{args.tag}_s{seed}"
        torch.save({"tag": tag, "scores": scores, "targets": targets, "split": split_d,
                    "only_split": args.only_split, "set": args.set}, args.out / f"{tag}.scores.pt")
        summary = {"tag": tag, "cell": args.cell, "seed": seed, "emb": args.emb, "set": args.set,
                   "only_split": args.only_split, "n": len(targets), "mAP_macro": res.macro, "mAP_micro": res.micro,
                   **{f"{k}_mAP": v for k, v in bucketed_map(res.per_class, split).items()}}
        (args.out / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in ("tag", "n", "mAP_macro", "tail_mAP")}))


if __name__ == "__main__":
    main()
