"""Train one block-A cell (prompt context + loss) on cached image embeddings.

Cells and every hyper-parameter live in configs/experiment/block_a.yaml (fixed
before any run). The MS-CLIP image tower is frozen and inputs are not
augmented, so image embeddings are read from the cache written by
scripts/cache_image_embeddings.py; only the per-class context and the loss's
temperature parameters train. The model of the LAST epoch is evaluated on the
full validation split (no early stopping, so val never selects a model).

Writes ``paper/tables/block_a/<cell>_s<seed>.{scores.pt,summary.json,ctx.pt}``.

    python scripts/train_block_a.py --cell A6 --seed 0
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import get_class
from omegaconf import OmegaConf

from spectralclip.eval.metrics import bucketed_map, head_tail_split, mean_average_precision
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

from zeroshot_eval import multi_hot

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiment" / "block_a.yaml"


def build_loss(spec: dict, freqs: torch.Tensor, train_num: int) -> torch.nn.Module:
    """Instantiate the loss, passing class statistics only to losses that take them."""
    spec = dict(spec)
    cls = get_class(spec.pop("_target_"))
    params = inspect.signature(cls).parameters
    if "class_frequencies" in params:
        spec["class_frequencies"] = freqs.tolist()
    if "train_num" in params:
        spec["train_num"] = train_num
    return cls(**spec)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--out", type=Path, default=Path("paper/tables/block_a"))
    args = p.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    tr, cell = cfg["train"], cfg["cells"][args.cell]
    loss_spec = {**cfg["loss_defaults"], **cell["loss"]}
    if "_target_" in cell["loss"] and cell["loss"]["_target_"] != cfg["loss_defaults"]["_target_"]:
        loss_spec = dict(cell["loss"])  # competitor losses do not share cb_acl's defaults

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    emb = args.data_dir / "embeddings"
    packed = args.data_dir / "bigearthnet_v2_packed"
    x_tr = torch.from_numpy(np.load(emb / "msclip10_train_full.npy")).to(device)
    y_tr = multi_hot(packed / "train_index.parquet").to(device)
    x_va = torch.from_numpy(np.load(emb / "msclip10_val_full.npy")).to(device)
    y_va = multi_hot(packed / "val_index.parquet")
    freqs = y_tr.sum(0).cpu()

    from spectralclip.models.msclip_loader import load_msclip

    bundle = load_msclip(channels=10, device=device)
    learner = SpectralPromptLearner(
        bundle.model, bundle.tokenizer, prompt_sets(cell["prompt_family"]),
        SpectralPromptConfig(num_ctx=cfg["prompt"]["num_ctx"],
                             ctx_init_phrase=cfg["prompt"]["ctx_init_phrase"], freeze_backbone=True),
    ).to(device)
    loss_fn = build_loss(loss_spec, freqs, len(y_tr)).to(device)

    groups = [{"params": [learner.ctx], "lr": tr["ctx_lr"], "weight_decay": tr["weight_decay"]}]
    loss_params = [q for q in loss_fn.parameters() if q.requires_grad]
    if loss_params:
        groups.append({"params": loss_params, "lr": tr["loss_lr"], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=tuple(tr["betas"]))
    steps_per_epoch = len(y_tr) // tr["batch_size"]
    total = steps_per_epoch * tr["epochs"]
    warm = tr["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    g = torch.Generator(device=device).manual_seed(args.seed)
    t0, log = time.time(), []
    for epoch in range(tr["epochs"]):
        perm = torch.randperm(len(y_tr), generator=g, device=device)
        running = 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * tr["batch_size"]:(i + 1) * tr["batch_size"]]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr["amp"] == "bf16"):
                text = learner()
            loss = loss_fn(x_tr[idx], text.float(), y_tr[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += float(loss)
        log.append({"epoch": epoch + 1, "loss": running / steps_per_epoch, "seconds": round(time.time() - t0, 1)})
        print(log[-1], flush=True)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr["amp"] == "bf16"):
        text = learner().float()
    scores = (x_va @ text.T).float().cpu()  # cosine; AP per class is invariant to per-class scale
    split = head_tail_split(freqs, 0.2, 0.2)
    res = mean_average_precision(scores, y_va.long())
    tag = f"{args.cell}_s{args.seed}"
    summary = {
        "tag": tag, "cell": args.cell, "seed": args.seed, "prompt_family": cell["prompt_family"],
        "loss": loss_spec, "train": tr, "n_val": len(y_va),
        "mAP_macro": res.macro, "mAP_micro": res.micro,
        **{f"{k}_mAP": v for k, v in bucketed_map(res.per_class, split).items()},
        "per_class_AP": {c: float(a) for c, a in zip(REBEN_CLASS_NAMES, res.per_class)},
        "split": {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)},
        "train_log": log, "train_seconds": round(time.time() - t0, 1),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "scores": scores, "targets": y_va, "split": summary["split"]},
               args.out / f"{tag}.scores.pt")
    torch.save({"ctx": learner.ctx.detach().cpu(), "loss": loss_fn.state_dict()}, args.out / f"{tag}.ctx.pt")
    (args.out / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("tag", "mAP_macro", "mAP_micro", "head_mAP", "medium_mAP",
                                              "tail_mAP", "train_seconds")}))


if __name__ == "__main__":
    main()
