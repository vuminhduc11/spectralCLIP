"""Zero-shot evaluation of frozen MS-CLIP on cached image embeddings (A0, A0b, A1, A2, A15).

Class vector = mean of the L2-normalised text embeddings of its sentences,
re-normalised (eq. 1.75); score = logit_scale * cos(image, class). Writes
``<out>/<tag>.scores.pt`` (same schema as scripts/eval_full_val.py, for
scripts/compare_runs.py) and ``<tag>.summary.json``.

    python scripts/zeroshot_eval.py --family mechanism --set val --tag A1
    python scripts/zeroshot_eval.py --family msclip --variant rgb_only --tag A0_rgb
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spectralclip.eval.metrics import bucketed_map, head_tail_split, mean_average_precision
from spectralclip.prompts.prompt_templates import prompt_sets
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES, REBEN_NUM_CLASSES


def multi_hot(index: Path) -> torch.Tensor:
    """(N, 19) uint8 targets from a packed index parquet, canonical class order."""
    col = {c: i for i, c in enumerate(REBEN_CLASS_NAMES)}
    labels = pd.read_parquet(index, columns=["labels"])["labels"]
    y = torch.zeros(len(labels), REBEN_NUM_CLASSES, dtype=torch.uint8)
    for r, names in enumerate(labels):
        y[r, [col[n] for n in names]] = 1
    return y


@torch.no_grad()
def class_vectors(model, tokenizer, sets: list[list[str]], device) -> torch.Tensor:
    """Eq. (1.75): average the normalised sentence embeddings of each class."""
    out = []
    for sentences in sets:
        emb = F.normalize(model.encode_text(tokenizer(sentences).to(device)).float(), dim=-1)
        out.append(F.normalize(emb.mean(0), dim=-1))
    return torch.stack(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--family", required=True, help="prompt_sets family: msclip, frame, mechanism, mechanism_shuffled")
    p.add_argument("--set", default="val")
    p.add_argument("--variant", default="full", choices=("full", "rgb_only"))
    p.add_argument("--tag", required=True)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--out", type=Path, default=Path("paper/tables/zeroshot"))
    args = p.parse_args()

    from spectralclip.models.msclip_loader import load_msclip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_msclip(channels=10, device=device)
    text = class_vectors(bundle.model.eval(), bundle.tokenizer, prompt_sets(args.family), device)

    packed = args.data_dir / "bigearthnet_v2_packed"
    image = torch.from_numpy(np.load(args.data_dir / "embeddings" / f"msclip10_{args.set}_{args.variant}.npy"))
    targets = multi_hot(packed / f"{args.set}_index.parquet")
    if len(image) != len(targets):
        raise SystemExit(f"{len(image)} embeddings but {len(targets)} index rows")
    scores = bundle.logit_scale * (image.to(device) @ text.T).float().cpu()

    split = head_tail_split(multi_hot(packed / "train_index.parquet").sum(0), 0.2, 0.2)
    res = mean_average_precision(scores, targets.long())
    summary = {
        "tag": args.tag, "family": args.family, "set": args.set, "variant": args.variant,
        "n_samples": len(targets), "mAP_macro": res.macro, "mAP_micro": res.micro,
        **{f"{k}_mAP": v for k, v in bucketed_map(res.per_class, split).items()},
        "per_class_AP": {c: float(a) for c, a in zip(REBEN_CLASS_NAMES, res.per_class)},
        "split": {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": args.tag, "scores": scores, "targets": targets, "split": summary["split"]},
               args.out / f"{args.tag}.scores.pt")
    (args.out / f"{args.tag}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_class_AP", "split")}, indent=2))


if __name__ == "__main__":
    main()
