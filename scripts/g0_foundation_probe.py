"""Block G0 (H31): linear probe of frozen S1+S2 remote-sensing foundation models (CROMA, DOFA) on reBEN.

Same protocol as the final models: 100 % train, epoch picked on validation, test scored once (clean + the
1 369 real-cloud test patches). Scores are written in the block-B format so scripts/compare_runs.py pairs them
with C1_ft:
    paper/tables/block_g/g0/<model>_s0.scores.pt, shift/<model>_realcloud_s0.scores.pt, <model>.summary.json

Features are frozen, so they are extracted once to $SPECTRALCLIP_DATA_DIR/embeddings/g0_<model>_<set>.npy.
Supersedes scripts/reproduce_croma.py (torchgeo S1 int32 truncation, head/tail split on val frequencies).

    python scripts/g0_foundation_probe.py --model croma   # workstation
    python scripts/g0_foundation_probe.py --model dofa
    python scripts/g0_foundation_probe.py --model croma --limit 512   # smoke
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
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.eval.metrics import bucketed_map, head_tail_split, mean_average_precision

from zeroshot_eval import multi_hot

ROOT = Path(__file__).resolve().parents[1]
# Sentinel-2 centre wavelengths (um) in the fixed 12-band order B01..B12 (no B10); DOFA v1 uses 3.75 for VV, VH.
S2_WAVELENGTHS = [0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 0.783, 0.842, 0.865, 0.945, 1.610, 2.190]
DOFA_WAVELENGTHS = S2_WAVELENGTHS + [3.75, 3.75]
VAL_SELECT = 20_000  # validation rows used to pick the probe epoch (same size as threshold calibration)


def build(model: str, device):
    if model == "croma":  # CROMA's own scaling: S1 dB clamp [-30, 0] -> [0, 1]; S2 DN / 10 000 -> [0, 1]
        from torchgeo.models import CROMABase_Weights, croma_base
        net = croma_base(weights=CROMABase_Weights.CROMA_VIT, modalities=["sar", "optical"]).to(device).eval()

        def feat(s2, s1):
            out = net(x_sar=(s1.clamp(-30.0, 0.0) + 30.0) / 30.0, x_optical=(s2 / 10_000.0).clamp(0.0, 1.0))
            return out["joint_GAP"]
        return feat
    from torchgeo.models import DOFABase16_Weights, dofa_base_patch16_224
    net = dofa_base_patch16_224(weights=DOFABase16_Weights.DOFA_MAE).to(device).eval()
    stats = {}

    def feat(s2, s1):  # 14 bands z-scored with train statistics, resized to DOFA's 224 px
        x = torch.cat([s2, s1], 1)
        x = (x - stats["mean"]) / stats["std"]
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        return net.forward_features(x, DOFA_WAVELENGTHS)
    feat.stats = stats
    return feat


@torch.no_grad()
def extract(feat, packed: Path, name: str, rows, cache: Path, device) -> torch.Tensor:
    if cache.exists():
        return torch.from_numpy(np.load(cache).astype(np.float32))
    ds = PackedReBENDataset(packed, name)
    ds = ds.subsample(rows) if rows is not None else ds
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=8)
    out = []
    for b in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(feat(b["s2"].to(device), b["s1"].to(device)).float().cpu())
    x = torch.cat(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, x.numpy().astype(np.float16))
    return x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=("croma", "dofa"), required=True)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--out", type=Path, default=ROOT / "paper" / "tables" / "block_g" / "g0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N rows of every set")
    args = p.parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda")
    packed = args.data_dir / "bigearthnet_v2_packed"
    emb = args.data_dir / "embeddings"
    lim = args.limit or None
    tag = f"g0_{args.model}" + (f"_lim{lim}" if lim else "")

    feat = build(args.model, device)
    if args.model == "dofa":  # per-band statistics from 4 096 random train patches
        ds = PackedReBENDataset(packed, "train")
        pick = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:4096].tolist()
        x = torch.stack([torch.cat([ds[i]["s2"], ds[i]["s1"]]) for i in pick])
        feat.stats["mean"] = x.mean((0, 2, 3), keepdim=True).to(device)
        feat.stats["std"] = x.std((0, 2, 3), keepdim=True).clamp_min(1e-6).to(device)

    cl = pd.read_parquet(packed / "cloudy_index.parquet", columns=["split"])
    real_rows = np.flatnonzero((cl["split"] == "test").to_numpy()).tolist()
    sets = {"train": ("train", None), "val": ("val", list(range(VAL_SELECT))),
            "test": ("test", None), "realcloud": ("cloudy", real_rows)}
    X, Y = {}, {}
    for key, (name, rows) in sets.items():
        rows = rows[:lim] if (rows is not None and lim) else (list(range(lim)) if lim else rows)
        X[key] = extract(feat, packed, name, rows, emb / f"{tag}_{key}.npy", device)
        y = multi_hot(packed / f"{name}_index.parquet")
        Y[key] = (y[torch.tensor(rows)] if rows is not None else y).float()
        print(key, tuple(X[key].shape), flush=True)

    # ---- linear probe: BCE, AdamW, cosine; epoch chosen on validation macro mAP
    mu, sd = X["train"].mean(0), X["train"].std(0).clamp_min(1e-6)
    Z = {k: ((v - mu) / sd).to(device) for k, v in X.items()}
    head = torch.nn.Linear(Z["train"].shape[1], Y["train"].shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = args.epochs * ((len(Z["train"]) + 1023) // 1024)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    yt = Y["train"].to(device)
    best, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        perm = torch.randperm(len(yt), device=device)
        for i in range(0, len(perm), 1024):
            j = perm[i:i + 1024]
            loss = F.binary_cross_entropy_with_logits(head(Z["train"][j]), yt[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            v = mean_average_precision(head(Z["val"]).float().cpu(), Y["val"].long()).macro
        log.append({"epoch": ep + 1, "loss": float(loss), "val_macro": float(v)})
        if v > best:
            best, best_state = float(v), {k: t.clone() for k, t in head.state_dict().items()}
    head.load_state_dict(best_state)

    split = head_tail_split(multi_hot(packed / "train_index.parquet").sum(0), 0.2, 0.2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shift").mkdir(exist_ok=True)
    summary = {"model": args.model, "selected_val_macro": best, "train_log": log, "conditions": {}}
    name = args.model if not lim else f"{args.model}_lim{lim}"
    for key, path in (("test", args.out / f"{name}_s0.scores.pt"),
                      ("realcloud", args.out / "shift" / f"{name}_realcloud_s0.scores.pt")):
        with torch.no_grad():
            s = torch.sigmoid(head(Z[key])).float().cpu()
        t = Y[key].to(torch.uint8)  # same dtype / split format as train_block_b so compare_runs pairs them
        r = mean_average_precision(s, t.long())
        b = bucketed_map(r.per_class, split)
        cond = "c0" if key == "test" else key
        summary["conditions"][cond] = {"n": len(t), "mAP_macro": float(r.macro), "mAP_micro": float(r.micro),
                                       **{f"{k}_mAP": float(v) for k, v in b.items()}}
        split_d = {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)}
        torch.save({"tag": f"{name}_{cond}", "scores": s, "targets": t, "split": split_d}, path)
        print(key, summary["conditions"][cond], flush=True)
    (args.out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
