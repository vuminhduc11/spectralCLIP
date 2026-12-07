"""Reproduce CROMA Base linear probe on BigEarthNet v2.0 (S1 + S2 fusion).

Phase 1 baseline #5 (final). CROMA (Fuller et al., NeurIPS 2023) is a
contrastive masked autoencoder pre-trained on paired Sentinel-1 (SAR) and
Sentinel-2 (12-band optical) patches from SSL4EO-S12. It is the only
"multi-modal RS foundation model" entry in the panel; we use the joint
embedding (`joint_GAP`) as the linear-probe feature so the row reflects how
much the SAR + optical fusion adds over optical-only encoders.

We bypass `BigEarthNetV2Module` here because torchgeo returns separate
`image_s1` and `image_s2` keys when bands='all' (S1 dB values and S2 DN
values have very different scales and cannot share a single normalisation
transform). Instead we use `torchgeo.datasets.BigEarthNetV2` directly with
a small custom transform that:

  - clamps S1 VV/VH backscatter to [-30, 0] dB and scales to [0, 1]
    (CROMA pre-training preprocessing), and
  - divides S2 reflectance DN by 10000 and clips to [0, 1].

Smoke test (no data needed):
    python scripts/reproduce_croma.py --smoke

Real eval:
    python scripts/reproduce_croma.py --output-csv paper/tables/baselines_bigearthnet.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.classification import multilabel_f1_score

from spectralclip.eval.metrics import (
    bucketed_map,
    head_tail_split,
    mean_average_precision,
)
from spectralclip.prompts.reben_classes import REBEN_NUM_CLASSES

# CROMA was trained on SSL4EO-S12 with [0, 1]-scaled inputs after the
# clamping / division steps below. Using the same preprocessing keeps the
# feature distribution close to what the pre-trained encoder expects.
S1_DB_CLAMP_LO = -30.0
S1_DB_CLAMP_HI = 0.0
S2_DN_SCALE = 10000.0
CROMA_INPUT_SIZE = 120  # CROMA's training patch size, matches BigEarthNet native


class _CromaTransform:
    """Picklable transform that normalises sample['image_s1'] and sample['image_s2'] in-place."""

    def __call__(self, sample: dict) -> dict:
        s1 = sample["image_s1"].to(torch.float32)
        s1 = torch.clamp(s1, S1_DB_CLAMP_LO, S1_DB_CLAMP_HI)
        s1 = (s1 - S1_DB_CLAMP_LO) / (S1_DB_CLAMP_HI - S1_DB_CLAMP_LO)
        sample["image_s1"] = s1

        s2 = sample["image_s2"].to(torch.float32)
        s2 = (s2 / S2_DN_SCALE).clamp(0.0, 1.0)
        sample["image_s2"] = s2
        return sample


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None,
                   help="Override $SPECTRALCLIP_DATA_DIR/bigearthnet_v2.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--train-fraction", type=float, default=0.1,
                   help="Fraction of the train split to use for the linear probe.")
    p.add_argument("--limit-batches", type=int, default=0,
                   help="Stop extraction after N batches per split; 0 = no limit.")
    p.add_argument("--smoke", action="store_true",
                   help="Skip real data, run with a synthetic S1+S2 dummy tensor.")
    p.add_argument("--variant", default="Base",
                   choices=("Base", "Large"),
                   help="CROMA backbone size.")
    p.add_argument("--feature-key", default="joint_GAP",
                   choices=("joint_GAP", "optical_GAP", "sar_GAP"),
                   help="Which pooled CROMA feature head to linear-probe on.")
    p.add_argument("--cache-dir", default="cache/croma_features",
                   help="Directory to cache extracted features.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-csv", default="paper/tables/baselines_bigearthnet.csv")
    return p.parse_args()


def load_croma(variant: str, device: torch.device):
    from torchgeo.models import (
        CROMABase_Weights,
        CROMALarge_Weights,
        croma_base,
        croma_large,
    )
    if variant == "Base":
        print("Loading CROMA Base with CROMA_VIT weights via torchgeo...")
        model = croma_base(weights=CROMABase_Weights.CROMA_VIT)
    elif variant == "Large":
        print("Loading CROMA Large with CROMA_VIT weights via torchgeo...")
        model = croma_large(weights=CROMALarge_Weights.CROMA_VIT)
    else:
        raise ValueError(variant)
    return model.to(device).eval()


def _resolve_data_root(arg_root: str | None) -> Path:
    if arg_root is not None:
        return Path(arg_root).expanduser().resolve()
    env = os.environ.get("SPECTRALCLIP_DATA_DIR")
    if env:
        return (Path(env) / "bigearthnet_v2").expanduser().resolve()
    raise EnvironmentError(
        "Set --data-root or $SPECTRALCLIP_DATA_DIR (see docs/SETUP.md)."
    )


def make_loader(data_root: Path, split: str, batch_size: int, num_workers: int,
                fraction: float, seed: int = 42) -> DataLoader:
    """Build a DataLoader over BigEarthNetV2 with bands='all' (S1 + S2)."""
    from torchgeo.datasets import BigEarthNetV2
    ds = BigEarthNetV2(
        root=str(data_root), split=split, bands="all",
        transforms=_CromaTransform(), download=False, checksum=False,
    )
    if fraction < 1.0:
        n = len(ds)
        k = max(1, int(round(fraction * n)))
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=gen)[:k].tolist()
        ds = Subset(ds, perm)
    return DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers,
        shuffle=False, drop_last=False, pin_memory=True,
    )


@torch.inference_mode()
def extract_features(model, loader, device, feature_key: str,
                     limit_batches: int = 0, split_name: str = "split"):
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    t0 = time.time()
    seen = 0
    for i, batch in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        s1 = batch["image_s1"].to(device, non_blocking=True)
        s2 = batch["image_s2"].to(device, non_blocking=True)
        target = batch["label"].to(torch.int64)
        out = model(x_sar=s1, x_optical=s2)
        feat = out[feature_key]
        feats.append(feat.detach().cpu())
        labels.append(target.detach().cpu())
        seen += s1.shape[0]
        if (i + 1) % 50 == 0:
            print(f"  [{split_name}] batch {i+1}: {seen} samples / {time.time()-t0:.1f}s")
    runtime = time.time() - t0
    feats_t = torch.cat(feats, dim=0)
    labels_t = torch.cat(labels, dim=0)
    print(f"  [{split_name}] done: {feats_t.shape[0]} samples in {runtime:.1f}s "
          f"-> features {tuple(feats_t.shape)}")
    return feats_t, labels_t, runtime


def cached_extract(model, loader, device, feature_key: str, cache_dir: Path,
                   split_name: str, key: str, limit_batches: int = 0):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{split_name}_{key}.pt"
    if cache_path.exists():
        print(f"  [{split_name}] cache hit: {cache_path}")
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        return blob["feats"], blob["labels"], 0.0
    feats, labels, runtime = extract_features(
        model, loader, device, feature_key,
        limit_batches=limit_batches, split_name=split_name,
    )
    torch.save({"feats": feats, "labels": labels}, cache_path)
    return feats, labels, runtime


def fit_linear_probe(train_feats: torch.Tensor, train_labels: torch.Tensor,
                     max_iter: int = 1000, C: float = 1.0, n_jobs: int = -1):
    print(f"Fitting logistic regression: train_feats={tuple(train_feats.shape)}, "
          f"train_labels={tuple(train_labels.shape)}")
    base = LogisticRegression(
        C=C, max_iter=max_iter, solver="lbfgs",
        class_weight="balanced",
    )
    clf = MultiOutputClassifier(base, n_jobs=n_jobs)
    t0 = time.time()
    clf.fit(train_feats.numpy(), train_labels.numpy())
    print(f"  fit done in {time.time()-t0:.1f}s")
    return clf


def predict_probs(clf, val_feats: torch.Tensor) -> torch.Tensor:
    probs_per_class = clf.predict_proba(val_feats.numpy())
    pos = np.stack([p[:, 1] for p in probs_per_class], axis=1)
    return torch.from_numpy(pos).float()


def run_smoke(model, device, feature_key: str) -> None:
    """Forward a tiny dummy S1+S2 batch and check feature shape.

    Skips the sklearn fit because a 4-sample dummy never covers all 19
    classes; (the DOFA baseline that documented this was removed 05/10/2026).
    """
    torch.manual_seed(0)
    batch = 4
    s1 = torch.rand(batch, 2, CROMA_INPUT_SIZE, CROMA_INPUT_SIZE, device=device)
    s2 = torch.rand(batch, 12, CROMA_INPUT_SIZE, CROMA_INPUT_SIZE, device=device)
    target = (torch.rand(batch, REBEN_NUM_CLASSES) > 0.85).long()
    with torch.inference_mode():
        out = model(x_sar=s1, x_optical=s2)
    feat = out[feature_key]
    print(f"[smoke] feat({feature_key}): {tuple(feat.shape)}  target: {tuple(target.shape)}")
    assert feat.shape == (batch, 768), f"unexpected CROMA feature shape {tuple(feat.shape)}"
    print(f"[smoke] backbone OK -- CROMA returned the expected (B, 768) for {feature_key}.")


def run_real_eval(args, model, device) -> dict:
    cache_dir = Path(args.cache_dir)
    cache_key = f"v1_{args.variant}_120_norm_frac{args.train_fraction}_{args.feature_key}"
    data_root = _resolve_data_root(args.data_root)

    train_loader = make_loader(
        data_root, split="train", batch_size=args.batch_size,
        num_workers=args.num_workers, fraction=args.train_fraction,
    )
    train_feats, train_labels, t_train = cached_extract(
        model, train_loader, device, args.feature_key,
        cache_dir, split_name="train", key=cache_key,
        limit_batches=args.limit_batches,
    )

    val_loader = make_loader(
        data_root, split="val", batch_size=args.batch_size,
        num_workers=args.num_workers, fraction=1.0,
    )
    val_feats, val_labels, t_val = cached_extract(
        model, val_loader, device, args.feature_key,
        cache_dir, split_name="val", key=cache_key,
        limit_batches=args.limit_batches,
    )

    clf = fit_linear_probe(train_feats, train_labels)
    probs = predict_probs(clf, val_feats)

    map_result = mean_average_precision(probs, val_labels)
    f1 = multilabel_f1_score(
        probs, val_labels, num_labels=REBEN_NUM_CLASSES, average="macro"
    ).item()
    class_freq = val_labels.sum(dim=0)
    split = head_tail_split(class_freq)
    buckets = bucketed_map(map_result.per_class, split)

    return {
        "model": f"CROMA-{args.variant}-S1S2-{args.feature_key}-linprobe",
        "split": "val",
        "n_samples": int(probs.shape[0]),
        "mAP_macro": map_result.macro,
        "mAP_micro": map_result.micro,
        "F1_macro": f1,
        "head_AP": buckets["head"],
        "tail_AP": buckets["tail"],
        "params": sum(p.numel() for p in model.parameters()),
        "runtime_s": float(t_train + t_val),
        "prompt_family": f"linprobe_frac{args.train_fraction}",
    }


def append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    fieldnames = list(row.keys())
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        if is_new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    model = load_croma(args.variant, device)
    print(f"CROMA-{args.variant} params: {sum(p.numel() for p in model.parameters())}")

    if args.smoke:
        run_smoke(model, device, args.feature_key)
        return 0

    row = run_real_eval(args, model, device)
    for k, v in row.items():
        if isinstance(v, float):
            print(f"  {k:14s}: {v:.4f}")
        else:
            print(f"  {k:14s}: {v}")
    append_csv_row(Path(args.output_csv), row)
    print(f"Appended row to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
