"""Cache the cloud-cover estimate c_hat (thesis 2.5.4) for every evaluation condition.

Uses the model's own `cloud_estimate` on the same Sentinel-2 inputs the cached
embeddings were computed from (clean val, val under each simulated level and
variant, the real-cloud set), so block-B late fusion can be evaluated from caches.
Writes $SPECTRALCLIP_DATA_DIR/embeddings/chat_<stem>.npy, row order = packed index.

    python scripts/cache_cloud_estimate.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.data.cloud_sim import CloudOcclusion
from spectralclip.models.fusion import cloud_estimate

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiment" / "block_b.yaml"


def estimate(dataset, threshold: float, workers: int) -> np.ndarray:
    out = [cloud_estimate(b["s2"], threshold) for b in DataLoader(dataset, batch_size=512, num_workers=workers)]
    return torch.cat(out).numpy().astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    thr = float(cfg["model"]["cloud_threshold_dn"])
    packed, out = args.data_dir / "bigearthnet_v2_packed", args.data_dir / "embeddings"
    jobs = [("val_full", "val", None), ("cloudy_full", "cloudy", None)]
    jobs += [(f"val_full_c{c:.2f}_{v}", "val", CloudOcclusion(c, v))
             for v in cfg["eval"]["variants"] for c in cfg["eval"]["levels"]]
    for stem, name, transform in jobs:
        path = out / f"chat_{stem}.npy"
        if path.exists():
            continue
        chat = estimate(PackedReBENDataset(packed, name, transform), thr, args.workers)
        np.save(path, chat)
        print(f"{stem}: n={len(chat)} mean c_hat={chat.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
