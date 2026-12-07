"""Read throughput of the S1+S2 loaders (thesis 2.9.1d, 3.1.3).

Measures patches/s for a fixed number of patches, loader only (no model), in the
same way as the 05/10/2026 baseline (8 workers, batch 64):
- ``packed-seq``     : packed val set, sequential (evaluation pattern)
- ``packed-shuffle`` : packed train 10 % subset, shuffled (training pattern), run twice
                       — first pass from disk, second pass mostly from the OS page cache
- ``files-shuffle``  : the file-based GeoTIFF loader, train 10 %, shuffled (old path)

    python scripts/bench_loader.py --modes packed-seq packed-shuffle --out docs/data/bench_loader.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset, ReBENMultiModalDataset


def rate(dataset, n: int, shuffle: bool, workers: int, batch: int) -> dict:
    loader = DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                        generator=torch.Generator().manual_seed(0))
    t0, seen, first = time.time(), 0, None
    for b in loader:
        if first is None:
            first = time.time() - t0  # includes worker spawn
            t1 = time.time()
        else:
            seen += b["s2"].shape[0]
        if seen >= n:
            break
    dt = time.time() - t1
    return {"patches": seen, "seconds": round(dt, 1), "patches_per_s": round(seen / dt, 1),
            "first_batch_s": round(first, 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--modes", nargs="+", default=["packed-seq", "packed-shuffle"])
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", type=Path, default=Path("docs/data/bench_loader.json"))
    args = p.parse_args()

    packed_dir = args.data_dir / "bigearthnet_v2_packed"
    g = torch.Generator().manual_seed(42)
    results = {"workers": args.workers, "batch": args.batch}
    for mode in args.modes:
        if mode == "packed-seq":
            results[mode] = rate(PackedReBENDataset(packed_dir, "val"), args.n, False, args.workers, args.batch)
        elif mode == "packed-shuffle":
            train = PackedReBENDataset(packed_dir, "train")
            sub = train.subsample(torch.randperm(len(train), generator=g)[: len(train) // 10].tolist())
            results[mode] = [rate(sub, args.n, True, args.workers, args.batch) for _ in range(2)]
        elif mode == "files-shuffle":
            train = ReBENMultiModalDataset(args.data_dir / "bigearthnet_v2", "train")
            sub = train.subsample(torch.randperm(len(train), generator=g)[: len(train) // 10].tolist())
            results[mode] = rate(sub, min(args.n, 2000), True, args.workers, args.batch)
        print(mode, results[mode], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
