"""Per-band statistics for BigEarthNet v2.0 — one pass, both sensors.

Việc 2 (giai đoạn A), việc nhỏ C0–C2.

Accumulates a per-channel **histogram** rather than running Welford means. The
histogram costs the same single pass over the data but additionally yields
percentiles, and percentiles are what task C3 needs to freeze the Sentinel-1
clip thresholds — the plan's provisional bounds (VV [-25, 0], VH [-30, -5])
were measured to be too narrow at both ends. From one histogram we can also
recompute mean/std under *any* candidate clip without re-reading a byte, so the
JSON carries statistics for several candidate bounds.

Sentinel-1 and Sentinel-2 are accumulated together from a ``bands="all"``
loader: reading both sensors in one traversal halves the number of directory
walks compared with two separate runs.

Throughput is reported as it goes, which also answers task C0 (do we need to
repack the dataset for I/O?).

Usage (workstation):

    python scripts/precompute_band_stats.py \\
        --data-root "$SPECTRALCLIP_DATA_DIR/bigearthnet_v2" \\
        --out-dir src/spectralclip/data --max-patches 20000
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from spectralclip.data.bigearthnet_v2 import (
    S1_BAND_ORDER,
    S2_BAND_ORDER,
    BigEarthNetV2Config,
    BigEarthNetV2Module,
)

N_BINS = 2048

# Histogram support per sensor. Must bracket the real data: Sentinel-1 dB was
# measured between -41 dB (open sea, VH) and +10 dB (urban corner reflectors,
# VV), so the range is padded well beyond that. Sentinel-2 is L2A DN.
SUPPORT: dict[str, tuple[float, float]] = {
    "s1": (-60.0, 20.0),      # dB       -> 0.039 dB per bin
    "s2": (0.0, 20000.0),     # L2A DN   -> 9.8 DN per bin
}
BAND_NAMES: dict[str, tuple[str, ...]] = {"s1": S1_BAND_ORDER, "s2": S2_BAND_ORDER}

# Candidate clip bounds for C3, expressed as percentile pairs.
CANDIDATES: dict[str, tuple[float, float]] = {
    "p0.5_p99.5": (0.5, 99.5),
    "p1_p99": (1.0, 99.0),
    "p2_p98": (2.0, 98.0),
}
WANTED_PERCENTILES = (0.5, 1.0, 2.0, 50.0, 98.0, 99.0, 99.5)


def _resolve_root(data_root: str | None) -> Path:
    """Mirror ``spectralclip.data.bigearthnet_v2._resolve_data_root``."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    env = os.environ.get("SPECTRALCLIP_DATA_DIR")
    if env:
        return (Path(env) / "bigearthnet_v2").expanduser().resolve()
    raise EnvironmentError(
        "BigEarthNet v2.0 root unspecified. Either pass `--data-root ...` or set "
        "SPECTRALCLIP_DATA_DIR (see docs/SETUP.md)."
    )


class ChannelHistogram:
    """Per-channel histogram over a fixed support, plus exact min/max."""

    def __init__(self, n_channels: int, support: tuple[float, float]) -> None:
        self.lo, self.hi = support
        self.counts = torch.zeros(n_channels, N_BINS, dtype=torch.float64)
        self.min = torch.full((n_channels,), float("inf"), dtype=torch.float64)
        self.max = torch.full((n_channels,), float("-inf"), dtype=torch.float64)
        # Bin centres, shared by every channel.
        edges = torch.linspace(self.lo, self.hi, N_BINS + 1, dtype=torch.float64)
        self.centres = (edges[:-1] + edges[1:]) / 2

    def update(self, batch: torch.Tensor) -> None:
        """Accumulate a ``(B, C, H, W)`` batch of raw values."""
        flat = batch.to(torch.float32).permute(1, 0, 2, 3).reshape(batch.shape[1], -1)
        for c in range(flat.shape[0]):
            values = flat[c]
            self.counts[c] += torch.histc(
                values, bins=N_BINS, min=self.lo, max=self.hi
            ).double()
            self.min[c] = min(self.min[c].item(), values.min().item())
            self.max[c] = max(self.max[c].item(), values.max().item())

    # ------------------------------------------------------------- derivations

    def mean_std(self) -> tuple[list[float], list[float]]:
        total = self.counts.sum(dim=1)
        mean = (self.counts * self.centres).sum(dim=1) / total
        second = (self.counts * self.centres**2).sum(dim=1) / total
        var = (second - mean**2).clamp(min=0.0)
        return mean.tolist(), var.sqrt().tolist()

    def percentiles(self, qs: tuple[float, ...]) -> dict[str, list[float]]:
        cum = self.counts.cumsum(dim=1)
        total = cum[:, -1:]
        out: dict[str, list[float]] = {}
        for q in qs:
            idx = torch.searchsorted(cum.contiguous(), total * (q / 100.0))
            idx = idx.clamp(max=N_BINS - 1).squeeze(1)
            out[str(q)] = self.centres[idx].tolist()
        return out

    def stats_under_clip(self, bounds: list[tuple[float, float]]) -> dict:
        """Mean/std as if every value were clamped into ``bounds``.

        Bins outside the interval keep their mass but move to the boundary,
        which is exactly what ``NormalizeS1`` does at training time. No data is
        re-read: this is a reweighting of the histogram already in memory.
        """
        centres = self.centres.unsqueeze(0).repeat(self.counts.shape[0], 1).clone()
        for c, (lo, hi) in enumerate(bounds):
            centres[c] = centres[c].clamp(min=lo, max=hi)
        total = self.counts.sum(dim=1)
        mean = (self.counts * centres).sum(dim=1) / total
        second = (self.counts * centres**2).sum(dim=1) / total
        var = (second - mean**2).clamp(min=0.0)
        return {
            "clip": [[lo, hi] for lo, hi in bounds],
            "mean": mean.tolist(),
            "std": var.sqrt().tolist(),
        }

    def to_payload(self, sensor: str, n_patches: int) -> dict:
        pct = self.percentiles(WANTED_PERCENTILES)
        mean, std = self.mean_std()
        clipped = {}
        for name, (q_lo, q_hi) in CANDIDATES.items():
            bounds = list(zip(pct[str(q_lo)], pct[str(q_hi)]))
            clipped[name] = self.stats_under_clip(bounds)
        return {
            "sensor": sensor,
            "bands": list(BAND_NAMES[sensor]),
            "n_patches": n_patches,
            "n_pixels_per_channel": int(self.counts[0].sum().item()),
            "histogram_support": [self.lo, self.hi],
            "histogram_bins": N_BINS,
            "min": self.min.tolist(),
            "max": self.max.tolist(),
            "mean": mean,
            "std": std,
            "percentiles": pct,
            "clipped": clipped,
            # Kept so the distribution can be plotted without re-reading the
            # dataset: the figure that justifies the C3 clip thresholds has to
            # come from the same pass that produced the thresholds.
            "histogram_counts": self.counts.to(torch.int64).tolist(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="src/spectralclip/data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--max-patches",
        type=int,
        default=20000,
        help=(
            "Random subsample of the train split. 20 000 patches is ~288 M pixels "
            "per channel; the standard error of the mean at that size is far below "
            "the precision these constants need. Pass 0 for the full split."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Count the train split straight from the parquet. Building a module just to
    # call len() would construct train *and* val at fraction=1.0 and throw both
    # away. The module then subsamples with a seeded randperm, so the sample is
    # spatially unbiased; slicing the first N rows would sample a few tiles only,
    # because metadata.parquet is ordered by tile.
    n_train = int(
        (pd.read_parquet(_resolve_root(args.data_root) / "metadata.parquet",
                         columns=["split"])["split"] == "train").sum()
    )

    fraction = 1.0 if args.max_patches <= 0 else min(1.0, args.max_patches / n_train)
    n_target = n_train if fraction >= 1.0 else int(round(fraction * n_train))
    print(f"train split: {n_train} patches; sampling {n_target} (fraction={fraction:.4f})")

    cfg = BigEarthNetV2Config(
        data_root=args.data_root,
        split="train",
        bands="all",
        fraction=fraction,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        normalize=False,   # raw values — that is the whole point
        shuffle=False,
        drop_last=False,
        seed=args.seed,
    )
    module = BigEarthNetV2Module(cfg)
    module.setup("fit")

    hists = {
        "s1": ChannelHistogram(len(S1_BAND_ORDER), SUPPORT["s1"]),
        "s2": ChannelHistogram(len(S2_BAND_ORDER), SUPPORT["s2"]),
    }

    t0 = time.time()
    seen = 0
    for batch in tqdm(module.train_dataloader(), desc="band stats"):
        for sensor, hist in hists.items():
            hist.update(batch[sensor])
        seen += batch["s1"].shape[0]
    elapsed = time.time() - t0
    rate = seen / elapsed if elapsed else float("nan")
    print(
        f"read {seen} patches in {elapsed:.0f}s -> {rate:.1f} patches/s "
        f"with num_workers={args.num_workers}"
    )

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for sensor, hist in hists.items():
        payload = hist.to_payload(sensor, seen)
        payload["throughput_patches_per_second"] = round(rate, 2)
        payload["num_workers"] = args.num_workers
        suffix = "_s1" if sensor == "s1" else ""
        path = out_dir / f"_band_stats_bigearthnet_v2{suffix}.json"
        path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {path}")
        for i, band in enumerate(payload["bands"]):
            print(
                f"  {band:4s} min {payload['min'][i]:9.3f}  max {payload['max'][i]:9.3f}  "
                f"mean {payload['mean'][i]:9.3f}  std {payload['std'][i]:8.3f}  "
                f"p1 {payload['percentiles']['1.0'][i]:9.3f}  "
                f"p99 {payload['percentiles']['99.0'][i]:9.3f}"
            )


if __name__ == "__main__":
    main()
