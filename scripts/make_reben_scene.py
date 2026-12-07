"""Stitch reBEN test patches into a labelled S1 + S2 GeoTIFF scene for the mapping pipeline (thesis 3.11–3.13).

The scene is a mosaic, not a contiguous landscape: patches come from different places and are laid on an
n x n grid of 120 px tiles (10 m pixels, dummy UTM origin). What it gives is ground truth per tile, so the
whole product path -- GeoTIFF write, read, co-registration, tiling, classification -- can be scored.

  --set cloudy : the 1 369 test patches of reBEN's real cloud/shadow set (37 x 37 grid)
  --set clean  : the same number of random clean test patches (fixed seed), as the reference

Writes <out>/<name>/{s2.tif, s1.tif, labels.json}; labels.json maps "row,col" (tile pixel offsets) to
{patch_id, labels}.

  python scripts/make_reben_scene.py --set cloudy --name reben_test_cloudy
  python scripts/make_reben_scene.py --set clean  --name reben_test_clean
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

T = 120


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=("cloudy", "clean"), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "data")) / "scenes")
    args = ap.parse_args()

    packed = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed"
    cloudy = PackedReBENDataset(packed, "cloudy", only_split="test")
    if args.set == "cloudy":
        ds = cloudy
    else:
        full = PackedReBENDataset(packed, "test")
        ds = full.subsample(np.sort(np.random.default_rng(args.seed).choice(len(full), len(cloudy), replace=False)).tolist())
    n = len(ds)
    side = math.ceil(math.sqrt(n))
    s2 = np.zeros((12, side * T, side * T), np.uint16)            # 0 = no data (unused grid cells)
    s1 = np.full((2, side * T, side * T), np.nan, np.float32)
    tiles = {}
    for k in range(n):
        x = ds[k]
        r, c = divmod(k, side)
        s2[:, r * T:(r + 1) * T, c * T:(c + 1) * T] = x["s2"].numpy().astype(np.uint16)
        s1[:, r * T:(r + 1) * T, c * T:(c + 1) * T] = x["s1"].numpy()
        tiles[f"{r * T},{c * T}"] = {"patch_id": x["patch_id"],
                                     "labels": [REBEN_CLASS_NAMES[j] for j in np.flatnonzero(x["label"].numpy())]}

    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", width=side * T, height=side * T, crs="EPSG:32633",
                transform=from_origin(500000, 5500000, 10, 10), compress="deflate")
    with rasterio.open(out / "s2.tif", "w", count=12, dtype="uint16", nodata=0, **prof) as dst:
        dst.write(s2)
    with rasterio.open(out / "s1.tif", "w", count=2, dtype="float32", nodata=np.nan, **prof) as dst:
        dst.write(s1)
        dst.descriptions = ("VV", "VH")
    (out / "labels.json").write_text(json.dumps({"set": args.set, "n": n, "grid": side, "tile_px": T,
                                                 "mosaic": True, "tiles": tiles}, indent=1), encoding="utf-8")
    print(f"{n} patches on a {side} x {side} grid -> {out}")


if __name__ == "__main__":
    main()
