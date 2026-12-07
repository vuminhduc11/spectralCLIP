"""Make a sample 12-band Sentinel-2 GeoTIFF for testing the classifier UI.

Stitches a grid of real BigEarthNet val patches into one georeferenced scene so
you have something to drag into the "Classify GeoTIFF" page without hunting for
a real product. Output is a 12-band GeoTIFF in canonical band order
(B01..B12) with a UTM CRS and 10 m pixels.

  python scripts/make_sample_geotiff.py --grid 6 --out sample_scene.tif
"""
from __future__ import annotations

import argparse

import numpy as np
import rasterio
from rasterio.transform import from_origin

from spectralclip.data.bigearthnet_v2 import BigEarthNetV2Config, BigEarthNetV2Module


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=6, help="grid is grid x grid patches of 120 px")
    ap.add_argument("--out", default="sample_scene.tif")
    ap.add_argument("--epsg", type=int, default=32633)
    args = ap.parse_args()

    dm = BigEarthNetV2Module(BigEarthNetV2Config(split="val", fraction=1.0, normalize=False))
    dm.setup("validate")
    ds = dm._val
    g = args.grid
    # Spread the sampled patches across the split for visual variety.
    step = max(1, len(ds) // (g * g))
    idxs = [min(len(ds) - 1, i * step) for i in range(g * g)]
    patches = [ds[i]["image"].numpy().astype(np.float32) for i in idxs]

    rows = [np.concatenate(patches[r * g:(r + 1) * g], axis=2) for r in range(g)]
    scene = np.concatenate(rows, axis=1)  # (12, 120g, 120g)
    _, H, W = scene.shape

    transform = from_origin(500000, 5100000, 10, 10)  # 10 m pixels, UTM-like origin
    with rasterio.open(
        args.out, "w", driver="GTiff", height=H, width=W, count=12,
        dtype="float32", crs=f"EPSG:{args.epsg}", transform=transform,
    ) as dst:
        dst.write(scene)
    print(f"Wrote {args.out}  ({H}x{W}, 12 bands, EPSG:{args.epsg}, {g*g} tiles)")


if __name__ == "__main__":
    main()
