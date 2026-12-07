"""ESA WorldCover 2021 (v200, 10 m) on the grid of a fetched scene, as reference labels for block D (thesis 3.14).

Reads the grid of <scenes>/<name>/s2.tif, finds the WorldCover tiles over it on Planetary Computer and writes
<scenes>/<name>/wc.tif (uint8 WorldCover class codes, nearest-neighbour, 0 = no data).

  python scripts/fetch_worldcover.py --name red_river_cloudy red_river_clear
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", nargs="+", required=True)
    ap.add_argument("--scenes", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "data")) / "scenes")
    args = ap.parse_args()
    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    for name in args.name:
        d = args.scenes / name
        with rasterio.open(d / "s2.tif") as ref:
            prof, crs, transform, w, h = ref.profile, ref.crs, ref.transform, ref.width, ref.height
            bbox = transform_bounds(crs, "EPSG:4326", *ref.bounds)
        items = list(cat.search(collections=["esa-worldcover"], bbox=bbox,
                                query={"esa_worldcover:product_version": {"eq": "2.0.0"}}).items())
        if not items:
            raise SystemExit(f"{name}: no WorldCover v200 tile over {bbox}")
        wc = np.zeros((h, w), np.uint8)
        for it in items:
            with rasterio.open(it.assets["map"].href) as src, WarpedVRT(
                    src, crs=crs, transform=transform, width=w, height=h, resampling=Resampling.nearest, nodata=0) as vrt:
                x = vrt.read(1)
            wc = np.where(wc == 0, x, wc)
        prof.update(count=1, dtype="uint8", nodata=0)
        with rasterio.open(d / "wc.tif", "w", **prof) as dst:
            dst.write(wc[None])
        codes, n = np.unique(wc, return_counts=True)
        print(name, {int(c): round(int(k) / wc.size, 3) for c, k in zip(codes, n)})


if __name__ == "__main__":
    main()
