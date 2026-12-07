"""Fetch a real, co-registered Sentinel-2 L2A + Sentinel-1 scene from Microsoft Planetary Computer (thesis 3.11–3.14).

For a bounding box and a date window it picks the Sentinel-2 L2A item whose scene cloud cover lies in
[--min-cloud, --max-cloud] (preferring full coverage of the box, then the date closest to the window centre)
and the Sentinel-1 RTC item closest in time over the same area, then writes on one 10 m grid (optical UTM CRS):

  <out>/<name>/s2.tif     12 bands B01..B12 (no B10), uint16 L2A DN in the reBEN convention
                          (the +1000 BOA offset of processing baseline >= 04.00 is removed); 0 = no data
  <out>/<name>/s1.tif     2 bands VV, VH, float32 dB (RTC gamma0 -> 10 log10); NaN outside the swath
  <out>/<name>/scl.tif    Sentinel-2 scene classification layer (ESA), for cloud statistics only
  <out>/<name>/meta.json  item ids, dates, cloud cover, processing baseline, grid, caveats

Caveat (also in meta.json): the RTC product is terrain-flattened gamma0, reBEN stores sigma0 -- a small
radiometric domain shift on top of the geographic one.

  python scripts/fetch_scene_pc.py --name red_river_cloudy --bbox 105.85 20.35 106.05 20.55 \
      --start 2024-02-01 --end 2024-04-30 --min-cloud 30 --max-cloud 80
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")


def _when(item) -> datetime:
    return datetime.fromisoformat(item.properties["datetime"].replace("Z", "+00:00"))


def _day(s: str) -> datetime:
    return datetime.fromisoformat(f"{s}T00:00:00+00:00")


def _read(href: str, crs, transform, width: int, height: int, resampling: Resampling, dtype="float32"):
    with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=transform, width=width, height=height,
                                                 resampling=resampling, src_nodata=src.nodata, nodata=0) as vrt:
        return vrt.read(1, out_dtype=dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--min-cloud", type=float, default=0.0, help="scene-level eo:cloud_cover, percent")
    ap.add_argument("--max-cloud", type=float, default=10.0)
    ap.add_argument("--s1-days", type=int, default=12, help="max |S1 date - S2 date| in days")
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "data")) / "scenes")
    args = ap.parse_args()

    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    all_s2 = list(cat.search(collections=["sentinel-2-l2a"], bbox=args.bbox, datetime=f"{args.start}/{args.end}").items())
    s2_items = [it for it in all_s2 if args.min_cloud <= it.properties["eo:cloud_cover"] <= args.max_cloud]
    if not s2_items:
        raise SystemExit("no Sentinel-2 item in the cloud-cover range")
    mid = _day(args.start) + (_day(args.end) - _day(args.start)) / 2
    s2 = min(s2_items, key=lambda it: (it.properties.get("s2:nodata_pixel_percentage", 0) > 5, abs(_when(it) - mid)))
    t = _when(s2)
    window = f"{(t - timedelta(days=args.s1_days)).date()}/{(t + timedelta(days=args.s1_days)).date()}"
    s1_items = sorted(cat.search(collections=["sentinel-1-rtc"], bbox=args.bbox, datetime=window).items(),
                      key=lambda it: abs(_when(it) - t))
    if not s1_items:
        raise SystemExit(f"no Sentinel-1 RTC item within {args.s1_days} days of {t.date()}")
    s1 = s1_items[0]
    # the box may straddle MGRS tiles / S1 frames: fill gaps from the same S2 datatake (same day) and the
    # next-closest S1 acquisitions
    s2_same_day = [s2] + [it for it in all_s2 if it.id != s2.id and _when(it).date() == t.date()]

    # target grid: the optical CRS, 10 m pixels snapped to the 10 m lattice, covering the bbox
    with rasterio.open(s2.assets["B02"].href) as ref:
        crs = ref.crs
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *args.bbox)
    left, top = np.floor(left / 10) * 10, np.ceil(top / 10) * 10
    width, height = int(np.ceil((right - left) / 10)), int(np.ceil((top - bottom) / 10))
    transform = from_origin(left, top, 10, 10)

    baseline = s2.properties.get("s2:processing_baseline", "00.00")
    offset = 1000 if baseline >= "04.00" else 0  # per item below; recorded for the primary item
    s2_arr = np.zeros((12, height, width), np.uint16)
    scl = np.zeros((height, width), np.uint8)
    s2_used = []
    for it in s2_same_day:
        if (s2_arr[1] > 0).all():
            break
        off = 1000 if it.properties.get("s2:processing_baseline", "00.00") >= "04.00" else 0
        gap = s2_arr[1] == 0
        for i, b in enumerate(S2_BANDS):
            x = _read(it.assets[b].href, crs, transform, width, height, Resampling.bilinear)
            s2_arr[i] = np.where(gap & (x > 0), np.clip(x - off, 1, 65535), s2_arr[i])
        sc = _read(it.assets["SCL"].href, crs, transform, width, height, Resampling.nearest, dtype="uint8")
        scl = np.where(gap, sc, scl)
        s2_used.append(it.id)
    s1_arr = np.full((2, height, width), np.nan, np.float32)
    s1_used = []
    for it in s1_items:
        if np.isfinite(s1_arr[0]).mean() > 0.99:
            break
        gap = ~np.isfinite(s1_arr[0])
        for i, pol in enumerate(("vv", "vh")):
            x = _read(it.assets[pol].href, crs, transform, width, height, Resampling.bilinear)
            s1_arr[i] = np.where(gap & (x > 0), 10 * np.log10(np.clip(x, 1e-6, None)), s1_arr[i])
        s1_used.append((it.id, it.properties["datetime"]))

    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", width=width, height=height, crs=crs, transform=transform, compress="deflate")
    with rasterio.open(out / "s2.tif", "w", count=12, dtype="uint16", nodata=0, **prof) as dst:
        dst.write(s2_arr)
        dst.descriptions = S2_BANDS
    with rasterio.open(out / "s1.tif", "w", count=2, dtype="float32", nodata=np.nan, **prof) as dst:
        dst.write(s1_arr)
        dst.descriptions = ("VV", "VH")
    with rasterio.open(out / "scl.tif", "w", count=1, dtype="uint8", nodata=0, **prof) as dst:
        dst.write(scl[None])

    meta = {
        "name": args.name, "bbox_wgs84": args.bbox,
        "s2_item": s2.id, "s2_datetime": s2.properties["datetime"], "s2_scene_cloud_cover": s2.properties["eo:cloud_cover"],
        "s2_processing_baseline": baseline, "s2_offset_removed": offset, "s2_items_mosaicked": s2_used,
        "s2_nodata_fraction": round(float((s2_arr[1] == 0).mean()), 4),
        "s1_item": s1.id, "s1_datetime": s1.properties["datetime"], "s1_items_mosaicked": s1_used,
        "s1_nodata_fraction": round(float(1 - np.isfinite(s1_arr[0]).mean()), 4),
        "s1_product": "sentinel-1-rtc (gamma0, terrain-flattened)",
        # SCL: 3 cloud shadow, 8/9 cloud medium/high probability, 10 thin cirrus
        "aoi_cloud_fraction_scl": round(float(np.isin(scl, (8, 9, 10)).mean()), 4),
        "aoi_shadow_fraction_scl": round(float((scl == 3).mean()), 4),
        "grid": {"crs": str(crs), "width": width, "height": height, "pixel_m": 10},
        "caveat": "S1 RTC is gamma0 (reBEN uses sigma0); S2 harmonised to the pre-04.00 DN convention.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # the acquisition time travels with the images themselves (read back by serve.geotiff.read_acquisition)
    from spectralclip.serve.geotiff import scene_acquisition_tags, write_acquisition_tags
    for sensor in ("s2", "s1"):
        write_acquisition_tags(out / f"{sensor}.tif", scene_acquisition_tags(meta, sensor))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
