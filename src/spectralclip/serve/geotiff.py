"""Real Sentinel-1 + Sentinel-2 GeoTIFF ingestion: read -> co-register -> tile -> classify -> GeoJSON map.

Sentinel-1 (VV, VH) is required; Sentinel-2 is optional. Where Sentinel-2 is missing -- no
optical file at all, or no-data (all-zero) areas inside the optical scene -- tiles are
classified from radar alone (the all-weather mode, thesis 2.10.3). Radar given in linear
power (e.g. Planetary Computer's RTC product) is converted to dB; radar already in dB
(reBEN convention) is used as is. Radar is reprojected onto the optical 10 m grid.

Two optical input forms are supported (see :func:`read_scene`):

  * a single multi-band GeoTIFF with the 12 canonical bands
    (B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12) in that order; or
  * a directory of per-band GeoTIFFs (e.g. ``B02.tif`` ...), possibly at the
    native Sentinel-2 resolutions (10/20/60 m), which are resampled onto a
    common 10 m grid.

The scene is cut into patch-sized windows, each window is classified, and each
window's pixel bounds are projected to WGS-84 (EPSG:4326) so the result is a
GeoJSON ``FeatureCollection`` of geo-referenced polygons carrying the predicted
land-cover labels -- ready to drop on a web map or load in any GIS.
"""

from __future__ import annotations

import base64
import io
import itertools
import re
from pathlib import Path

import numpy as np
import torch

# Canonical 12-band order (B10 cirrus excluded, matching the project convention).
CANONICAL_BANDS: tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12",
)


def _find_band_file(directory: Path, band: str) -> Path | None:
    """Locate the per-band file for ``band`` (case-insensitive, common suffixes)."""
    pat = re.compile(rf"(^|[_\-]){re.escape(band)}([_\-.]|$)", re.IGNORECASE)
    for p in sorted(directory.iterdir()):
        if p.suffix.lower() in {".tif", ".tiff", ".jp2"} and pat.search(p.stem + p.suffix):
            return p
    return None


def read_scene(source: str | Path):
    """Read a 12-band scene -> (array (12, H, W) float32, transform, crs).

    ``source`` may be a single multi-band GeoTIFF or a directory of per-band
    rasters resampled onto the 10 m grid of the visible bands.
    """
    import rasterio
    from rasterio.enums import Resampling

    source = Path(source)
    if source.is_file():
        with rasterio.open(source) as src:
            if src.count < 12:
                raise ValueError(
                    f"Expected >=12 bands in {source.name}; got {src.count}. "
                    "Provide a 12-band GeoTIFF (B01..B12 order) or a per-band directory."
                )
            arr = src.read(indexes=list(range(1, 13))).astype(np.float32)
            return arr, src.transform, src.crs

    if source.is_dir():
        # Reference grid = first available 10 m band (B02/B03/B04/B08).
        ref = None
        for b in ("B02", "B03", "B04", "B08"):
            f = _find_band_file(source, b)
            if f is not None:
                ref = f
                break
        if ref is None:
            raise ValueError(f"No 10 m reference band (B02/03/04/08) found in {source}.")
        with rasterio.open(ref) as r:
            H, W, transform, crs = r.height, r.width, r.transform, r.crs

        # The model reads 10 of the 12 bands; a missing one of those is not "no data" but a different sensor or an
        # incomplete product (e.g. PlanetScope: no red-edge B06/B07, no SWIR B11/B12) -- refuse rather than map garbage.
        needed = {"B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"}
        missing = sorted(b for b in needed if _find_band_file(source, b) is None)
        if missing:
            raise ValueError(f"Bands {missing} are missing in {source.name}: the model needs the 10 Sentinel-2 bands "
                             "B02-B08, B8A, B11, B12 (only B01 and B09 may be absent).")
        bands = []
        for b in CANONICAL_BANDS:
            f = _find_band_file(source, b)
            if f is None:                      # B01 / B09 only (atmospheric bands the model does not read)
                bands.append(np.zeros((H, W), dtype=np.float32))
                continue
            with rasterio.open(f) as src:
                bands.append(src.read(
                    1, out_shape=(H, W), resampling=Resampling.bilinear,
                ).astype(np.float32))
        return np.stack(bands, axis=0), transform, crs

    raise FileNotFoundError(f"Scene source not found: {source}")


def read_s1(source: str | Path, ref_transform=None, ref_crs=None, ref_shape: tuple[int, int] | None = None):
    """Read Sentinel-1 -> (array (2, H, W) float32 sigma0 dB in VV, VH order, transform, crs).

    ``source``: a 2-band GeoTIFF (band 1 VV, band 2 VH) or a directory holding one file whose
    name contains ``vv`` and one containing ``vh``. If a reference grid is given the radar is
    reprojected onto it (bilinear). Linear power (median of valid pixels in (0, 1)) -> 10 log10.
    """
    import rasterio
    from rasterio.warp import Resampling, reproject

    source = Path(source)
    if source.is_dir():
        files = [_find_band_file(source, b) for b in ("VV", "VH")]
        if None in files:
            raise ValueError(f"Need one VV and one VH raster in {source}.")
    elif source.is_file():
        files = [source]
    else:
        raise FileNotFoundError(f"Radar source not found: {source}")

    layers, transform, crs = [], None, None
    for f in files:
        with rasterio.open(f) as src:
            n = 2 if len(files) == 1 else 1
            if src.count < n:
                raise ValueError(f"{f.name}: expected {n} band(s) (VV, VH); got {src.count}.")
            transform, crs = src.transform, src.crs
            for i in range(1, n + 1):
                data = src.read(i).astype(np.float32)
                if ref_shape is not None:
                    out = np.full(ref_shape, np.nan, dtype=np.float32)
                    reproject(data, out, src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                              dst_transform=ref_transform, dst_crs=ref_crs, dst_nodata=np.nan,
                              resampling=Resampling.bilinear)
                    data = out
                layers.append(data)
    arr = np.stack(layers[:2])
    valid = np.isfinite(arr) & (arr != 0)
    if valid.any() and 0 < np.median(arr[valid]) < 1:   # linear power -> dB
        arr = np.where(valid, 10 * np.log10(np.clip(arr, 1e-6, None)), np.nan)
    arr[~np.isfinite(arr) | (arr == 0)] = np.nan       # outside the swath: no data (handled per tile)
    return arr.astype(np.float32), (ref_transform or transform), (ref_crs or crs)


def _tile_polygon_lonlat(transform, crs, col0: int, row0: int, t: int):
    """Pixel window corners -> closed WGS-84 lon/lat ring."""
    from pyproj import Transformer
    corners_px = [(col0, row0), (col0 + t, row0), (col0 + t, row0 + t), (col0, row0 + t)]
    xs, ys = [], []
    for c, r in corners_px:
        x, y = transform * (c, r)              # pixel -> CRS coords
        xs.append(x); ys.append(y)
    if crs is not None and crs.to_epsg() != 4326:
        tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lons, lats = tf.transform(xs, ys)
    else:
        lons, lats = xs, ys
    ring = [[float(lon), float(lat)] for lon, lat in zip(lons, lats)]
    ring.append(ring[0])
    return ring


# ---------------------------------------------------------------- acquisition metadata (when the image was taken)
ACQ_TAGS = ("ACQUISITION_DATETIME", "PLATFORM", "PRODUCT_ID", "PRODUCTS_MOSAICKED", "CLOUD_COVER",
            "PROCESSING_BASELINE", "PRODUCT_TYPE", "SOURCE")
_SENTINEL_ID = re.compile(r"(S[12][A-D])_\w*?(\d{8}T\d{6})")  # e.g. S2B_MSIL2A_20240827T031539..., S1A_IW_GRDH_1SDV_2024...


def scene_acquisition_tags(meta: dict, sensor: str) -> dict:
    """GeoTIFF tags for the s2.tif / s1.tif of a scene from its meta.json (scripts/fetch_scene_pc.py)."""
    if sensor == "s2":
        items = meta.get("s2_items_mosaicked") or [meta["s2_item"]]
        return {"ACQUISITION_DATETIME": meta["s2_datetime"], "PLATFORM": _platform(meta["s2_item"]),
                "PRODUCT_ID": meta["s2_item"], "PRODUCTS_MOSAICKED": ";".join(items),
                "CLOUD_COVER": str(meta.get("s2_scene_cloud_cover", "")),
                "PROCESSING_BASELINE": str(meta.get("s2_processing_baseline", "")),
                "PRODUCT_TYPE": "Sentinel-2 L2A (DN, +1000 offset removed)", "SOURCE": "Microsoft Planetary Computer"}
    items = [i[0] if isinstance(i, (list, tuple)) else i for i in (meta.get("s1_items_mosaicked") or [meta["s1_item"]])]
    return {"ACQUISITION_DATETIME": meta["s1_datetime"], "PLATFORM": _platform(meta["s1_item"]),
            "PRODUCT_ID": meta["s1_item"], "PRODUCTS_MOSAICKED": ";".join(items),
            "PRODUCT_TYPE": meta.get("s1_product", "Sentinel-1"), "SOURCE": "Microsoft Planetary Computer"}


def write_acquisition_tags(path: str | Path, tags: dict) -> None:
    import rasterio
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(**{k: v for k, v in tags.items() if k in ACQ_TAGS and v not in (None, "")})


def _platform(product_id: str) -> str:
    m = _SENTINEL_ID.search(product_id or "")
    return f"Sentinel-{m.group(1)[1]}{m.group(1)[2]}" if m else ""


def read_acquisition(source: str | Path | None, name_hint: str | None = None) -> dict | None:
    """When the image was taken: GeoTIFF tags first, else the Sentinel product id in the file name (or name_hint,
    e.g. the original name of an uploaded file). None when nothing is known -- the UI then warns."""
    if source is None:
        return None
    import rasterio
    p, tags = Path(source), {}
    names = [name_hint or "", p.name]
    if p.is_file():
        with rasterio.open(p) as src:
            tags = src.tags()
    elif p.is_dir():
        names += [f.name for f in sorted(p.glob("*.tif*"))]
    out = {k.lower(): tags[k] for k in ACQ_TAGS if tags.get(k)}
    if "acquisition_datetime" not in out:
        for n in [out.get("product_id", "")] + names:
            m = _SENTINEL_ID.search(n)
            if m:
                t = m.group(2)
                out.update(acquisition_datetime=f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[9:11]}:{t[11:13]}:{t[13:15]}Z",
                           platform=f"Sentinel-{m.group(1)[1]}{m.group(1)[2]}", inferred_from="file name")
                break
    return out or None


def _acquisition(s2_source, s1_source, names: dict) -> dict:
    s2 = read_acquisition(s2_source, names.get("s2"))
    s1 = read_acquisition(s1_source, names.get("s1"))
    return {"s2": s2, "s1": s1, "s1_s2_gap_hours": _gap_hours(s2, s1)}


def _gap_hours(a: dict | None, b: dict | None) -> float | None:
    from datetime import datetime
    try:
        ta, tb = (datetime.fromisoformat(x["acquisition_datetime"].replace("Z", "+00:00")) for x in (a, b))
        return round(abs((ta - tb).total_seconds()) / 3600, 1)
    except (TypeError, KeyError, ValueError):
        return None


def scene_preview(arr: np.ndarray, has_s2: bool, transform, crs, max_px: int = 1024) -> dict:
    """Down-sampled PNG of the scene for the web map: true colour (B04, B03, B02) / 3000, else S1 VV in [-25, 0] dB.

    ``bounds`` is the scene's WGS-84 box ([[south, west], [north, east]]) for a Leaflet image overlay; the UTM grid
    is drawn axis-aligned on Web Mercator, which is close enough for a visual check at scene scale.
    """
    from PIL import Image

    step = max(1, -(-max(arr.shape[1:]) // max_px))
    if has_s2:
        img = np.clip(arr[[3, 2, 1], ::step, ::step].transpose(1, 2, 0) / 3000.0, 0, 1)
    else:
        img = np.clip((np.nan_to_num(arr[-2, ::step, ::step], nan=-25.0) + 25.0) / 25.0, 0, 1)
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(buf, format="PNG")
    h, w = arr.shape[1:]
    corners = [_tile_polygon_lonlat(transform, crs, c, r, 0)[0] for c, r in ((0, 0), (w, 0), (w, h), (0, h))]
    lons, lats = [p[0] for p in corners], [p[1] for p in corners]
    return {"png": base64.b64encode(buf.getvalue()).decode("ascii"),
            "bounds": [[min(lats), min(lons)], [max(lats), max(lons)]],
            "kind": "S2 RGB" if has_s2 else "S1 VV"}


def iter_tiles(arr: np.ndarray, transform, crs, tile: int = 120, stride: int | None = None):
    """Yield (patch_tensor (C, t, t), lon/lat ring, col0, row0) over the scene."""
    stride = stride or tile
    _, H, W = arr.shape
    for row0 in range(0, H - tile + 1, stride):
        for col0 in range(0, W - tile + 1, stride):
            patch = arr[:, row0:row0 + tile, col0:col0 + tile]
            yield (
                torch.from_numpy(patch.copy()),
                _tile_polygon_lonlat(transform, crs, col0, row0, tile),
                col0, row0,
            )


def classify_scene(
    engine,
    s2_source: str | Path | None,
    s1_source: str | Path,
    tile: int = 120,
    stride: int | None = None,
    threshold: float | None = None,
    batch_size: int = 32,
    max_tiles: int | None = None,
    s2_nodata_fraction: float = 0.5,
    s1_nodata_fraction: float = 0.5,
    s1_offset_db: tuple[float, float] | None = None,
    return_embeddings: bool = False,
    names: dict | None = None,
):
    """Tile a co-registered S1 (+ optional S2) scene, classify every tile, return a GeoJSON FeatureCollection.

    A tile whose optical pixels are all-zero (no-data) over more than ``s2_nodata_fraction`` of its area is
    classified from radar alone. A tile with more than ``s1_nodata_fraction`` of its radar missing is not
    classified (radar is required); the rest of the radar gaps are filled with the tile's per-band mean.
    An optical-only model (mode ``s2_only``) skips tiles without optical data. ``s1_offset_db`` (VV, VH) is added to
    the radar before classification (test-time radiometric alignment, thesis block D).

    Every feature carries the multi-label output: ``labels`` (all classes above their threshold) and ``scores`` (the
    probability of every class); ``dominant`` only drives the map colour. With ``return_embeddings`` the result is
    ``(feature_collection, embeddings)``, the (n_features, D) fused image embeddings in feature order, for zero-shot
    text queries on the mapped scene.
    """
    optical_only = getattr(getattr(engine, "encoder", None), "mode", "") == "s2_only"
    if s1_source is None:  # optical-only mapping: needs the optical-only model, the fusion model always uses radar
        if s2_source is None or not optical_only:
            raise ValueError("Without Sentinel-1 the scene needs Sentinel-2 and the optical-only model "
                             "(the fusion model was never trained without radar)")
        s2, transform, crs = read_scene(s2_source)
        arr = np.concatenate([s2, np.zeros((2, *s2.shape[1:]), np.float32)])  # radar slots unused by s2_only
    elif s2_source is not None:
        s2, transform, crs = read_scene(s2_source)
        s1, _, _ = read_s1(s1_source, transform, crs, s2.shape[1:])
        arr = np.concatenate([s2, s1])
    else:
        arr, transform, crs = read_s1(s1_source)
    if s1_offset_db is not None:
        arr[-2:] += np.asarray(s1_offset_db, np.float32)[:, None, None]
    stride_ = stride or tile
    n_total = ((arr.shape[1] - tile) // stride_ + 1) * ((arr.shape[2] - tile) // stride_ + 1)
    tiles = iter_tiles(arr, transform, crs, tile=tile, stride=stride)  # lazy: one batch of tile copies at a time
    if max_tiles is not None:
        tiles = itertools.islice(tiles, max_tiles)

    features, embs, n_s1_only, n_skipped, n_seen = [], [], 0, 0, 0
    while chunk := list(itertools.islice(tiles, batch_size)):
        n_seen += len(chunk)
        x = torch.stack([c[0].float() for c in chunk])
        s1 = x[:, -2:]
        s1_ok = torch.isfinite(s1).float().mean((1, 2, 3)) >= 1 - s1_nodata_fraction
        fill = torch.nan_to_num(torch.nanmean(s1, dim=(2, 3), keepdim=True), nan=-20.0)
        s1 = torch.where(torch.isfinite(s1), s1, fill)
        if s2_source is None:
            has_s2 = torch.zeros(len(chunk), dtype=torch.bool)
        else:
            has_s2 = (x[:, :12] == 0).all(1).float().mean((1, 2)) <= s2_nodata_fraction
        preds = [None] * len(chunk)
        groups = ((has_s2 & s1_ok, x[:, :12]),) if optical_only else ((has_s2 & s1_ok, x[:, :12]), (~has_s2 & s1_ok, None))
        for keep, s2_in in groups:
            idx = keep.nonzero().flatten().tolist()
            if idx:
                out = engine.classify(None if s2_in is None else s2_in[idx], s1[idx], threshold=threshold)
                for j, pr in zip(idx, out):
                    preds[j] = pr
        n_s1_only += 0 if optical_only else int((~has_s2 & s1_ok).sum())
        if optical_only:  # the optical-only model has no c_hat of its own: estimate it so cloudy tiles are flagged
            from spectralclip.models.fusion import cloud_estimate
            c_opt = cloud_estimate(x[:, :12], engine.encoder.thr).tolist()
            for j, pr in enumerate(preds):
                if pr is not None:
                    pr.c_hat, pr.mode = c_opt[j], "S2 only"
        for (_, ring, col0, row0), pr in zip(chunk, preds):
            if pr is None:
                n_skipped += 1
                continue
            top = max(pr.scores.items(), key=lambda kv: kv[1])
            if return_embeddings:
                embs.append(pr.extra["emb"])
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "labels": pr.labels,
                    "scores": {k: round(v, 3) for k, v in pr.scores.items()},
                    "dominant": top[0],
                    "dominant_score": round(top[1], 4),
                    "c_hat": round(pr.c_hat, 3),
                    "mode": pr.mode,
                    "col": col0, "row": row0,
                },
            })
    fc = {
        "type": "FeatureCollection",
        "features": features,
        "meta": {
            "tiles": len(features),
            "tiles_total": n_total,
            "tiles_truncated": n_total - n_seen,     # > 0 only when the caller set max_tiles
            "tiles_s1_only": n_s1_only,
            "tiles_skipped": n_skipped,
            "preview": scene_preview(arr, s2_source is not None, transform, crs),
            "acquisition": _acquisition(s2_source, s1_source, names or {}),
            "tile_px": tile,
            "crs": str(crs),
            "s2_source": None if s2_source is None else str(s2_source),
            "s1_source": str(s1_source),
        },
    }
    if return_embeddings:
        return fc, (torch.stack(embs) if embs else torch.zeros(0, 1))
    return fc


def feature_collection_csv(fc: dict) -> str:
    """One CSV row per mapped tile, for GIS tools without GeoJSON support (thesis 2.10 / Ch.3: GeoJSON and CSV output).

    Columns: col, row, lon, lat (tile centre, WGS-84), mode, c_hat, dominant, dominant_score, labels (';'-joined),
    then one probability column per class in the order of the first feature's scores.
    """
    import csv

    feats = fc["features"]
    classes = list(feats[0]["properties"]["scores"]) if feats else []
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["col", "row", "lon", "lat", "mode", "c_hat", "dominant", "dominant_score", "labels", *classes])
    for f in feats:
        p, ring = f["properties"], f["geometry"]["coordinates"][0][:-1]   # closed ring: drop the repeated vertex
        lon = sum(x for x, _ in ring) / len(ring)
        lat = sum(y for _, y in ring) / len(ring)
        w.writerow([p["col"], p["row"], round(lon, 6), round(lat, 6), p["mode"], p["c_hat"], p["dominant"],
                    p["dominant_score"], ";".join(p["labels"]), *(p["scores"][c] for c in classes)])
    return buf.getvalue()
