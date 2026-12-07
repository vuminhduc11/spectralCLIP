"""SpectralCLIP command-line tool -- the operational face of the product (thesis 2.10).

Subcommands (default model: the final Sentinel-1 + Sentinel-2 model C1_ft, block C):

  calibrate    Per-class F1-optimal decision thresholds on validation patches, written next to the
               checkpoint (<cell>.thresholds.json) and picked up automatically by every other command.
  build-index  Run the model over validation patches and write a portable search/browse index
               (embeddings + previews + labels).
  classify     Multi-label classification of patches (.npy with 14 bands = 12 S2 DN + VV, VH dB,
               or 2 bands = radar only; or N validation patches) -> CSV / GeoJSON.
  map          Sentinel-1 GeoTIFF (+ optional Sentinel-2) scene -> geo-referenced GeoJSON map.
  search       Open-vocabulary text->image search over a built index.

Examples:
  python scripts/spectralclip_cli.py calibrate --limit 20000
  python scripts/spectralclip_cli.py map --s1 scene_s1.tif --s2 scene_s2.tif --out map.geojson
  python scripts/spectralclip_cli.py map --s1 scene_s1.tif --out map_radar_only.geojson
  python scripts/spectralclip_cli.py map --s1 scene_s1.tif --s2 scene_s2.tif --out map.csv   # one row per tile
  python scripts/spectralclip_cli.py build-index --limit 1500 --out archive/s1s2
  python scripts/spectralclip_cli.py search --index archive/s1s2 --query "coastal wetland near the sea"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from spectralclip.serve.engine import DEFAULT_CKPT, SpectralCLIPEngine


def _engine(args) -> SpectralCLIPEngine:
    return SpectralCLIPEngine(args.ckpt, cell=args.cell)


def _val(limit: int, seed: int = 0):
    """`limit` fixed random validation patches from the packed arrays (keys s2, s1, label, patch_id)."""
    from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
    ds = PackedReBENDataset(Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed", "val")
    rows = np.sort(np.random.default_rng(seed).choice(len(ds), min(limit, len(ds)), replace=False)).tolist()
    return ds.subsample(rows)


def cmd_calibrate(args) -> None:
    from spectralclip.serve.index import calibrate_thresholds
    eng = _engine(args)
    scores, labels = [], []
    for b in DataLoader(_val(args.limit), batch_size=128, num_workers=4):
        scores.append(eng.classify_scores(b["s2"], b["s1"]).numpy())
        labels.append(b["label"].numpy())
    thr = calibrate_thresholds(np.concatenate(scores), np.concatenate(labels))
    dest = Path(eng.ckpt_path).with_name(Path(eng.ckpt_path).name.replace(".ckpt.pt", ".thresholds.json"))
    dest.write_text(json.dumps({"cell": eng.cell, "n_val": int(sum(len(s) for s in scores)),
                                "criterion": "per-class F1-optimal on validation", "thresholds": thr},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Thresholds for {len(thr)} classes -> {dest}")


def _reben_samples(limit: int):
    """reBEN validation patches with date, satellite, MGRS tile, country and the patch-centre coordinates."""
    import pandas as pd
    import rasterio
    from rasterio.warp import transform as warp_tf
    from spectralclip.serve.geotiff import read_acquisition
    data = Path(os.environ["SPECTRALCLIP_DATA_DIR"])
    root = data / "bigearthnet_v2"
    country = pd.read_parquet(root / "metadata.parquet", columns=["patch_id", "country"]).set_index("patch_id")["country"]
    s1_name = pd.read_parquet(data / "bigearthnet_v2_packed" / "val_index.parquet",
                              columns=["patch_id", "s1_name"]).set_index("patch_id")["s1_name"]
    ds = _val(limit)
    for i in range(len(ds)):
        s = ds[i]
        pid = s["patch_id"]
        tile_dir = pid.rsplit("_", 2)[0]
        with rasterio.open(root / "BigEarthNet-S2" / tile_dir / pid / f"{pid}_B02.tif") as src:
            b = src.bounds
            lon, lat = warp_tf(src.crs, "EPSG:4326", [(b.left + b.right) / 2], [(b.bottom + b.top) / 2])
        a2 = read_acquisition(pid) or {}          # date and satellite from the Sentinel id in the patch name
        a1 = read_acquisition(s1_name.get(pid, "")) or {}
        tile = tile_dir.rsplit("_T", 1)[-1]
        s["info"] = {"patch_id": pid, "date": a2.get("acquisition_datetime", ""), "platform": a2.get("platform", ""),
                     "s1_date": a1.get("acquisition_datetime", ""), "place": f"{country.get(pid, '?')} · ô MGRS {tile}",
                     "lon": round(float(lon[0]), 5), "lat": round(float(lat[0]), 5),
                     "source": "BigEarthNet v2.0 (reBEN), tập kiểm định"}
        yield s


def _vn_samples():
    """1.2 km tiles of the six Vietnamese scenes; reference labels = WorldCover groups (>= 10 % of the tile)."""
    import rasterio
    from adapt_worldcover import NAMES_VI
    from eval_worldcover import REGIONS, truth
    from spectralclip.serve.geotiff import iter_tiles, read_acquisition, read_s1, read_scene
    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    region_vi = {"red_river": "Đồng bằng sông Hồng", "mekong": "Đồng bằng sông Cửu Long", "highlands": "Tây Nguyên"}
    for reg in REGIONS:
        with rasterio.open(base / f"{reg}_clear" / "wc.tif") as src:
            wc = src.read(1)
        for date in ("clear", "cloudy"):
            d = base / f"{reg}_{date}"
            s2, tf, crs = read_scene(d / "s2.tif")
            s1, _, _ = read_s1(d / "s1.tif", tf, crs, s2.shape[1:])
            with rasterio.open(d / "scl.tif") as src:
                scl = src.read(1)
            a2, a1 = read_acquisition(d / "s2.tif") or {}, read_acquisition(d / "s1.tif") or {}
            for patch, ring, col0, row0 in iter_tiles(np.concatenate([s2, s1]), tf, crs):
                t = truth(wc, row0, col0)
                if t is None or torch.isfinite(patch[-2:]).float().mean() < 0.5:
                    continue
                yield {"s2": patch[:12], "s1": torch.nan_to_num(patch[-2:], nan=-20.0),
                       "label_names": [NAMES_VI[g] for g in sorted(t[0])],
                       "info": {"place": f"{region_vi[reg]} · {'ngày quang' if date == 'clear' else 'ngày nhiều mây'}",
                                "scene": f"{reg}_{date}", "date": a2.get("acquisition_datetime", ""),
                                "platform": a2.get("platform", ""), "s1_date": a1.get("acquisition_datetime", ""),
                                "cloud_tile": round(float(np.isin(scl[row0:row0 + 120, col0:col0 + 120], (3, 8, 9, 10)).mean()), 2),
                                "lon": round(sum(p[0] for p in ring[:4]) / 4, 5), "lat": round(sum(p[1] for p in ring[:4]) / 4, 5),
                                "source": "Sentinel-2 L2A + Sentinel-1 RTC, Microsoft Planetary Computer"}}


def cmd_build_index(args) -> None:
    from spectralclip.serve.index import build_index
    eng = _engine(args)
    if args.source == "vn":
        if args.head:
            eng.load_head(args.head)
        out = build_index(eng, _vn_samples(), args.out, limit=args.limit,
                          title="Cảnh Việt Nam (6 cảnh, 3 vùng)",
                          description="Các ô 1,2 × 1,2 km của 6 cảnh Sentinel-2 + Sentinel-1 năm 2023–2024: đồng bằng sông "
                                      "Hồng (Nam Định), đồng bằng sông Cửu Long (Sóc Trăng), Tây Nguyên (Buôn Ma Thuột), mỗi "
                                      "vùng một ngày quang và một ngày nhiều mây.",
                          label_source="Nhãn tham chiếu: nhóm ESA WorldCover 2021 chiếm ≥ 10 % ô")
    else:
        out = build_index(eng, _reben_samples(args.limit), args.out, limit=args.limit,
                          title=f"reBEN – châu Âu ({args.limit} mảnh)",
                          description=f"{args.limit} mảnh 1,2 × 1,2 km lấy ngẫu nhiên (hạt giống 0) từ tập kiểm định "
                                      "BigEarthNet v2.0: Sentinel-2 + Sentinel-1, 10 nước châu Âu, chụp 06/2017 – 05/2018.",
                          label_source="Nhãn tham chiếu: 19 lớp CORINE của reBEN")
    print(f"Index written to {out}")


def cmd_classify(args) -> None:
    eng = _engine(args)
    if args.from_dataset:
        ds = _val(args.from_dataset)
        items = [{"s2": ds[i]["s2"].float(), "s1": ds[i]["s1"].float(), "id": ds[i]["patch_id"],
                  "gt": [eng.class_names[j] for j, v in enumerate(ds[i]["label"]) if v > 0]} for i in range(len(ds))]
    else:
        items = []
        for p in map(Path, args.inputs):
            a = torch.as_tensor(np.load(p)).float()
            if a.shape[0] not in (14, 2):
                raise SystemExit(f"{p}: expected 14 (12 S2 + VV, VH) or 2 (VV, VH) bands, got {a.shape[0]}")
            items.append({"s2": a[:12] if a.shape[0] == 14 else None, "s1": a[-2:], "id": p.stem, "gt": []})

    rows = []
    for it in items:
        pr = eng.classify(None if it["s2"] is None else it["s2"][None], it["s1"][None], threshold=args.threshold)[0]
        rows.append({"id": it["id"], "mode": pr.mode, "c_hat": round(pr.c_hat, 3),
                     "predicted": ";".join(pr.labels), "ground_truth": ";".join(it["gt"]),
                     "top_score": round(max(pr.scores.values()), 4)})

    out = Path(args.out)
    if out.suffix == ".geojson":
        feats = [{"type": "Feature", "properties": r, "geometry": None} for r in rows]
        out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, indent=2, ensure_ascii=False),
                       encoding="utf-8")
    else:
        with out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Classified {len(rows)} patches -> {out}")


def cmd_map(args) -> None:
    from spectralclip.serve.geotiff import classify_scene
    eng = _engine(args)
    if args.head:  # e.g. the Vietnam head: 8 WorldCover groups, Vietnamese names
        eng.load_head(args.head)
    fc = classify_scene(eng, args.s2, args.s1, tile=args.tile, stride=args.stride, threshold=args.threshold)
    out = Path(args.out)
    if out.suffix == ".csv":  # one row per tile for GIS tools; GeoJSON otherwise
        from spectralclip.serve.geotiff import feature_collection_csv
        out.write_text(feature_collection_csv(fc), encoding="utf-8-sig")  # BOM: Excel reads Vietnamese names
    else:
        out.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    m = fc["meta"]
    print(f"Mapped {m['tiles']} tiles ({m['tiles_s1_only']} from radar only) -> {out}")


def cmd_search(args) -> None:
    from spectralclip.serve.index import ArchiveIndex
    idx = ArchiveIndex(args.index)
    eng = SpectralCLIPEngine(idx.meta["ckpt"], cell=args.cell)
    hits = idx.search(eng, args.query, topk=args.topk)
    print(f"Top {args.topk} for: \"{args.query}\"")
    for h in hits:
        print(f"  #{h.rank:2d}  patch {h.patch_id:5d}  sim={h.score:.3f}  labels={h.gt_labels}  [{h.preview}]")


def main() -> None:
    ap = argparse.ArgumentParser(prog="spectralclip", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
        p.add_argument("--cell", default="C1_ft", help="block-B/C cell of the checkpoint (configs/experiment/block_b.yaml)")

    k = sub.add_parser("calibrate", help="per-class thresholds on validation patches")
    model_args(k)
    k.add_argument("--limit", type=int, default=20000)
    k.set_defaults(func=cmd_calibrate)

    b = sub.add_parser("build-index", help="build a search/browse index")
    model_args(b)
    b.add_argument("--limit", type=int, default=1500)
    b.add_argument("--source", choices=("reben", "vn"), default="reben",
                   help="reben: validation patches (Europe); vn: tiles of the Vietnamese scenes")
    b.add_argument("--head", default=None, help="label head for --source vn, e.g. paper/tables/block_d/vn_head_C1_ft.pt")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_build_index)

    c = sub.add_parser("classify", help="batch multi-label classification -> CSV/GeoJSON")
    model_args(c)
    c.add_argument("--inputs", nargs="*", default=[], help=".npy patches: 14 bands (12 S2 + VV, VH dB) or 2 (S1)")
    c.add_argument("--from-dataset", type=int, default=0, help="use N validation patches instead")
    c.add_argument("--threshold", type=float, default=None, help="override with a single threshold")
    c.add_argument("--out", default="predictions.csv")
    c.set_defaults(func=cmd_classify)

    s = sub.add_parser("search", help="open-vocabulary text->image search")
    s.add_argument("--index", required=True)
    s.add_argument("--cell", default="C1_ft")
    s.add_argument("--query", required=True)
    s.add_argument("--topk", type=int, default=12)
    s.set_defaults(func=cmd_search)

    m = sub.add_parser("map", help="Sentinel-1 (+ optional Sentinel-2) GeoTIFF -> geo-referenced GeoJSON map")
    model_args(m)
    m.add_argument("--s1", required=True, help="2-band VV, VH GeoTIFF or a directory with VV and VH rasters")
    m.add_argument("--s2", default=None, help="12-band GeoTIFF or per-band directory; omit for radar-only mapping")
    m.add_argument("--tile", type=int, default=120)
    m.add_argument("--stride", type=int, default=None)
    m.add_argument("--threshold", type=float, default=None)
    m.add_argument("--head", default=None,
                   help="adapted label head, e.g. paper/tables/block_d/vn_head_C1_ft.pt (8 WorldCover groups, Vietnamese)")
    m.add_argument("--out", default="landcover_map.geojson", help=".geojson (default) or .csv (one row per tile)")
    m.set_defaults(func=cmd_map)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
