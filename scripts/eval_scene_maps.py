"""Score the land-cover mapping pipeline on scenes (thesis 3.11–3.14).

Runs the product path (serve.geotiff.classify_scene: read -> co-register -> tile -> classify) for the final
fusion model C1_ft and the optical-only model R1_ft of the same regime.

  labelled  --scene NAME            reBEN mosaic built by make_reben_scene.py: per-tile example-based F1 of the
                                    thresholded labels vs reBEN labels, and whether the dominant class is a
                                    true label.
  unlabelled --scene CLOUDY --reference CLEAR
                                    two dates of the same box (fetch_scene_pc.py): agreement of the cloudy-date
                                    map with the clear-date map of the *same model*, per tile, binned by the
                                    tile's SCL cloud + shadow fraction on the cloudy date.

Writes paper/tables/scenes/<scene>.json and docs/data/figures/scene_<scene>.png.

  python scripts/eval_scene_maps.py --scene reben_test_cloudy
  python scripts/eval_scene_maps.py --scene red_river_cloudy --reference red_river_clear
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES
from spectralclip.serve.engine import ROOT, SpectralCLIPEngine
from spectralclip.serve.geotiff import classify_scene

MODELS = {"C1_ft": "fusion S1+S2 (C1_ft)", "R1_ft": "optical only (R1_ft)"}
BINS = [(0.0, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01)]


def run(eng, d: Path):
    fc = classify_scene(eng, d / "s2.tif", d / "s1.tif", max_tiles=100000)
    return {(f["properties"]["row"], f["properties"]["col"]): f["properties"] for f in fc["features"]}, fc["meta"]


def f1(pred: set, gt: set) -> float:
    return 2 * len(pred & gt) / (len(pred) + len(gt)) if pred or gt else 1.0


def raster(tiles: dict, h: int, w: int, t: int = 120) -> np.ndarray:
    img = np.full((h, w), -1)
    for (r, c), p in tiles.items():
        img[r // t, c // t] = REBEN_CLASS_NAMES.index(p["dominant"])
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--reference", default=None)
    args = ap.parse_args()
    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    d = base / args.scene
    out = {"scene": args.scene, "models": {}}
    maps = {}
    for cell in MODELS:
        eng = SpectralCLIPEngine(ROOT / "paper" / "tables" / "block_c" / f"{cell}.ckpt.pt", cell=cell)
        tiles, meta = run(eng, d)
        res = {"tiles": meta["tiles"], "tiles_s1_only": meta["tiles_s1_only"]}
        if (d / "labels.json").exists():
            gt = json.loads((d / "labels.json").read_text(encoding="utf-8"))["tiles"]
            keys = [k for k in tiles if f"{k[0]},{k[1]}" in gt]
            f1s = [f1(set(tiles[k]["labels"]), set(gt[f"{k[0]},{k[1]}"]["labels"])) for k in keys]
            dom = [tiles[k]["dominant"] in gt[f"{k[0]},{k[1]}"]["labels"] for k in keys]
            res.update(n_scored=len(keys), example_f1=float(np.mean(f1s)), dominant_in_truth=float(np.mean(dom)))
        if args.reference:
            ref_tiles, _ = run(eng, base / args.reference)
            with rasterio.open(d / "scl.tif") as src:
                scl = src.read(1)
            with rasterio.open(base / args.reference / "scl.tif") as src:
                scl_ref = src.read(1)
            rows, n_ref_cloudy = [], 0
            for k, p in tiles.items():
                if k not in ref_tiles:
                    continue
                if np.isin(scl_ref[k[0]:k[0] + 120, k[1]:k[1] + 120], (3, 8, 9, 10)).mean() > 0.1:
                    n_ref_cloudy += 1          # reference tile itself not clear: no valid reference
                    continue
                w = scl[k[0]:k[0] + 120, k[1]:k[1] + 120]
                cloud = float(np.isin(w, (3, 8, 9, 10)).mean())  # SCL shadow, cloud medium/high, cirrus
                rows.append((cloud, p["dominant"] == ref_tiles[k]["dominant"],
                             f1(set(p["labels"]), set(ref_tiles[k]["labels"]))))
            rows = np.array(rows, dtype=float)
            res["agreement_with_clear_date"] = {
                f"cloud {lo:.1f}-{min(hi, 1):.1f}": {"n": int(m.sum()),
                                                     "dominant_agree": float(rows[m, 1].mean()) if m.any() else None,
                                                     "label_f1": float(rows[m, 2].mean()) if m.any() else None}
                for lo, hi in BINS for m in [(rows[:, 0] >= lo) & (rows[:, 0] < hi)]}
            res["excluded_reference_cloudy_tiles"] = n_ref_cloudy
            ref_dom = [ref_tiles[k]["dominant"] for k in tiles if k in ref_tiles]
            counts = {c: ref_dom.count(c) for c in set(ref_dom)}
            res["reference_dominant_share"] = {c: round(n / len(ref_dom), 3) for c, n in sorted(counts.items(), key=lambda kv: -kv[1])[:5]}
            # chance level: a constant prediction of the reference's majority class
            res["majority_baseline_dominant_agree"] = round(max(counts.values()) / len(ref_dom), 3)
            res["agreement_all"] = {"n": len(rows), "dominant_agree": float(rows[:, 1].mean()),
                                    "label_f1": float(rows[:, 2].mean())}
            if cell == "C1_ft":
                maps["reference: clear date, C1_ft"] = ref_tiles
        out["models"][cell] = res
        maps[MODELS[cell]] = tiles
        print(cell, json.dumps(res), flush=True)
        del eng

    dest = ROOT / "paper" / "tables" / "scenes"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{args.scene}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    with rasterio.open(d / "s2.tif") as src:
        h, w = src.height // 120, src.width // 120
        rgb = src.read((4, 3, 2), out_shape=(3, h * 8, w * 8)).astype(float)
    rgb = np.clip(rgb / 3000.0, 0, 1).transpose(1, 2, 0)  # fixed L2A stretch: bright clouds must not darken the rest
    cmap = plt.get_cmap("tab20", 19)
    fig, ax = plt.subplots(1, 1 + len(maps), figsize=(5 * (1 + len(maps)), 5))
    ax[0].imshow(rgb)
    ax[0].set_title(f"{args.scene}: Sentinel-2 RGB")
    for a, (title, tiles) in zip(ax[1:], maps.items()):
        a.imshow(np.ma.masked_less(raster(tiles, h, w), 0), cmap=cmap, vmin=0, vmax=18, interpolation="nearest")
        a.set_title(title)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    present = sorted({p["dominant"] for t in maps.values() for p in t.values()})
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap(REBEN_CLASS_NAMES.index(n))) for n in present],
               labels=[n[:40] for n in present], loc="lower center", ncol=4, fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(ROOT / "docs" / "data" / "figures" / f"scene_{args.scene}.png", dpi=130)
    print("written", dest / f"{args.scene}.json")


if __name__ == "__main__":
    main()
