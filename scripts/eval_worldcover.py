"""Block D, cells D0 and D1: real Vietnamese scenes scored against ESA WorldCover groups (thesis 3.14).

Pre-registered in docs/plan/gia-thuyet-va-thi-nghiem.md ("Khối D"): 19 reBEN classes -> 8 WorldCover groups; tile
truth = groups covering >= 10 % of the tile; tile prediction = groups of the classes above their (reBEN-calibrated)
threshold, dominant group = group of the highest-probability class. Metrics: example-based F1 over groups and
dominant-group agreement, against a constant prediction of the region's most frequent WorldCover dominant group.
CIs: bootstrap over 6 x 6-tile spatial blocks, 1 000 resamples.

  D0: C1_ft and R1_ft as is.     D1: C1_ft with the scene radar mean shifted to the reBEN training mean.

Writes paper/tables/block_d/d0_d1.json.

  python scripts/eval_worldcover.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import rasterio
from omegaconf import OmegaConf

from spectralclip.serve.engine import MM, ROOT, SpectralCLIPEngine
from spectralclip.serve.geotiff import classify_scene

REGIONS = ("red_river", "mekong", "highlands")
GROUPS = {  # WorldCover code(s) -> reBEN classes (pre-registered)
    "built-up": ((50,), ("Urban fabric", "Industrial or commercial units")),
    "cropland": ((40,), ("Arable land", "Permanent crops", "Complex cultivation patterns",
                         "Land principally occupied by agriculture, with significant areas of natural vegetation",
                         "Agro-forestry areas")),
    "grassland": ((30,), ("Pastures", "Natural grassland and sparsely vegetated areas")),
    "tree": ((10,), ("Broad-leaved forest", "Coniferous forest", "Mixed forest")),
    "shrubland": ((20,), ("Moors, heathland and sclerophyllous vegetation", "Transitional woodland, shrub")),
    "bare": ((60,), ("Beaches, dunes, sands",)),
    "water": ((80,), ("Inland waters", "Marine waters")),
    "wetland": ((90, 95), ("Inland wetlands", "Coastal wetlands")),
}
CLASS2GROUP = {c: g for g, (_, cs) in GROUPS.items() for c in cs}
T, BLOCK, NBOOT = 120, 6, 1000


def truth(wc: np.ndarray, r: int, c: int):
    w = wc[r:r + T, c:c + T]
    valid = w > 0
    if valid.mean() < 0.5:
        return None
    share = {g: float(np.isin(w, codes).sum() / valid.sum()) for g, (codes, _) in GROUPS.items()}
    return {g for g, v in share.items() if v >= 0.10}, max(share, key=share.get)


def f1(pred: set, gt: set) -> float:
    return 2 * len(pred & gt) / (len(pred) + len(gt)) if pred or gt else 1.0


def block_bootstrap(keys, diff: np.ndarray, seed: int = 0):
    """Mean of `diff` with a 95 % CI over spatial blocks of BLOCK x BLOCK tiles (keys = (region, row, col))."""
    blocks = {}
    for i, (reg, r, c) in enumerate(keys):
        blocks.setdefault((reg, r // (T * BLOCK), c // (T * BLOCK)), []).append(i)
    members = list(blocks.values())
    rng = np.random.default_rng(seed)
    boots = [diff[np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])].mean()
             for _ in range(NBOOT)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"delta": float(diff.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_tiles": len(diff), "n_blocks": len(members)}


def main() -> None:
    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    reben_mean = np.asarray(OmegaConf.load(MM).cfg.s1_mean, np.float32)
    rows = []  # (cell, model, region, date, row, col, f1, dom_agree, base_f1, base_dom, cloud)
    for cell, model, align in (("D0", "C1_ft", False), ("D0", "R1_ft", False), ("D1", "C1_ft", True)):
        eng = SpectralCLIPEngine(ROOT / "paper" / "tables" / "block_c" / f"{model}.ckpt.pt", cell=model)
        for reg in REGIONS:
            with rasterio.open(base / f"{reg}_clear" / "wc.tif") as src:
                wc = src.read(1)
            gts = {}
            for r in range(0, wc.shape[0] - T + 1, T):
                for c in range(0, wc.shape[1] - T + 1, T):
                    t = truth(wc, r, c)
                    if t:
                        gts[(r, c)] = t
            doms = [d for _, d in gts.values()]
            majority = max(set(doms), key=doms.count)
            for date in ("clear", "cloudy"):
                d = base / f"{reg}_{date}"
                offset = None
                if align:
                    with rasterio.open(d / "s1.tif") as src:
                        offset = tuple(float(v) for v in reben_mean - np.nanmean(src.read(), axis=(1, 2)))
                fc = classify_scene(eng, d / "s2.tif", d / "s1.tif", max_tiles=100000, s1_offset_db=offset)
                with rasterio.open(d / "scl.tif") as src:
                    scl = src.read(1)
                for f in fc["features"]:
                    p = f["properties"]
                    k = (p["row"], p["col"])
                    if k not in gts:
                        continue
                    gt, gdom = gts[k]
                    pred = {CLASS2GROUP[x] for x in p["labels"]}
                    cloud = float(np.isin(scl[k[0]:k[0] + T, k[1]:k[1] + T], (3, 8, 9, 10)).mean())
                    rows.append((cell, model, reg, date, k[0], k[1], f1(pred, gt), CLASS2GROUP[p["dominant"]] == gdom,
                                 f1({majority}, gt), majority == gdom, cloud))
        del eng
        print("done", cell, model, flush=True)

    R = rows
    out = {"definition": __doc__.split("\n\n")[1], "summary": {}, "tests": {}}
    for cell, model in (("D0", "C1_ft"), ("D0", "R1_ft"), ("D1", "C1_ft")):
        for reg in REGIONS:
            for date in ("clear", "cloudy"):
                s = [x for x in R if x[:4] == (cell, model, reg, date)]
                out["summary"][f"{cell}/{model}/{reg}/{date}"] = {
                    "n": len(s), "group_f1": float(np.mean([x[6] for x in s])), "dominant_agree": float(np.mean([x[7] for x in s])),
                    "majority_f1": float(np.mean([x[8] for x in s])), "majority_dominant": float(np.mean([x[9] for x in s]))}
    # H23: D0 vs constant majority, clear date, per region and model
    for model in ("C1_ft", "R1_ft"):
        for reg in REGIONS:
            s = [x for x in R if x[:4] == ("D0", model, reg, "clear")]
            keys = [(reg, x[4], x[5]) for x in s]
            out["tests"][f"H23/{model}/{reg}/f1_minus_majority"] = block_bootstrap(keys, np.array([x[6] - x[8] for x in s]))
            out["tests"][f"H23/{model}/{reg}/dominant_minus_majority"] = block_bootstrap(keys, np.array([float(x[7]) - float(x[9]) for x in s]))
    # H24: D1 - D0 (C1_ft), cloudy dates pooled, paired by tile
    a = {(x[2], x[4], x[5]): x for x in R if x[:2] == ("D0", "C1_ft") and x[3] == "cloudy"}
    b = {(x[2], x[4], x[5]): x for x in R if x[:2] == ("D1", "C1_ft") and x[3] == "cloudy"}
    keys = sorted(set(a) & set(b))
    out["tests"]["H24/f1_D1_minus_D0"] = block_bootstrap(keys, np.array([b[k][6] - a[k][6] for k in keys]))
    out["tests"]["H24/dominant_D1_minus_D0"] = block_bootstrap(keys, np.array([float(b[k][7]) - float(a[k][7]) for k in keys]))
    dest = ROOT / "paper" / "tables" / "block_d"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "d0_d1.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(dest / "d0_d1_tiles.npy", np.array(R, dtype=object), allow_pickle=True)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
