"""Block H, H39: zero-shot (open-vocabulary) mapping of the Vietnamese scenes, scored against ESA WorldCover.

Each 1.2 km tile is ranked by the cosine similarity between its fused image embedding and the text embedding of a
free-text query in the fixed frame "A Sentinel-2 image of {query}." (bare text tower, no learned context: the model
was never taught these sentences). AUC of that ranking for the presence of a WorldCover group (>= 10 % of the tile,
same rule as block D), with a 95 % CI over 6 x 6-tile spatial blocks. Queries are pre-registered in
docs/plan/gia-thuyet-va-thi-nghiem.md (H39).

Writes paper/tables/block_h/h39_zeroshot.json.

  python scripts/zeroshot_scene_eval.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import rasterio
import torch
from sklearn.metrics import roc_auc_score

from spectralclip.prompts.prompt_templates import SENTINEL2_FRAME
from spectralclip.serve.engine import ROOT, SpectralCLIPEngine

from adapt_worldcover import embed_scene
from eval_worldcover import BLOCK, NBOOT, REGIONS, T, truth

QUERIES = {  # group -> (generic phrasing = primary, Vietnamese phrasing = secondary); registered before running
    "water": ("open water, a river or a lake", "rivers and aquaculture ponds"),
    "tree": ("trees and forest", "rubber and coffee plantations"),
    "cropland": ("cropland and agricultural fields", "flooded rice paddies"),
    "built-up": ("buildings and roads of a town", "dense houses of a Vietnamese town"),
}
PHRASING = ("generic", "vietnam")


def boot_auc(keys, y, s, s_b=None, seed: int = 0):
    """AUC of score s for labels y (or AUC(s) - AUC(s_b)), CI over spatial blocks of BLOCK x BLOCK tiles."""
    blocks = {}
    for i, (reg, r, c) in enumerate(keys):
        blocks.setdefault((reg, r // (T * BLOCK), c // (T * BLOCK)), []).append(i)
    members = list(blocks.values())
    stat = lambda idx: roc_auc_score(y[idx], s[idx]) - (roc_auc_score(y[idx], s_b[idx]) if s_b is not None else 0.0)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(NBOOT):
        idx = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        if 0 < y[idx].sum() < len(idx):  # a resample with one class only has no AUC
            boots.append(stat(idx))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"auc" if s_b is None else "delta": float(stat(np.arange(len(y)))), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_tiles": int(len(y)), "n_pos": int(y.sum())}


def main() -> None:
    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    sims = {}  # (model, date) -> (keys, {group: (n, 2) cosine similarities for the two phrasings})
    gt = {}
    for model in ("C1_ft", "R1_ft"):
        eng = SpectralCLIPEngine(ROOT / "paper" / "tables" / "block_c" / f"{model}.ckpt.pt", cell=model)
        text = {g: eng.text_embed([f"{SENTINEL2_FRAME.format(class_name=q)}." for q in qs]) for g, qs in QUERIES.items()}
        for date in ("clear", "cloudy"):
            keys, embs = [], []
            for reg in REGIONS:
                with rasterio.open(base / f"{reg}_clear" / "wc.tif") as src:
                    wc = src.read(1)
                ks, e = embed_scene(eng, base / f"{reg}_{date}", None)
                for (r, c), v in zip(ks, e):
                    t = truth(wc, r, c)
                    if t:
                        gt[(reg, r, c)] = t[0]
                        keys.append((reg, r, c))
                        embs.append(v)
            x = torch.stack(embs).float().cpu()
            sims[(model, date)] = (keys, {g: (x @ text[g].T).numpy() for g in QUERIES})
            print(model, date, len(keys), "tiles", flush=True)
        del eng

    out = {"queries": QUERIES, "auc": {}, "diff": {}}
    for (model, date), (keys, s) in sims.items():
        for g in QUERIES:
            y = np.array([g in gt[k] for k in keys], dtype=int)
            for p, name in enumerate(PHRASING):
                out["auc"][f"{model}/{date}/{name}/{g}"] = boot_auc(keys, y, s[g][:, p])
    for date in ("clear", "cloudy"):  # fusion - optical-only, same tiles
        kf, sf = sims[("C1_ft", date)]
        ko, so = sims[("R1_ft", date)]
        common = sorted(set(kf) & set(ko))
        fi, oi = {k: i for i, k in enumerate(kf)}, {k: i for i, k in enumerate(ko)}
        for g in QUERIES:
            y = np.array([g in gt[k] for k in common], dtype=int)
            a = sf[g][[fi[k] for k in common], 0]
            b = so[g][[oi[k] for k in common], 0]
            out["diff"][f"C1_ft_minus_R1_ft/{date}/generic/{g}"] = boot_auc(common, y, a, b)
    dest = ROOT / "paper" / "tables" / "block_h"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "h39_zeroshot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in {**out["auc"], **out["diff"]}.items():
        print(k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})


if __name__ == "__main__":
    main()
