"""H13: is the gate alpha (weight of Sentinel-2, eq. 1.103) interpretable? Thesis 2.5.3–2.5.4 / 3.10.2.

For each frozen-optical late-fusion cell of block B the per-sample alpha (mean
over the 512 gate dimensions) is recomputed from the saved checkpoint, the
cached optical embeddings / c_hat and a fresh radar pass, under the simulated
cloud levels c in {0, 0.25, 0.5, 0.75, 1} (cloud_like) and on the validation
part of the real cloud/shadow set. The optical tower is frozen in these cells,
so this is exactly the alpha used at evaluation time.

Registered criterion: Spearman(alpha, c) < 0 on simulated clouds AND mean alpha
on real clouds < mean alpha on clean images.

    python scripts/gate_alpha.py --cells B3 B4 B5 B6 B7
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.models.fusion import MultiSourceEncoder

from train_block_b import CONFIG, ROOT, build_radar, radar_embeddings, s1_normalizer

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cells", nargs="+", default=["B3", "B4", "B5", "B6", "B7"])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--runs", type=Path, default=ROOT / "paper" / "tables" / "block_b")
    p.add_argument("--out", type=Path, default=ROOT / "paper" / "tables" / "hypotheses" / "H13.json")
    args = p.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    mc, device = cfg["model"], torch.device("cuda")
    packed, emb = args.data_dir / "bigearthnet_v2_packed", args.data_dir / "embeddings"
    keep = (pd.read_parquet(packed / "cloudy_index.parquet", columns=["split"])["split"]
            == cfg["eval"]["real_clouds_split"]).to_numpy()

    def cached(stem: str, rows=None):
        h2 = np.load(emb / f"msclip10_{stem}.npy")
        c = np.load(emb / f"chat_{stem}.npy")
        return (torch.from_numpy(h2), torch.from_numpy(c)) if rows is None else \
            (torch.from_numpy(h2[rows]), torch.from_numpy(c[rows]))

    h2c = {c: cached("val_full" + (f"_c{c:.2f}_cloud_like" if c > 0 else "")) for c in LEVELS}
    h2r = cached("cloudy_full", keep)

    def loader(name, rows=None):
        ds = PackedReBENDataset(packed, name)
        return DataLoader(ds.subsample(rows) if rows is not None else ds, batch_size=256,
                          num_workers=cfg["train"]["num_workers"])

    from spectralclip.models.msclip_loader import load_msclip

    norm, results = s1_normalizer(), {}
    for name in args.cells:
        cell = cfg["cells"][name]
        assert cell["mode"] == "late" and not cell.get("s2_trainable"), f"{name}: needs frozen-optical late fusion"
        bundle = load_msclip(channels=10, device=device)
        enc = MultiSourceEncoder("late", bundle.model.visual, bundle.image_preprocess,
                                 build_radar(cell["radar"], bundle.model.visual, device),
                                 gate_bias=mc["gate_bias"], cloud_threshold_dn=mc["cloud_threshold_dn"],
                                 mid_block=mc["mid_block"]).to(device).eval()
        state = torch.load(args.runs / f"{name}.ckpt.pt", map_location=device)["encoder"]
        missing = enc.load_state_dict(state, strict=False).missing_keys
        assert all(k.startswith("s2.") for k in missing), missing  # frozen optical tower is not saved

        h1 = radar_embeddings(enc, loader("val"), norm, device)
        h1r = radar_embeddings(enc, loader("cloudy", np.flatnonzero(keep).tolist()), norm, device)

        @torch.no_grad()
        def alpha(h2, c_hat, h1_):
            out = []
            for i in range(0, len(h2), 8192):
                a = enc.gate(h2[i:i + 8192].to(device), h1_[i:i + 8192].to(device), c_hat[i:i + 8192].to(device))
                out.append(a.float().mean(1).cpu())
            return torch.cat(out)

        per_level = {c: alpha(*h2c[c], h1) for c in LEVELS}
        a_all = torch.cat([per_level[c] for c in LEVELS]).numpy()
        c_all = np.concatenate([np.full(len(per_level[c]), c) for c in LEVELS])
        rho = float(spearmanr(a_all, c_all).statistic)
        a_real = alpha(*h2r, h1r)
        results[name] = {
            "spearman_alpha_c": rho,
            "alpha_mean_by_level": {f"{c:.2f}": float(per_level[c].mean()) for c in LEVELS},
            "alpha_mean_clean": float(per_level[0.0].mean()),
            "alpha_mean_realcloud": float(a_real.mean()),
            "n_val": len(per_level[0.0]), "n_realcloud": len(a_real),
            "accepted": rho < 0 and float(a_real.mean()) < float(per_level[0.0].mean()),
        }
        print(name, json.dumps(results[name]), flush=True)
        del enc, bundle
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
