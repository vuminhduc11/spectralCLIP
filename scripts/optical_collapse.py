"""Thesis 3.10.2: under full cloud cover the frozen optical embeddings collapse to one point.

Reads the cached MS-CLIP 10-band validation embeddings (clean and c = 1, cloud_like), L2-normalises them and
reports the total variance (mean squared distance to the centroid) and the length of the mean vector.
For unit vectors total_variance = 1 - |mean|^2. No GPU, no checkpoint.

    python scripts/optical_collapse.py --data-dir D:/Spectral_CLIP/SpectralCLIP_data
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stats(path: Path) -> dict:
    x = np.load(path).astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mu = x.mean(0)
    return {"n": len(x), "total_variance": float(((x - mu) ** 2).sum(1).mean()),
            "mean_vector_length": float(np.linalg.norm(mu))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "optical_collapse.json")
    args = p.parse_args()
    emb = args.data_dir / "embeddings"
    out = {"clean": stats(emb / "msclip10_val_full.npy"),
           "c1.00_cloud_like": stats(emb / "msclip10_val_full_c1.00_cloud_like.npy")}
    for v in out.values():
        assert abs(v["total_variance"] - (1 - v["mean_vector_length"] ** 2)) < 1e-6
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
