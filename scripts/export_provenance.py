"""Export the provenance of figures quoted in the thesis that are not yet stored in the repo.

Three things are written under paper/tables/provenance/ so every number in the report has a file to point to:

1. realcloud_chat_stats.json -- distribution of the cloud estimate c_hat on the real-cloud set, per split
   (median, share below 0.1, share above 0.9), read from the cache written by scripts/cache_cloud_estimate.py.
2. scenes/<name>.json -- a copy of each scene's meta.json written by scripts/fetch_scene_pc.py
   (bbox, acquisition dates, SCL cloud / shadow fractions).
3. environment.json -- versions of Python, PyTorch, CUDA, open_clip, TorchGeo, the GPU, RAM and OS of the machine
   that runs this script (run it on the workstation used for the experiments).

Read-only with respect to the data folder; only writes inside paper/tables/provenance/.

    python scripts/export_provenance.py            # uses $SPECTRALCLIP_DATA_DIR
    python scripts/export_provenance.py --data-dir D:/spectralclip_data
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "tables" / "provenance"


def _describe(c: np.ndarray) -> dict:
    return {
        "n": int(c.size),
        "median": float(np.median(c)),
        "mean": float(c.mean()),
        "share_below_0.1": float((c < 0.1).mean()),
        "share_above_0.9": float((c > 0.9).mean()),
        "quantiles": {str(q): float(np.quantile(c, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
    }


def chat_stats(data_dir: Path) -> dict | None:
    """c_hat on the real-cloud set, split by the `split` column of cloudy_index.parquet.

    The thesis quotes the validation part (1 783 patches, eval.real_clouds_split in configs/experiment/block_b.yaml).
    """
    path = data_dir / "embeddings" / "chat_cloudy_full.npy"
    index = data_dir / "bigearthnet_v2_packed" / "cloudy_index.parquet"
    if not path.exists() or not index.exists():
        print(f"[skip] {path} or {index} not found")
        return None
    import pandas as pd

    c = np.load(path).astype(np.float64).ravel()
    split = pd.read_parquet(index, columns=["split"])["split"].to_numpy()
    assert len(split) == len(c), (len(split), len(c))
    out = {"source": ["embeddings/chat_cloudy_full.npy", "bigearthnet_v2_packed/cloudy_index.parquet"],
           "all": _describe(c)}
    for s in sorted(set(split)):
        out[str(s)] = _describe(c[split == s])
    return out


def copy_scene_meta(data_dir: Path) -> list[str]:
    copied = []
    dst = OUT / "scenes"
    for meta in sorted((data_dir / "scenes").glob("*/meta.json")):
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(meta, dst / f"{meta.parent.name}.json")
        copied.append(meta.parent.name)
    if not copied:
        print(f"[skip] no meta.json under {data_dir / 'scenes'}")
    return copied


def environment() -> dict:
    env = {"python": sys.version.split()[0], "os": platform.platform()}
    from importlib.metadata import PackageNotFoundError, version

    # read installed versions from package metadata: importing torchgeo / open_clip just for __version__ is slow
    for mod, dist in (("torch", "torch"), ("open_clip", "open_clip_torch"), ("torchgeo", "torchgeo"), ("numpy", "numpy")):
        try:
            env[mod] = version(dist)
        except PackageNotFoundError:
            env[mod] = "not installed"
    try:
        import torch

        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = p.name
            env["gpu_memory_gib"] = round(p.total_memory / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil

        env["ram_gib"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:  # noqa: BLE001
        env["ram_gib"] = "psutil not installed"
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "data")))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = chat_stats(args.data_dir)
    if stats is not None:
        (OUT / "realcloud_chat_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(json.dumps(stats, indent=2))
    print("scenes:", copy_scene_meta(args.data_dir))
    env = environment()
    (OUT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
