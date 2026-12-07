"""Verify packed arrays against the original GeoTIFFs on real reBEN data.

Thesis 2.9.2b(3): for each packed set, draw random rows and compare the packed
sample with the same patch decoded from its 14 GeoTIFFs by the file-based
loader. Also checks every row is complete (14 bands written). Expected:
S2 identical, S1 within float16 rounding (≤ 2**-6 dB for |dB| < 64), labels equal.

    python scripts/verify_packed.py --per-set 200 --out docs/data/verify_packed.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

from spectralclip.data.bigearthnet_v2 import (
    PACKED_BANDS_PER_PATCH,
    PACKED_SETS,
    PackedReBENDataset,
    ReBENMultiModalDataset,
)
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES


def file_dataset(root: Path, index: pd.DataFrame) -> ReBENMultiModalDataset:
    """File-based loader over arbitrary index rows (the cloudy set is not in metadata.parquet)."""
    ds = object.__new__(ReBENMultiModalDataset)
    ds.root, ds.transforms = root, None
    ds._class_index = {c: i for i, c in enumerate(REBEN_CLASS_NAMES)}
    ds.patch_ids = index["patch_id"].tolist()
    ds.s1_names = index["s1_name"].tolist()
    ds.labels = [list(x) for x in index["labels"]]
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--per-set", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("docs/data/verify_packed.json"))
    args = p.parse_args()

    root = args.data_dir / "bigearthnet_v2"
    packed_dir = args.data_dir / "bigearthnet_v2_packed"
    rng = random.Random(args.seed)
    report = {}
    for name in PACKED_SETS:
        done = np.load(packed_dir / f"{name}_done.npy")
        index = pd.read_parquet(packed_dir / f"{name}_index.parquet")
        packed = PackedReBENDataset(packed_dir, name)  # raises if any row is incomplete
        files = file_dataset(root, index)
        rows = sorted(rng.sample(range(len(index)), min(args.per_set, len(index))))
        s2_err = s1_err = 0.0
        labels_ok = True
        for r in rows:
            a, b = files[r], packed[r]
            s2_err = max(s2_err, float((a["s2"] - b["s2"]).abs().max()))
            s1_err = max(s1_err, float((a["s1"] - b["s1"]).abs().max()))
            labels_ok &= bool((a["label"] == b["label"]).all())
        report[name] = {
            "n_rows": len(index),
            "rows_complete": int((done == PACKED_BANDS_PER_PATCH).sum()),
            "n_checked": len(rows),
            "s2_max_abs_diff_dn": s2_err,
            "s1_max_abs_diff_db": s1_err,
            "labels_identical": labels_ok,
        }
        print(name, report[name], flush=True)

    report["pass"] = all(
        v["rows_complete"] == v["n_rows"] and v["s2_max_abs_diff_dn"] == 0
        and v["s1_max_abs_diff_db"] <= 2 ** -6 and v["labels_identical"]
        for v in report.values()
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS" if report["pass"] else "FAIL", "->", args.out)
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
