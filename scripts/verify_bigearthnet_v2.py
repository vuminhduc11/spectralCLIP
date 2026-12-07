"""Verify the extracted BigEarthNet v2.0 (reBEN) tree against ``metadata.parquet``.

Việc 1 (giai đoạn A) — kiểm tra toàn vẹn sau khi giải nén.

Every row of ``metadata.parquet`` names one S2 patch (``patch_id``) and its
co-registered S1 patch (``s1_name``). This script confirms each of those
patches exists on disk with a complete set of GeoTIFFs:

- S1 patch: 2 files (``*_VV.tif``, ``*_VH.tif``)
- S2 patch: 12 files (B01..B12 minus B10)

Implementation note:
The tree is walked **sequentially** with ``os.scandir`` rather than stat-ing
each patch directory named in the metadata. A random-access spot check on the
workstation measured ~0.9 s per patch pair, which would be ~120 hours over the
480 038 rows; a single directory-order walk is orders of magnitude faster on
the same disk.

Usage (workstation):

    python scripts/verify_bigearthnet_v2.py \\
        --data-root "$SPECTRALCLIP_DATA_DIR/bigearthnet_v2" \\
        --out outputs/verify_reben_v2.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

# Expected number of GeoTIFFs per patch directory.
N_TIF_S1 = 2   # VV, VH
N_TIF_S2 = 12  # B01..B12 minus B10 (cirrus), fixed project band order

MAX_REPORTED = 50  # cap the sample lists so the report stays readable


def _resolve_data_root(data_root: str | None) -> Path:
    """Mirror ``spectralclip.data.bigearthnet_v2._resolve_data_root``."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    env = os.environ.get("SPECTRALCLIP_DATA_DIR")
    if env:
        return (Path(env) / "bigearthnet_v2").expanduser().resolve()
    raise EnvironmentError(
        "BigEarthNet v2.0 root unspecified. Either pass `--data-root ...` or set "
        "SPECTRALCLIP_DATA_DIR (see docs/SETUP.md)."
    )


def scan_sensor(sensor_root: Path) -> dict[str, int]:
    """Walk ``<sensor_root>/<tile>/<patch>/`` and count .tif files per patch.

    Returns a mapping ``patch_name -> n_tif``. Patch names are unique across
    tiles in reBEN, so a flat dict is enough.
    """
    counts: dict[str, int] = {}
    with os.scandir(sensor_root) as tiles:
        for tile in tiles:
            if not tile.is_dir():
                continue
            with os.scandir(tile.path) as patches:
                for patch in patches:
                    if not patch.is_dir():
                        continue
                    n = 0
                    with os.scandir(patch.path) as files:
                        for f in files:
                            if f.name.endswith(".tif"):
                                n += 1
                    counts[patch.name] = n
    return counts


def check(expected: pd.Series, found: dict[str, int], n_required: int) -> dict:
    """Compare expected patch names against the scanned tree."""
    missing: list[str] = []
    incomplete: list[tuple[str, int]] = []
    for name in expected:
        n = found.get(name)
        if n is None:
            missing.append(name)
        elif n < n_required:
            incomplete.append((name, n))
    return {
        "n_expected": int(len(expected)),
        "n_found_on_disk": len(found),
        "n_missing": len(missing),
        "n_incomplete": len(incomplete),
        "missing_sample": missing[:MAX_REPORTED],
        "incomplete_sample": incomplete[:MAX_REPORTED],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out", type=str, default="outputs/verify_reben_v2.json")
    args = parser.parse_args()

    root = _resolve_data_root(args.data_root)
    if not root.exists():
        raise FileNotFoundError(f"BigEarthNet v2.0 root not found at {root}.")

    t0 = time.time()
    md = pd.read_parquet(root / "metadata.parquet", columns=["patch_id", "s1_name"])
    print(f"metadata rows: {len(md)}", flush=True)

    print("scanning BigEarthNet-S1/ ...", flush=True)
    found_s1 = scan_sensor(root / "BigEarthNet-S1")
    print(f"  {len(found_s1)} S1 patch dirs, {time.time() - t0:.0f}s elapsed", flush=True)

    print("scanning BigEarthNet-S2/ ...", flush=True)
    found_s2 = scan_sensor(root / "BigEarthNet-S2")
    print(f"  {len(found_s2)} S2 patch dirs, {time.time() - t0:.0f}s elapsed", flush=True)

    report = {
        "data_root": str(root),
        "n_metadata": int(len(md)),
        "s1": check(md["s1_name"], found_s1, N_TIF_S1),
        "s2": check(md["patch_id"], found_s2, N_TIF_S2),
        "scan_seconds": round(time.time() - t0, 1),
    }
    report["ok"] = (
        report["s1"]["n_missing"] == 0
        and report["s1"]["n_incomplete"] == 0
        and report["s2"]["n_missing"] == 0
        and report["s2"]["n_incomplete"] == 0
    )

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(json.dumps({k: v for k, v in report.items() if k != "data_root"}, indent=2))
    print(f"Wrote {out_path}")
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
