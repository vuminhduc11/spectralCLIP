"""Pack reBEN (S1 + S2) into contiguous arrays read by PackedReBENDataset.

Why: the extracted dataset is 7.7 M small GeoTIFFs on an HDD. Every file open
costs a seek, which capped the training loader at ~8 patches/s (05/10/2026).
The .tar.zst archives hold the same files back to back, so streaming them
reads the disk sequentially; each band is decoded with the loader's own
``_read_band`` and written once into ``<data_root>_packed/{set}_*.npy``
(layout documented on PackedReBENDataset).

Sets: ``train``, ``val``, ``test`` (official splits) and ``cloudy`` (every
cloud/shadow patch reBEN excluded from its splits; snow-only patches are left
out). Re-running resumes: patches already complete are skipped.

    python scripts/pack_reben.py --workers 12          # workstation, ~1-2 h
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard
from rasterio.io import MemoryFile

from spectralclip.data.bigearthnet_v2 import (
    PACKED_BANDS_PER_PATCH,
    PATCH_SIZE,
    S1_BAND_ORDER,
    S2_BAND_ORDER,
    _read_band,
)

BATCH = 4096  # bands decoded per round; bounds memory when decoding lags the disk


def _frames(root: Path) -> dict[str, pd.DataFrame]:
    cols = ["patch_id", "s1_name", "labels", "split"]
    meta = pd.read_parquet(root / "metadata.parquet", columns=cols)
    cloud = pd.read_parquet(root / "metadata_for_patches_with_snow_cloud_or_shadow.parquet")
    return {
        "train": meta[meta["split"] == "train"].reset_index(drop=True),
        "val": meta[meta["split"] == "validation"].reset_index(drop=True),
        "test": meta[meta["split"] == "test"].reset_index(drop=True),
        "cloudy": cloud.loc[cloud["contains_cloud_or_shadow"], cols].reset_index(drop=True),
    }


def _decode(task):
    set_name, row, chan, data = task
    with MemoryFile(data) as mem, mem.open() as dataset:
        return set_name, row, chan, _read_band(dataset)


def _tasks(archive: Path, lookup: dict, band_order: tuple[str, ...], chan_offset: int):
    """Yield (set, row, channel, bytes) for every wanted band in the archive."""
    with archive.open("rb") as fh:
        stream = tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(fh), mode="r|")
        for member in stream:
            if not member.isfile() or not member.name.endswith(".tif"):
                continue
            parts = member.name.split("/")
            key = lookup.get(parts[-2])
            if key is None:
                continue
            band = parts[-1][len(parts[-2]) + 1 : -4]
            yield key[0], key[1], chan_offset + band_order.index(band), stream.extractfile(member).read()


def pack(root: Path, out_dir: Path, workers: int = 0) -> dict:
    """Pack all sets; ``workers=0`` decodes in-process (tests)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = _frames(root)
    arrays, todo, s2_lookup, s1_lookup = {}, {}, {}, {}
    for name, frame in frames.items():
        n = len(frame)
        frame.to_parquet(out_dir / f"{name}_index.parquet")
        paths = [out_dir / f"{name}_{k}.npy" for k in ("s2", "s1", "done")]
        if all(p.exists() for p in paths):
            s2, s1, done = (np.load(p, mmap_mode="r+") for p in paths)
        else:
            open_memmap = np.lib.format.open_memmap
            s2 = open_memmap(paths[0], "w+", np.uint16, (n, len(S2_BAND_ORDER), *PATCH_SIZE))
            s1 = open_memmap(paths[1], "w+", np.float16, (n, len(S1_BAND_ORDER), *PATCH_SIZE))
            done = open_memmap(paths[2], "w+", np.uint8, (n,))
        complete = done == PACKED_BANDS_PER_PATCH
        done[~complete] = 0  # partial patches are rewritten whole
        arrays[name] = (s2, s1, done)
        todo[name] = int((~complete).sum())
        for row in np.flatnonzero(~complete):
            s2_lookup[frame["patch_id"].iat[row]] = (name, int(row))
            s1_lookup[frame["s1_name"].iat[row]] = (name, int(row))
    print("patches to pack:", todo, flush=True)

    report = {"todo": todo, "seconds": {}}
    pool = Pool(workers) if workers > 0 else None
    try:
        for label, lookup, order, offset in (
            ("BigEarthNet-S2", s2_lookup, S2_BAND_ORDER, 0),
            ("BigEarthNet-S1", s1_lookup, S1_BAND_ORDER, len(S2_BAND_ORDER)),
        ):
            t0 = last = time.time()
            n_bands = 0
            tasks = _tasks(root / f"{label}.tar.zst", lookup, order, offset)
            while True:
                batch = [t for _, t in zip(range(BATCH), tasks)]
                if not batch:
                    break
                results = pool.map(_decode, batch, chunksize=64) if pool else map(_decode, batch)
                for set_name, row, chan, band in results:
                    s2, s1, done = arrays[set_name]
                    if chan < len(S2_BAND_ORDER):
                        s2[row, chan] = np.clip(np.rint(band), 0, np.iinfo(np.uint16).max)
                    else:
                        s1[row, chan - len(S2_BAND_ORDER)] = band
                    done[row] += 1
                n_bands += len(batch)
                if time.time() - last > 60:
                    last = time.time()
                    print(f"  {label}: {n_bands:,} bands, {n_bands / (last - t0):,.0f} bands/s", flush=True)
            report["seconds"][label] = round(time.time() - t0, 1)
            print(f"{label}: {n_bands:,} bands in {report['seconds'][label]:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()

    report["incomplete"] = {}
    for name, (s2, s1, done) in arrays.items():
        s2.flush(); s1.flush(); done.flush()
        report["incomplete"][name] = int((done != PACKED_BANDS_PER_PATCH).sum())
    (out_dir / "pack_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("incomplete patches:", report["incomplete"], flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path,
                   default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")) / "bigearthnet_v2")
    p.add_argument("--out", type=Path, help="default: <root>_packed")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = p.parse_args()
    out = args.out or args.root.with_name(args.root.name + "_packed")
    report = pack(args.root, out, args.workers)
    raise SystemExit(1 if any(report["incomplete"].values()) else 0)


if __name__ == "__main__":
    main()
