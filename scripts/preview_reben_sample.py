"""Render BigEarthNet v2.0 (reBEN) sample patches: S2 optical, S1 SAR, CLC map.

Việc 2 (giai đoạn A), việc nhỏ 0.1–0.2 — khám phá bộ dữ liệu bằng mắt.

One figure per patch, six panels:

    1. S2 true colour       (B04, B03, B02), 2–98 % percentile stretch
    2. S2 false colour NIR  (B08, B04, B03) — vegetation appears red
    3. S1 VV                dB, grey scale, fixed range
    4. S1 VH                dB, grey scale, fixed range
    5. S1 colour composite  (VV, VH, VV−VH)
    6. CORINE reference map 19 classes, torchgeo `clc_colors` palette + legend

Patches are picked on purpose, not at random: head / medium / tail classes
(reusing :func:`spectralclip.eval.metrics.head_tail_split`), plus cloudy and
snowy patches — the exact cases phase 2 targets — plus pure water / urban /
forest patches where the SAR contrast should be clearest.

GeoTIFFs are read directly with rasterio rather than through torchgeo: the
torchgeo loader reads every band with ``out_dtype='int32'``, which truncates
the float32 dB values of Sentinel-1 (−16.3912 becomes −16) and would hide the
very signal this preview exists to show.

Usage (workstation):

    python scripts/preview_reben_sample.py \\
        --data-root "$SPECTRALCLIP_DATA_DIR/bigearthnet_v2" \\
        --out-dir docs/data/figures/samples
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

# The Windows console defaults to cp1252, which cannot encode the Vietnamese
# progress output below.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from torchgeo.datasets import BigEarthNetV2

from spectralclip.eval.metrics import head_tail_split
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

# The CLC palette is keyed by class name; reBEN's reference-map ordinals are
# positional, so the palette is only correct if torchgeo's key order matches our
# frozen class order. Guard it — a silent mismatch would mis-colour every map.
assert tuple(BigEarthNetV2.clc_colors) == REBEN_CLASS_NAMES, (
    "torchgeo clc_colors order no longer matches REBEN_CLASS_NAMES; the reference-map "
    "palette would be wrong. Re-derive the mapping before trusting these figures."
)
CLC_PALETTE: list[str] = [BigEarthNetV2.clc_colors[name] for name in REBEN_CLASS_NAMES]

# Fixed dB display range so panels are comparable across patches.
#
# Deliberately WIDER than the plan's provisional training-clip thresholds
# (VV [-25, 0], VH [-30, -5]). A pure "Marine waters" patch measured VV
# [-38.6, -18.1] and VH [-41.1, -25.1], i.e. entirely below both lower bounds —
# rendering it with the plan's range produced a black square. Task C3 sets the
# real training thresholds from measured percentiles; these are display only.
VV_RANGE = (-35.0, 5.0)
VH_RANGE = (-42.0, 0.0)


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


# ------------------------------------------------------------------ file layout

def s2_dir(root: Path, patch_id: str) -> Path:
    return root / "BigEarthNet-S2" / "_".join(patch_id.split("_")[:-2]) / patch_id


def s1_dir(root: Path, s1_name: str) -> Path:
    return root / "BigEarthNet-S1" / "_".join(s1_name.split("_")[:-3]) / s1_name


def map_path(root: Path, patch_id: str) -> Path:
    tile = "_".join(patch_id.split("_")[:-2])
    return root / "Reference_Maps" / tile / patch_id / f"{patch_id}_reference_map.tif"


def read_band(path: Path) -> np.ndarray:
    """Read band 1 at native dtype, resampled to 120x120 if needed."""
    with rasterio.open(path) as ds:
        return ds.read(1, out_shape=(120, 120))


# -------------------------------------------------------------------- rendering

def to_reflectance_rgb(bands: list[np.ndarray], ceiling: float, gamma: float = 0.8) -> np.ndarray:
    """Stack DN bands, convert to reflectance, scale by a FIXED ceiling.

    A per-image 2–98 % percentile stretch was tried first and is wrong here:
    over open water every visible band is near-constant, so the stretch
    amplifies sensor noise into full-range colour speckle and the ocean renders
    as confetti. A fixed reflectance ceiling keeps flat scenes flat and keeps
    patches comparable with each other.
    """
    rgb = np.stack(bands, axis=-1).astype(np.float32) / 10000.0  # L2A scale factor
    return np.clip(rgb / ceiling, 0.0, 1.0) ** gamma


def norm_db(x: np.ndarray, rng: tuple[float, float]) -> np.ndarray:
    return np.clip((x - rng[0]) / (rng[1] - rng[0]), 0.0, 1.0)


def render_patch(root: Path, row: pd.Series, out_path: Path, note: str) -> None:
    patch_id, s1_name = str(row["patch_id"]), str(row["s1_name"])
    sd, s1d = s2_dir(root, patch_id), s1_dir(root, s1_name)

    b02, b03, b04, b08 = (
        read_band(sd / f"{patch_id}_{b}.tif") for b in ("B02", "B03", "B04", "B08")
    )
    vv = read_band(s1d / f"{s1_name}_VV.tif").astype(np.float32)
    vh = read_band(s1d / f"{s1_name}_VH.tif").astype(np.float32)
    clc = read_band(map_path(root, patch_id))

    # Ceilings are typical Sentinel-2 L2A surface reflectance maxima: ~0.30 for
    # the visible bands, higher for NIR because healthy vegetation is bright there.
    true_colour = to_reflectance_rgb([b04, b03, b02], ceiling=0.30)
    false_colour = to_reflectance_rgb([b08, b04, b03], ceiling=0.45)
    sar_colour = np.stack(
        [norm_db(vv, VV_RANGE), norm_db(vh, VH_RANGE), norm_db(vv - vh, (0.0, 15.0))],
        axis=-1,
    )

    # Reference-map values are raw CORINE codes; map them to our 0..18 ordinals.
    ordinal = np.full(clc.shape, -1, dtype=np.int16)
    for code, idx in BigEarthNetV2.clc_codes.items():
        ordinal[clc == code] = idx
    present = sorted(int(i) for i in np.unique(ordinal) if i >= 0)
    rgb_map = np.ones((*ordinal.shape, 3), dtype=np.float32)  # unmapped -> white
    for idx in present:
        rgb_map[ordinal == idx] = matplotlib.colors.to_rgb(CLC_PALETTE[idx])

    fig, axes = plt.subplots(1, 6, figsize=(19, 3.9))
    panels = [
        (true_colour, "1. S2 màu thật\nB04/B03/B02"),
        (false_colour, "2. S2 giả màu NIR\nB08/B04/B03"),
        (norm_db(vv, VV_RANGE), f"3. S1 VV (dB)\n[{VV_RANGE[0]:.0f}, {VV_RANGE[1]:.0f}]"),
        (norm_db(vh, VH_RANGE), f"4. S1 VH (dB)\n[{VH_RANGE[0]:.0f}, {VH_RANGE[1]:.0f}]"),
        (sar_colour, "5. S1 tổ hợp màu\nVV/VH/VV−VH"),
        (rgb_map, "6. Bản đồ CORINE\n19 lớp"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    axes[5].legend(
        handles=[
            mpatches.Patch(color=CLC_PALETTE[i], label=REBEN_CLASS_NAMES[i][:38])
            for i in present
        ],
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=7,
        frameon=False,
    )

    flags = []
    if bool(row.get("contains_cloud_or_shadow", False)):
        flags.append("MÂY/BÓNG")
    if bool(row.get("contains_seasonal_snow", False)):
        flags.append("TUYẾT")
    header = f"[{note}] {patch_id}   |   S1: {s1_name}"
    if flags:
        header += f"   |   {', '.join(flags)}"
    labels = " · ".join(row["labels"])
    stats = (
        f"VV: min {vv.min():.2f} / mean {vv.mean():.2f} / max {vv.max():.2f} dB     "
        f"VH: min {vh.min():.2f} / mean {vh.mean():.2f} / max {vh.max():.2f} dB"
    )
    fig.suptitle(header, fontsize=10, y=1.02)
    fig.text(0.01, -0.06, f"Nhãn ({len(row['labels'])}): {labels}", fontsize=9, wrap=True)
    fig.text(0.01, -0.13, stats, fontsize=8, color="#555555", family="monospace")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# -------------------------------------------------------------------- selection

def select_patches(
    md: pd.DataFrame, md_cloud: pd.DataFrame, per_bucket: int, seed: int
) -> list[tuple[pd.Series, str]]:
    """Pick patches on purpose: head/medium/tail, cloud, snow, pure classes.

    Cloudy and snowy patches come from a *separate* file: reBEN's official
    splits in ``metadata.parquet`` exclude them entirely (both flag columns are
    False for all 480 038 rows), and the 69 450 affected patches ship in
    ``metadata_for_patches_with_snow_cloud_or_shadow.parquet`` instead. Those
    are the patches phase 2 is about, so the preview has to reach for them.
    """
    train = md[md["split"] == "train"].reset_index(drop=True)
    train_cloud = md_cloud[md_cloud["split"] == "train"].reset_index(drop=True)
    idx_of = {name: i for i, name in enumerate(REBEN_CLASS_NAMES)}

    counts = np.zeros(len(REBEN_CLASS_NAMES), dtype=np.int64)
    for labels in train["labels"]:
        for name in labels:
            counts[idx_of[name]] += 1
    split = head_tail_split(counts)

    rng = np.random.default_rng(seed)
    chosen: list[tuple[pd.Series, str]] = []
    taken: set[str] = set()

    def take(frame: pd.DataFrame, mask: pd.Series, note: str, k: int) -> None:
        pool = frame[mask & ~frame["patch_id"].isin(taken)]
        if pool.empty:
            print(f"  [warn] khong co patch nao cho '{note}'")
            return
        for i in rng.choice(len(pool), size=min(k, len(pool)), replace=False):
            row = pool.iloc[int(i)]
            taken.add(str(row["patch_id"]))
            chosen.append((row, note))

    # Prefer patches with few labels — a 6-label patch is unreadable as a figure.
    simple = train["labels"].map(len) <= 2
    for bucket_name, bucket in (
        ("head", split.head),
        ("medium", split.medium),
        ("tail", split.tail),
    ):
        names = {REBEN_CLASS_NAMES[i] for i in bucket}
        mask = train["labels"].map(lambda ls: bool(names.intersection(ls))) & simple
        take(train, mask, bucket_name, per_bucket)

    take(train_cloud, train_cloud["contains_cloud_or_shadow"].astype(bool), "may/bong", 3)
    take(train_cloud, train_cloud["contains_seasonal_snow"].astype(bool), "tuyet", 2)

    for pure in ("Marine waters", "Urban fabric", "Coniferous forest"):
        take(train, train["labels"].map(lambda ls: list(ls) == [pure]), f"thuan: {pure}", 1)

    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="docs/data/figures/samples")
    parser.add_argument("--per-bucket", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = _resolve_data_root(args.data_root)
    out_dir = Path(args.out_dir).expanduser().resolve()

    md = pd.read_parquet(root / "metadata.parquet")
    md_cloud = pd.read_parquet(
        root / "metadata_for_patches_with_snow_cloud_or_shadow.parquet"
    )
    chosen = select_patches(md, md_cloud, args.per_bucket, args.seed)
    print(f"da chon {len(chosen)} patch")

    manifest = []
    for n, (row, note) in enumerate(chosen, start=1):
        out_path = out_dir / f"{n:02d}_{row['patch_id']}.png"
        render_patch(root, row, out_path, note)
        manifest.append(
            {
                "n": n,
                "patch_id": str(row["patch_id"]),
                "s1_name": str(row["s1_name"]),
                "labels": list(row["labels"]),
                "bucket": note,
                "cloud_or_shadow": bool(row["contains_cloud_or_shadow"]),
                "seasonal_snow": bool(row["contains_seasonal_snow"]),
                "figure": out_path.name,
            }
        )
        print(f"  [{n:02d}/{len(chosen)}] {note:22s} {row['patch_id']}", flush=True)

    (out_dir / "selection.json").write_text(
        json.dumps({"seed": args.seed, "patches": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(manifest)} figures + selection.json to {out_dir}")


if __name__ == "__main__":
    main()
