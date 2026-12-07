"""Statistics figures for BigEarthNet v2.0 — label tail, co-occurrence, S1 dB.

Việc 2 (giai đoạn A), việc nhỏ 0.4.

Three figures, all written to ``docs/data/figures/`` (git-tracked, unlike
``outputs/``) so the weekly report and the thesis can embed them directly:

    label_distribution.png  19-class frequency on train, split head/medium/tail
    cooccurrence.png        P(class j present | class i present)
    s1_histogram.png        VV/VH dB distribution with the chosen clip bounds

The first two read only ``metadata.parquet`` — no imagery. The third reads the
histogram counts stored by ``scripts/precompute_band_stats.py``, so the figure
that justifies the C3 clip thresholds comes from the very pass that produced
them.

Usage:

    python scripts/plot_reben_stats.py --data-root "$SPECTRALCLIP_DATA_DIR/bigearthnet_v2"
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
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from spectralclip.eval.metrics import head_tail_split
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

# Palette: validated categorical slots 1-3 plus the slot-1 sequential ramp.
#   node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a" --mode light
# All checks pass; aqua warns at 2.74:1 contrast against the surface, so every
# aqua mark below carries a visible value label — the documented relief.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e3e2df"
MUTED = "#a3a29d"
BUCKET_COLOR = {"head": "#2a78d6", "medium": "#eb6834", "tail": "#1baf7a"}
SERIES = ("#2a78d6", "#eb6834")  # VV, VH
SEQ_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95", "#0d366b"]

# Provisional Sentinel-1 clip bounds from the project plan, kept only so the
# figure can show what was rejected and why.
PLAN_CLIP = [[-25.0, 0.0], [-30.0, -5.0]]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SOFT,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "font.size": 9,
    }
)


def _resolve_root(data_root: str | None) -> Path:
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    env = os.environ.get("SPECTRALCLIP_DATA_DIR")
    if env:
        return (Path(env) / "bigearthnet_v2").expanduser().resolve()
    raise EnvironmentError("Pass --data-root or set SPECTRALCLIP_DATA_DIR.")


def _thousands(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _shorten(name: str, limit: int) -> str:
    """Truncate on a word boundary — a mid-word cut reads as a typo in a figure."""
    if len(name) <= limit:
        return name
    cut = name[:limit].rsplit(" ", 1)[0].rstrip(" ,")
    return cut + "…"


def _finish(ax) -> None:
    """Recessive axes: keep the data, drop the frame."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


# ------------------------------------------------------------------- figure 1

def plot_label_distribution(labels: pd.Series, out: Path) -> dict:
    index = {name: i for i, name in enumerate(REBEN_CLASS_NAMES)}
    counts = np.zeros(len(REBEN_CLASS_NAMES), dtype=np.int64)
    for names in labels:
        for name in names:
            counts[index[name]] += 1

    split = head_tail_split(counts)
    bucket = {}
    for bucket_name, members in (
        ("head", split.head),
        ("medium", split.medium),
        ("tail", split.tail),
    ):
        for i in members:
            bucket[int(i)] = bucket_name

    order = np.argsort(-counts)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ypos = np.arange(len(order))
    ax.barh(
        ypos,
        counts[order],
        color=[BUCKET_COLOR[bucket[int(i)]] for i in order],
        height=0.72,
    )
    ax.set_yticks(ypos)
    ax.set_yticklabels([_shorten(REBEN_CLASS_NAMES[i], 46) for i in order])
    ax.invert_yaxis()
    ax.set_xlabel("Số patch chứa lớp (tập train)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    # A direct value label on every bar; also the contrast relief for the aqua slot.
    for y, i in enumerate(order):
        ax.text(
            counts[i] + counts.max() * 0.008,
            y,
            _thousands(int(counts[i])),
            va="center",
            fontsize=8,
            color=INK_SOFT,
        )
    ax.set_xlim(0, counts.max() * 1.14)
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _pos: _thousands(int(v)))
    )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=BUCKET_COLOR[b]) for b in ("head", "medium", "tail")
    ]
    ax.legend(
        handles,
        [
            f"head ({len(split.head)} lớp)",
            f"medium ({len(split.medium)} lớp)",
            f"tail ({len(split.tail)} lớp)",
        ],
        frameon=False,
        loc="lower right",
        fontsize=8,
    )
    ratio = counts.max() / max(counts.min(), 1)
    ax.set_title(
        f"Phân bố 19 lớp reBEN trên tập train — đuôi dài, tỉ lệ đỉnh/đáy ≈ {ratio:.0f}×",
        loc="left",
        fontsize=11,
        color=INK,
        pad=12,
    )
    _finish(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return {
        "counts": {REBEN_CLASS_NAMES[i]: int(counts[i]) for i in range(len(counts))},
        "head_tail_ratio": float(ratio),
    }


# ------------------------------------------------------------------- figure 2

def plot_cooccurrence(labels: pd.Series, out: Path) -> dict:
    n = len(REBEN_CLASS_NAMES)
    index = {name: i for i, name in enumerate(REBEN_CLASS_NAMES)}
    joint = np.zeros((n, n), dtype=np.int64)
    per_patch = np.zeros(len(labels), dtype=np.int32)
    for row, names in enumerate(labels):
        ids = [index[name] for name in names]
        per_patch[row] = len(ids)
        for a in ids:
            for b in ids:
                joint[a, b] += 1

    marginal = np.diag(joint).astype(np.float64)
    conditional = joint / np.maximum(marginal[:, None], 1.0)
    np.fill_diagonal(conditional, np.nan)  # a class trivially co-occurs with itself

    cmap = LinearSegmentedColormap.from_list("reben_seq", SEQ_RAMP)
    cmap.set_bad(SURFACE)

    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    image = ax.imshow(conditional, cmap=cmap, vmin=0.0, vmax=float(np.nanmax(conditional)))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([_shorten(c, 26) for c in REBEN_CLASS_NAMES], rotation=90, fontsize=7)
    ax.set_yticklabels([_shorten(c, 32) for c in REBEN_CLASS_NAMES], fontsize=7)
    ax.set_xlabel("lớp j cùng xuất hiện", color=INK_SOFT)
    ax.set_ylabel("cho trước lớp i", color=INK_SOFT)
    bar = fig.colorbar(image, ax=ax, fraction=0.042, pad=0.03)
    bar.set_label("P(j có mặt | i có mặt)", color=INK_SOFT)
    bar.outline.set_visible(False)
    ax.set_title(
        f"Đồng xuất hiện nhãn — trung bình {per_patch.mean():.2f} nhãn/patch",
        loc="left",
        fontsize=11,
        color=INK,
        pad=12,
    )
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return {
        "mean_labels_per_patch": float(per_patch.mean()),
        "max_labels_per_patch": int(per_patch.max()),
    }


# ------------------------------------------------------------------- figure 3

def plot_s1_histogram(stats_path: Path, out: Path) -> dict:
    stats = json.loads(stats_path.read_text())
    if "histogram_counts" not in stats:
        raise SystemExit(
            f"{stats_path} has no `histogram_counts`. Re-run "
            "scripts/precompute_band_stats.py with the current script."
        )
    lo, hi = stats["histogram_support"]
    edges = np.linspace(lo, hi, stats["histogram_bins"] + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    chosen = stats["clipped"]["p0.5_p99.5"]["clip"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for k, (ax, band) in enumerate(zip(axes, stats["bands"])):
        counts = np.asarray(stats["histogram_counts"][k], dtype=np.float64)
        density = counts / counts.sum()
        ax.plot(centres, density, color=SERIES[k], linewidth=2.0, label=f"phân bố {band}")
        ax.fill_between(centres, density, color=SERIES[k], alpha=0.14, linewidth=0)

        ax.axvline(chosen[k][0], color=INK, linewidth=1.2, label="clip đã chốt (p0,5 / p99,5)")
        ax.axvline(chosen[k][1], color=INK, linewidth=1.2)
        ax.axvline(
            PLAN_CLIP[k][0],
            color=MUTED,
            linestyle="--",
            linewidth=1.2,
            label="ngưỡng kế hoạch (đã bỏ)",
        )
        ax.axvline(PLAN_CLIP[k][1], color=MUTED, linestyle="--", linewidth=1.2)

        ax.set_xlim(-50, 5)
        ax.set_xlabel(f"{band} — σ⁰ (dB)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        top = ax.get_ylim()[1]
        ax.annotate(
            f"{chosen[k][0]:.1f}",
            (chosen[k][0], top * 0.02),
            ha="right",
            va="bottom",
            fontsize=8,
            color=INK_SOFT,
        )
        ax.annotate(
            f"{chosen[k][1]:.1f}",
            (chosen[k][1], top * 0.02),
            ha="left",
            va="bottom",
            fontsize=8,
            color=INK_SOFT,
        )
        _finish(ax)

    axes[0].set_ylabel("tỉ lệ pixel")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Phân bố backscatter Sentinel-1 — "
        f"{_thousands(stats['n_patches'])} patch train, "
        f"{_thousands(stats['n_pixels_per_channel'])} pixel/kênh",
        x=0.01,
        ha="left",
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return {"chosen_clip": chosen, "rejected_plan_clip": PLAN_CLIP}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="docs/data/figures")
    parser.add_argument(
        "--s1-stats",
        type=str,
        default="src/spectralclip/data/_band_stats_bigearthnet_v2_s1.json",
    )
    parser.add_argument(
        "--skip-s1",
        action="store_true",
        help="Skip the dB histogram if band stats have not been recomputed yet.",
    )
    args = parser.parse_args()

    root = _resolve_root(args.data_root)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(root / "metadata.parquet", columns=["labels", "split"])
    train = frame[frame["split"] == "train"]["labels"]
    print(f"train patches: {len(train)}")

    summary: dict = {}
    summary["label_distribution"] = plot_label_distribution(
        train, out_dir / "label_distribution.png"
    )
    print("wrote label_distribution.png")
    summary["cooccurrence"] = plot_cooccurrence(train, out_dir / "cooccurrence.png")
    print("wrote cooccurrence.png")
    if not args.skip_s1:
        summary["s1_histogram"] = plot_s1_histogram(
            Path(args.s1_stats), out_dir / "s1_histogram.png"
        )
        print("wrote s1_histogram.png")

    (out_dir / "stats_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {out_dir / 'stats_summary.json'}")


if __name__ == "__main__":
    main()
