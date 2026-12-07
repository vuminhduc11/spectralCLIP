"""Paired block-bootstrap comparison of two configurations (B - A).

Reads ``*.scores.pt`` files written by ``scripts/eval_full_val.py`` (one per
training seed) and applies the protocol registered in
docs/plan/gia-thuyet-va-thi-nghiem.md, section 1: resample whole Sentinel-2
MGRS tiles, average each metric over seeds, report Δ, 95 % CI, p-value and
the decision better / worse / non-inferior (CI_lo > -0.005) / inconclusive.

    python scripts/compare_runs.py --a A5_s0.scores.pt A5_s1.scores.pt A5_s2.scores.pt \
        --b A6_s0.scores.pt A6_s1.scores.pt A6_s2.scores.pt --out paper/tables/H5.json

Rows of the score files must follow the packed index order of the evaluated set
(``--index``, default: the packed validation index).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch

from spectralclip.eval.metrics import HeadTailSplit, paired_bootstrap, verdict

DEFAULT_INDEX = Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")) / "bigearthnet_v2_packed" / "val_index.parquet"


def mgrs_blocks(index: Path) -> torch.Tensor:
    """Block id per row = Sentinel-2 MGRS tile, the 6th field of the patch id (e.g. T33UUP)."""
    tiles = pd.read_parquet(index, columns=["patch_id"])["patch_id"].str.split("_").str[5]
    return torch.as_tensor(pd.factorize(tiles)[0])


def _load(paths: list[Path]):
    runs = [torch.load(p, weights_only=False) for p in paths]
    for r in runs[1:]:
        if not torch.equal(r["targets"], runs[0]["targets"]) or r["split"] != runs[0]["split"]:
            raise SystemExit("Seed runs disagree on targets or head/tail split.")
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", type=Path, nargs="+", required=True, help="baseline A, one file per seed")
    p.add_argument("--b", type=Path, nargs="+", required=True, help="candidate B, one file per seed")
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="packed index parquet of the evaluated set")
    p.add_argument("--no-blocks", action="store_true", help="resample single samples instead of MGRS tiles")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="write the result as JSON here")
    args = p.parse_args()

    a, b = _load(args.a), _load(args.b)
    targets = a[0]["targets"]
    if not torch.equal(targets, b[0]["targets"]) or a[0]["split"] != b[0]["split"]:
        raise SystemExit("A and B were not scored on the same samples in the same order.")
    blocks = None if args.no_blocks else mgrs_blocks(args.index)
    if blocks is not None and len(blocks) != len(targets):
        raise SystemExit(f"--index has {len(blocks)} rows but the scores have {len(targets)}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = HeadTailSplit(**{k: tuple(v) for k, v in a[0]["split"].items()})
    res = paired_bootstrap(
        [r["scores"].to(device) for r in a], [r["scores"].to(device) for r in b],
        targets.to(device, torch.int64), split,
        n_boot=args.n_boot, seed=args.seed, blocks=blocks,
    )

    tag = lambda runs: "+".join(r["tag"] for r in runs)  # noqa: E731
    unit = "samples" if blocks is None else f"{int(blocks.max()) + 1} MGRS tiles"
    print(f"B = {tag(b)}  vs  A = {tag(a)}   (n={len(targets)}, {args.n_boot} resamples of {unit})")
    for metric, r in res.items():
        r["verdict"] = verdict(r["ci_lo"], r["ci_hi"])
        print(f"  {metric:>6}: Δ = {r['delta']:+.4f}  95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
              f"  p = {r['p']:.4f}  -> {r['verdict']}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "a": [str(x) for x in args.a], "b": [str(x) for x in args.b], "resample_unit": unit,
            "n_boot": args.n_boot, "seed": args.seed, "metrics": res,
        }, indent=2), encoding="utf-8")
        print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
