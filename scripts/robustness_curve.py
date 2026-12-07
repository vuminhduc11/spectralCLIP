"""Retention curve R(c), AURC and the H0 verdict for a block-A cell under simulated clouds.

Reads clean scores ``paper/tables/block_a/<cell>_s<seed>.scores.pt`` (c = 0) and
cloudy scores ``paper/tables/shift/<cell>_c<c>_<variant>_s<seed>.scores.pt``
written by scripts/eval_block_a_shift.py. CIs: paired bootstrap over Sentinel-2
MGRS tiles, metrics averaged over seeds (protocol of
docs/plan/gia-thuyet-va-thi-nghiem.md, section 1).

H0 (registered): the optical-only model degrades severely, R(0.5) < 0.85.
Decision: accept if the CI upper bound < 0.85, reject if the lower bound > 0.85,
otherwise inconclusive.

    python scripts/robustness_curve.py --cell A6 --variant cloud_like
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from spectralclip.eval.metrics import HeadTailSplit, paired_aurc_difference, robustness_curve

from compare_runs import DEFAULT_INDEX, mgrs_blocks

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (0.25, 0.5, 0.75, 1.0)
H0_THRESHOLD = 0.85


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", required=True)
    p.add_argument("--variant", default="cloud_like", choices=("cloud_like", "missing"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--metric", default="macro")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--runs", type=Path, default=ROOT / Path("paper/tables/block_a"))
    p.add_argument("--shift", type=Path, default=ROOT / Path("paper/tables/shift"))
    p.add_argument("--out", type=Path, default=ROOT / Path("paper/tables/hypotheses"))
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="packed index of the scored set (test for block C)")
    p.add_argument("--vs", default=None, help="baseline cell A: also report paired AURC(cell) - AURC(A)")
    args = p.parse_args()

    load = lambda path: torch.load(path, weights_only=False)  # noqa: E731

    def curve(cell):
        clean = [load(args.runs / f"{cell}_s{s}.scores.pt") for s in args.seeds]
        by_level = {0.0: [r["scores"] for r in clean]}
        for c in LEVELS:
            runs = [load(args.shift / f"{cell}_c{c:.2f}_{args.variant}_s{s}.scores.pt") for s in args.seeds]
            assert all(torch.equal(r["targets"], clean[0]["targets"]) for r in runs), "rows misaligned"
            by_level[c] = [r["scores"] for r in runs]
        return clean, by_level

    clean, by_level = curve(args.cell)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = HeadTailSplit(**{k: tuple(v) for k, v in clean[0]["split"].items()})
    res = robustness_curve({c: [s.to(device) for s in v] for c, v in by_level.items()},
                           clean[0]["targets"].to(device, torch.int64), split,
                           metric=args.metric, n_boot=args.n_boot, blocks=mgrs_blocks(args.index))

    if args.vs:
        _, base = curve(args.vs)
        res["AURC_vs"] = {"baseline": args.vs, **paired_aurc_difference(
            {c: [x.to(device) for x in v] for c, v in base.items()},
            {c: [x.to(device) for x in v] for c, v in by_level.items()},
            clean[0]["targets"].to(device, torch.int64), split,
            metric=args.metric, n_boot=args.n_boot, blocks=mgrs_blocks(args.index))}
        d = res["AURC_vs"]
        print(f"AURC({args.cell}) - AURC({args.vs}) = {d['delta']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]  p = {d['p']:.4f}")
    r05, lo, hi = res["R"][0.5]
    verdict = "accept" if hi < H0_THRESHOLD else "reject" if lo > H0_THRESHOLD else "inconclusive"
    out = {"cell": args.cell, "variant": args.variant, "metric": args.metric, "seeds": args.seeds, **res,
           "H0": {"R(0.5)": r05, "ci": [lo, hi], "threshold": H0_THRESHOLD, "verdict": verdict}}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"robustness_{args.cell}_{args.variant}_{args.metric}{'_vs_' + args.vs if args.vs else ''}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for c in res["levels"]:
        pt, l, h = res["R"][c]
        print(f"c={c:.2f}  mAP={res['mAP'][c]:.4f}  R={pt:.3f} [{l:.3f}, {h:.3f}]")
    print(f"AURC={res['AURC'][0]:.3f} [{res['AURC'][1]:.3f}, {res['AURC'][2]:.3f}]   H0: {verdict}  -> {path}")


if __name__ == "__main__":
    main()
