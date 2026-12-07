"""Multi-label classification metrics for long-tailed remote-sensing benchmarks.

The functions in this module follow the conventions used in the BigEarthNet and
ML-RSNet leaderboards:

- ``mean_average_precision`` returns macro and micro mAP (the macro flavour
  weights every class equally and is the primary headline metric for
  long-tailed evaluation).
- ``per_class_average_precision`` returns one AP per class so that head- vs.
  tail-class behaviour can be analysed.
- ``head_tail_split`` partitions the class index space into head, medium, and
  tail buckets based on training-set frequency.

These metrics are intentionally thin wrappers around torchmetrics so that
results stay consistent across baselines and ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torchmetrics.functional.classification import multilabel_average_precision


@dataclass(frozen=True)
class MAPResult:
    macro: float
    micro: float
    per_class: torch.Tensor  # shape (num_classes,)


def mean_average_precision(
    scores: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int | None = None,
) -> MAPResult:
    """Compute macro/micro mAP and the per-class AP vector.

    Args:
        scores: shape ``(N, C)`` raw logits or probabilities. The metric is
            rank-based, so monotonic transformations of ``scores`` do not
            affect AP.
        targets: shape ``(N, C)`` binary multi-label tensor.
        num_classes: number of classes. Inferred from ``targets`` when ``None``.

    Returns:
        ``MAPResult`` with macro mAP, micro mAP, and the per-class AP vector.
    """
    if scores.shape != targets.shape:
        raise ValueError(
            f"scores and targets must have the same shape, got {scores.shape} vs {targets.shape}."
        )
    if num_classes is None:
        num_classes = int(targets.shape[-1])

    scores = scores.detach().to(torch.float32)
    targets = targets.detach().to(torch.int64)

    per_class = multilabel_average_precision(
        scores,
        targets,
        num_labels=num_classes,
        average=None,
    )
    # AP is undefined for a class with no positive (torchmetrics returns 0): mark it NaN and leave it
    # out of the macro mean, otherwise small sets (e.g. the 1 369 real-cloud test patches, where 3 of
    # 19 classes never occur) are dragged down by classes that cannot be scored.
    per_class = torch.where(targets.sum(0) > 0, per_class, torch.full_like(per_class, float("nan")))
    macro = torch.nanmean(per_class)
    micro = multilabel_average_precision(
        scores,
        targets,
        num_labels=num_classes,
        average="micro",
    )
    return MAPResult(
        macro=float(macro),
        micro=float(micro),
        per_class=per_class.detach().cpu(),
    )


def per_class_average_precision(
    scores: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int | None = None,
) -> torch.Tensor:
    """Convenience helper returning only the per-class AP tensor."""
    return mean_average_precision(scores, targets, num_classes).per_class


@dataclass(frozen=True)
class HeadTailSplit:
    head: tuple[int, ...]
    medium: tuple[int, ...]
    tail: tuple[int, ...]


def head_tail_split(
    class_frequencies: Sequence[int] | torch.Tensor,
    head_fraction: float = 0.2,
    tail_fraction: float = 0.2,
) -> HeadTailSplit:
    """Partition class indices into head / medium / tail buckets.

    Args:
        class_frequencies: number of positive samples per class in the
            training split.
        head_fraction: fraction of classes (by count, sorted descending) that
            belong to the head bucket.
        tail_fraction: fraction that belong to the tail bucket.

    Returns:
        ``HeadTailSplit`` with sorted index tuples.
    """
    if isinstance(class_frequencies, torch.Tensor):
        freq = class_frequencies.detach().cpu().tolist()
    else:
        freq = list(class_frequencies)

    n = len(freq)
    order = sorted(range(n), key=lambda i: freq[i], reverse=True)
    n_head = max(1, int(round(head_fraction * n)))
    n_tail = max(1, int(round(tail_fraction * n)))
    if n_head + n_tail > n:
        n_tail = n - n_head

    head = tuple(sorted(order[:n_head]))
    tail = tuple(sorted(order[-n_tail:]))
    medium = tuple(sorted(set(range(n)) - set(head) - set(tail)))
    return HeadTailSplit(head=head, medium=medium, tail=tail)


def bucketed_map(per_class: torch.Tensor, split: HeadTailSplit) -> dict[str, float]:
    """Average per-class AP within each head/medium/tail bucket (classes without positives, NaN, skipped)."""
    return {
        "head": float(torch.nanmean(per_class[list(split.head)])) if split.head else float("nan"),
        "medium": float(torch.nanmean(per_class[list(split.medium)])) if split.medium else float("nan"),
        "tail": float(torch.nanmean(per_class[list(split.tail)])) if split.tail else float("nan"),
    }


def _summary(scores: torch.Tensor, targets: torch.Tensor, split: HeadTailSplit) -> dict[str, float]:
    r = mean_average_precision(scores, targets)
    b = bucketed_map(r.per_class, split)
    # tail_minus_head: its paired delta is Δtail − Δhead from the same resample (H12)
    return {"macro": r.macro, "micro": r.micro, **b, "tail_minus_head": b["tail"] - b["head"]}


def _seed_mean(runs: list[torch.Tensor], targets: torch.Tensor, split: HeadTailSplit) -> dict[str, float]:
    """Each metric averaged over the runs (one run per training seed)."""
    per_run = [_summary(s, targets, split) for s in runs]
    return {k: sum(r[k] for r in per_run) / len(per_run) for k in per_run[0]}


def paired_bootstrap(
    scores_a: torch.Tensor | Sequence[torch.Tensor],
    scores_b: torch.Tensor | Sequence[torch.Tensor],
    targets: torch.Tensor,
    split: HeadTailSplit,
    n_boot: int = 1000,
    seed: int = 0,
    blocks: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap of ``B - A``; returns ``{metric: {delta, ci_lo, ci_hi, p}}``.

    - ``scores_a`` / ``scores_b``: one ``(N, C)`` tensor, or one per training
      seed; metrics are then averaged over seeds inside every resample, so the
      quantity compared is the *mean performance of the training recipe*.
    - ``blocks``: optional ``(N,)`` integer block id per sample (e.g. the
      Sentinel-2 MGRS tile). Whole blocks are resampled, which respects the
      spatial correlation between patches of one tile; ``None`` resamples
      single samples.

    Both sides always see the same resampled samples (paired). ``p`` is the
    two-sided bootstrap p-value for ``delta != 0``. Interval: 95 % percentile.
    Metrics: macro, micro, head, medium, tail, tail_minus_head.
    """
    runs_a = [scores_a] if isinstance(scores_a, torch.Tensor) else list(scores_a)
    runs_b = [scores_b] if isinstance(scores_b, torch.Tensor) else list(scores_b)
    if any(s.shape != targets.shape for s in runs_a + runs_b):
        raise ValueError("every score tensor must share the (N, C) shape of targets.")
    point_a = _seed_mean(runs_a, targets, split)
    point_b = _seed_mean(runs_b, targets, split)

    n = targets.shape[0]
    if blocks is None:
        members = None
    else:
        blocks = blocks.to(targets.device)
        order = torch.argsort(blocks)
        _, counts = torch.unique_consecutive(blocks[order], return_counts=True)
        members = list(torch.split(order, counts.tolist()))

    g = torch.Generator().manual_seed(seed)
    deltas: dict[str, list[float]] = {k: [] for k in point_a}
    for _ in range(n_boot):
        if members is None:
            idx = torch.randint(n, (n,), generator=g).to(targets.device)
        else:
            pick = torch.randint(len(members), (len(members),), generator=g).tolist()
            idx = torch.cat([members[i] for i in pick])
        a = _seed_mean([s[idx] for s in runs_a], targets[idx], split)
        b = _seed_mean([s[idx] for s in runs_b], targets[idx], split)
        for k in deltas:
            deltas[k].append(b[k] - a[k])

    out = {}
    for k, vals in deltas.items():
        d = torch.tensor(vals)
        q = d.quantile(torch.tensor([0.025, 0.975]))
        p = min(1.0, 2.0 * min(float((d <= 0).float().mean()), float((d >= 0).float().mean())))
        out[k] = {"delta": point_b[k] - point_a[k], "ci_lo": float(q[0]), "ci_hi": float(q[1]), "p": p}
    return out


def _block_index(n: int, blocks: torch.Tensor | None, device):
    """Return a sampler of bootstrap row indices (whole blocks when ``blocks`` is given)."""
    if blocks is None:
        return lambda g: torch.randint(n, (n,), generator=g).to(device)
    blocks = blocks.to(device)
    order = torch.argsort(blocks)
    _, counts = torch.unique_consecutive(blocks[order], return_counts=True)
    members = list(torch.split(order, counts.tolist()))
    return lambda g: torch.cat([members[i] for i in torch.randint(len(members), (len(members),), generator=g).tolist()])


def robustness_curve(
    scores_by_level: dict[float, Sequence[torch.Tensor]],
    targets: torch.Tensor,
    split: HeadTailSplit,
    metric: str = "macro",
    n_boot: int = 1000,
    seed: int = 0,
    blocks: torch.Tensor | None = None,
) -> dict:
    """Retention R(c) = mAP(c) / mAP(0), eq. (1.10), and AURC, eq. (1.139), with 95 % CIs.

    ``scores_by_level`` maps coverage c (must include 0.0) to one score tensor per
    training seed; each metric is averaged over seeds. AURC is the trapezoidal area
    under R(c) over the levels, normalised by the c-range (R(0) = 1). The same
    resampled rows are used for every level, so R and AURC intervals are paired.
    """
    levels = sorted(scores_by_level)
    if levels[0] != 0.0:
        raise ValueError("scores_by_level must contain the clean level c = 0.0")

    def stats(idx):
        m = {c: _seed_mean([s[idx] for s in scores_by_level[c]], targets[idx], split)[metric] for c in levels}
        r = [m[c] / m[0.0] for c in levels]
        area = sum((levels[i + 1] - levels[i]) * (r[i] + r[i + 1]) / 2 for i in range(len(levels) - 1))
        return m, r, area / (levels[-1] - levels[0])

    full = torch.arange(len(targets), device=targets.device)
    m0, r0, a0 = stats(full)
    sample = _block_index(len(targets), blocks, targets.device)
    g = torch.Generator().manual_seed(seed)
    rs, areas = [], []
    for _ in range(n_boot):
        _, r, a = stats(sample(g))
        rs.append(r)
        areas.append(a)
    rs_t, a_t = torch.tensor(rs), torch.tensor(areas)
    q = torch.tensor([0.025, 0.975])
    return {
        "levels": levels,
        "mAP": {c: m0[c] for c in levels},
        "R": {c: (r0[i], *map(float, rs_t[:, i].quantile(q))) for i, c in enumerate(levels)},
        "AURC": (a0, *map(float, a_t.quantile(q))),
    }


def paired_aurc_difference(
    curve_a: dict[float, Sequence[torch.Tensor]],
    curve_b: dict[float, Sequence[torch.Tensor]],
    targets: torch.Tensor,
    split: HeadTailSplit,
    metric: str = "macro",
    n_boot: int = 1000,
    seed: int = 0,
    blocks: torch.Tensor | None = None,
) -> dict[str, float]:
    """AURC(B) - AURC(A) with a paired bootstrap CI (same resampled rows for both models and every c)."""
    levels = sorted(curve_a)
    if levels != sorted(curve_b) or levels[0] != 0.0:
        raise ValueError("both curves need the same levels, starting at c = 0")

    def aurc(curve, idx):
        m = {c: _seed_mean([s[idx] for s in curve[c]], targets[idx], split)[metric] for c in levels}
        r = [m[c] / m[0.0] for c in levels]
        return sum((levels[i + 1] - levels[i]) * (r[i] + r[i + 1]) / 2
                   for i in range(len(levels) - 1)) / (levels[-1] - levels[0])

    full = torch.arange(len(targets), device=targets.device)
    point = aurc(curve_b, full) - aurc(curve_a, full)
    sample = _block_index(len(targets), blocks, targets.device)
    g = torch.Generator().manual_seed(seed)
    d = torch.tensor([(lambda idx: aurc(curve_b, idx) - aurc(curve_a, idx))(sample(g)) for _ in range(n_boot)])
    q = d.quantile(torch.tensor([0.025, 0.975]))
    p = min(1.0, 2.0 * min(float((d <= 0).float().mean()), float((d >= 0).float().mean())))
    return {"delta": point, "ci_lo": float(q[0]), "ci_hi": float(q[1]), "p": p}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, float | bool]]:
    """Holm–Bonferroni step-down over one family of hypotheses.

    Returns ``{name: {p, p_adj, reject}}``; ``p_adj`` is the monotone Holm
    adjusted p-value, ``reject`` is ``p_adj < alpha``.
    """
    names = sorted(pvalues, key=pvalues.get)
    m, running, out = len(names), 0.0, {}
    for rank, name in enumerate(names):
        running = max(running, min(1.0, (m - rank) * pvalues[name]))
        out[name] = {"p": pvalues[name], "p_adj": running, "reject": running < alpha}
    return out


def verdict(ci_lo: float, ci_hi: float, non_inferiority_margin: float = 0.005) -> str:
    """Decision rule of docs/plan/gia-thuyet-va-thi-nghiem.md, section 1."""
    if ci_lo > 0:
        return "better"
    if ci_hi < 0:
        return "worse"
    if ci_lo > -non_inferiority_margin:
        return "non-inferior"
    return "inconclusive"
