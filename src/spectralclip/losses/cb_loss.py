"""Class-balanced re-weighting (Cui et al., CVPR 2019) — the *effective number
of samples* formula.

The effective number of samples is

    E_n = (1 - beta^n) / (1 - beta)

with ``beta = (N - 1) / N`` close to 1 (typically 0.999, 0.9999, 0.99999).
Re-weighting each class by ``1 / E_n`` smoothly interpolates between no
re-weighting (``beta -> 0``) and inverse-frequency re-weighting
(``beta -> 1``).

The weights returned here are normalised so they sum to ``num_classes`` —
this keeps the loss magnitude comparable to the uniformly-weighted baseline.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor


def effective_number(class_frequencies: Tensor | Sequence[float], beta: float = 0.9999) -> Tensor:
    """Compute the effective number of samples per class.

    Args:
        class_frequencies: tensor or sequence of length ``C`` containing the
            number of positive samples per class in the training split.
        beta: hyperparameter in ``[0, 1)`` controlling re-weighting strength.
            Smaller ``beta`` -> milder re-weighting.

    Returns:
        Tensor of shape ``(C,)`` with the effective number of samples per class.
    """
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must lie in [0, 1), got {beta}.")
    if not isinstance(class_frequencies, Tensor):
        class_frequencies = torch.as_tensor(class_frequencies, dtype=torch.float64)
    else:
        class_frequencies = class_frequencies.to(torch.float64)

    if (class_frequencies < 0).any():
        raise ValueError("class_frequencies must be non-negative.")

    if beta == 0.0:
        return torch.ones_like(class_frequencies)

    eff_num = (1.0 - torch.pow(beta, class_frequencies)) / (1.0 - beta)
    # Empty classes -> avoid 0; substitute 1 so weight becomes finite.
    eff_num = torch.where(eff_num > 0, eff_num, torch.ones_like(eff_num))
    return eff_num


def class_balanced_weights(
    class_frequencies: Tensor | Sequence[float],
    beta: float = 0.9999,
    normalise: bool = True,
) -> Tensor:
    """Compute per-class weights from the effective-number formula.

    Args:
        class_frequencies: number of positive samples per class.
        beta: see :func:`effective_number`.
        normalise: if True, scale the weights so they sum to ``num_classes``.

    Returns:
        Tensor of shape ``(C,)`` with per-class weights (float32).
    """
    eff_num = effective_number(class_frequencies, beta=beta)
    weights = 1.0 / eff_num
    if normalise:
        weights = weights * (weights.numel() / weights.sum())
    return weights.to(torch.float32)
