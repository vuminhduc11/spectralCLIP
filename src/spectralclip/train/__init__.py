"""Training utilities for SpectralCLIP.

The :class:`Trainer` here is single-GPU, AMP-friendly, and intentionally
small -- DDP, sophisticated checkpointing, and W&B sweeps are deferred
until Phase 5 when we run the final ablations.
"""

from spectralclip.train.trainer import Trainer, TrainerConfig

__all__ = ["Trainer", "TrainerConfig"]
