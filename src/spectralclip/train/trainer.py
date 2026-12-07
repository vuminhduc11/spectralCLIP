"""Single-GPU SpectralCLIP trainer.

Scope:

  - One process, one GPU. The workstation only has one RTX 4500 Ada, and the
    fine-tune budget per ablation cell does not justify DDP yet. Switch to
    `torch.distributed.run` + DistributedDataParallel before the final
    SpectralCLIP-Final run if it grows beyond ~20 h per cell.

  - bf16 mixed precision via `torch.amp.autocast`. RTX 4500 Ada has native
    bf16 in the tensor cores; on older Ampere/Turing GPUs the trainer
    falls back to fp16.

  - Gradient accumulation for effective batch sizes above what 24 GB fits.

  - JSONL log + a single ``best.pt`` / ``last.pt`` checkpoint. No W&B
    integration -- the user runs everything offline today; the log file is
    easy to upload later.

The trainer expects the model to expose

  - ``encode_image(batch_tensor) -> (B, D) L2-normalised features``,
  - ``encode_text() -> (C, D) L2-normalised features``,

i.e. the SpectralCLIP wrapper. Losses see ``(image_features, text_features,
targets)``; mAP is computed from ``image_features @ text_features.T``.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from spectralclip.eval.metrics import mean_average_precision
from spectralclip.prompts.reben_classes import REBEN_NUM_CLASSES


@dataclass
class TrainerConfig:
    """Knobs the trainer cares about. Hydra populates this from configs/trainer/."""

    max_epochs: int = 20
    max_steps: int = -1                  # if > 0, override max_epochs
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "bf16"        # bf16 | fp16 | fp32
    grad_clip_norm: float = 1.0
    eval_every_n_epochs: int = 1
    log_every_n_steps: int = 50
    max_val_batches: int = -1            # cap val batches per epoch; -1 = full val
    monitor: str = "val/mAP_macro"
    mode: str = "max"                    # max for mAP, min for loss
    save_top_k: int = 1                  # 1 = keep best only; trainer always keeps last.pt too
    image_key: str = "image"             # batch dict key holding the image tensor
    label_key: str = "label"             # batch dict key holding the target tensor


class Trainer:
    """Single-GPU trainer for SpectralCLIP-style two-tower models."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        config: TrainerConfig,
        output_dir: str | Path,
        device: torch.device | str = "cuda",
        image_preprocess: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.cfg = config
        self.device = torch.device(device)
        self.image_preprocess = image_preprocess or (lambda x: x)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.amp_dtype = self._resolve_amp_dtype(config.mixed_precision)
        # GradScaler is only needed for fp16; bf16 / fp32 do not underflow.
        self.scaler = GradScaler("cuda", enabled=(self.amp_dtype == torch.float16 and self.device.type == "cuda"))

        self.global_step = 0
        self.best_metric = -math.inf if config.mode == "max" else math.inf
        self.log_path = self.output_dir / "metrics.jsonl"

    # ------------------------------------------------------------------ AMP

    @staticmethod
    def _resolve_amp_dtype(name: str) -> torch.dtype:
        if name == "bf16":
            return torch.bfloat16
        if name == "fp16":
            return torch.float16
        if name == "fp32":
            return torch.float32
        raise ValueError(f"Unknown mixed_precision={name!r}; use bf16 | fp16 | fp32.")

    def _autocast(self):
        if self.amp_dtype == torch.float32 or self.device.type != "cuda":
            from contextlib import nullcontext
            return nullcontext()
        return autocast(device_type="cuda", dtype=self.amp_dtype)

    # --------------------------------------------------------------- helpers

    def _step_batch(self, image: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        image = self.image_preprocess(image)
        with self._autocast():
            img_emb = self.model.encode_image(image)
            txt_emb = self.model.encode_text()
            loss = self.loss_fn(img_emb, txt_emb, target.to(img_emb.dtype))
        return loss, img_emb, txt_emb

    def _log(self, payload: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")
        # Compact console output: just the key numbers in insertion order.
        parts = []
        for k, v in payload.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        print("  ".join(parts))

    # ------------------------------------------------------- training loop

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        running_loss = 0.0
        running_count = 0
        epoch_t0 = time.time()
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            image = batch[self.cfg.image_key].to(self.device, non_blocking=True)
            target = batch[self.cfg.label_key].to(self.device, non_blocking=True)

            loss, _, _ = self._step_batch(image, target)
            loss_for_log = float(loss.detach())
            loss = loss / self.cfg.gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.cfg.gradient_accumulation_steps == 0:
                if self.cfg.grad_clip_norm and self.cfg.grad_clip_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.grad_clip_norm
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            running_loss += loss_for_log * image.shape[0]
            running_count += image.shape[0]

            if self.global_step % max(1, self.cfg.log_every_n_steps) == 0 \
                    and (step + 1) % self.cfg.gradient_accumulation_steps == 0:
                self._log({
                    "epoch": epoch,
                    "step": self.global_step,
                    "train/loss": loss_for_log,
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "elapsed_s": time.time() - epoch_t0,
                })

            if self.cfg.max_steps > 0 and self.global_step >= self.cfg.max_steps:
                break

        epoch_loss = running_loss / max(1, running_count)
        return {
            "epoch": epoch,
            "train/epoch_loss": epoch_loss,
            "train/epoch_time_s": time.time() - epoch_t0,
        }

    # ---------------------------------------------------------- validation

    @torch.no_grad()
    def validate(self, epoch: int) -> dict:
        self.model.eval()
        all_scores: list[Tensor] = []
        all_targets: list[Tensor] = []
        t0 = time.time()
        for i, batch in enumerate(self.val_loader):
            if self.cfg.max_val_batches > 0 and i >= self.cfg.max_val_batches:
                break
            image = batch[self.cfg.image_key].to(self.device, non_blocking=True)
            target = batch[self.cfg.label_key]
            image = self.image_preprocess(image)
            with self._autocast():
                img_emb = self.model.encode_image(image)
                txt_emb = self.model.encode_text()
            logits = img_emb @ txt_emb.T
            all_scores.append(logits.float().cpu())
            all_targets.append(target.to(torch.int64))
        scores = torch.cat(all_scores)
        targets = torch.cat(all_targets)
        result = mean_average_precision(scores, targets, num_classes=REBEN_NUM_CLASSES)
        return {
            "epoch": epoch,
            "val/mAP_macro": result.macro,
            "val/mAP_micro": result.micro,
            "val/n_samples": int(scores.shape[0]),
            "val/eval_time_s": time.time() - t0,
        }

    # ---------------------------------------------------------- checkpoints

    def _improved(self, value: float) -> bool:
        if self.cfg.mode == "max":
            return value > self.best_metric
        return value < self.best_metric

    def save_checkpoint(self, tag: str, payload: dict | None = None) -> Path:
        path = self.output_dir / f"{tag}.pt"
        blob = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "best_metric": self.best_metric,
        }
        if self.lr_scheduler is not None:
            blob["lr_scheduler"] = self.lr_scheduler.state_dict()
        if payload is not None:
            blob["extra"] = payload
        torch.save(blob, path)
        return path

    # --------------------------------------------------------------- fit

    def fit(self) -> None:
        for epoch in range(self.cfg.max_epochs):
            train_metrics = self.train_epoch(epoch)
            self._log(train_metrics)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            if (epoch + 1) % max(1, self.cfg.eval_every_n_epochs) == 0:
                val_metrics = self.validate(epoch)
                self._log(val_metrics)

                metric = val_metrics.get(self.cfg.monitor)
                if metric is not None and self._improved(metric):
                    self.best_metric = metric
                    saved = self.save_checkpoint(
                        "best",
                        payload={"monitor": self.cfg.monitor, "value": metric},
                    )
                    self._log({
                        "epoch": epoch,
                        "ckpt_saved": str(saved),
                        f"best/{self.cfg.monitor}": metric,
                    })

            self.save_checkpoint("last")

            if self.cfg.max_steps > 0 and self.global_step >= self.cfg.max_steps:
                break

        self._log({"trained_steps": self.global_step, "best_metric": self.best_metric})


def build_class_frequencies_from_loader(
    loader: Iterable, label_key: str = "label", num_classes: int = REBEN_NUM_CLASSES,
) -> Tensor:
    """Sum binary labels over a (possibly subsampled) train loader.

    Used to seed the CB-ACL loss when no precomputed JSON is on disk.
    """
    counts = torch.zeros(num_classes, dtype=torch.int64)
    for batch in loader:
        target = batch[label_key].to(torch.int64)
        counts += target.sum(dim=0)
    return counts
