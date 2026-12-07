"""SpectralCLIP training entry point (Hydra-driven).

Smoke run (laptop or workstation, CPU-friendly, no real data needed if
`data.fraction` is tiny):

    python scripts/train_spectralclip.py experiment=smoke

Full fine-tune (workstation):

    python scripts/train_spectralclip.py \\
        experiment=spectralclip_v1 \\
        data.fraction=1.0 \\
        trainer.max_epochs=20

Prompt ablations can be expressed by
overriding ``model.prompt_learner.num_ctx`` and
``model.prompt_learner.prompt_family`` from the command line.
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import torch
from hydra.utils import get_original_cwd, instantiate
from omegaconf import DictConfig, OmegaConf

from spectralclip.data.bigearthnet_v2 import BigEarthNetV2Config, BigEarthNetV2Module
from spectralclip.models.msclip_loader import load_msclip
from spectralclip.models.spectral_text_encoder import (
    SpectralPromptConfig,
    SpectralPromptLearner,
)
from spectralclip.models.spectralclip import SpectralCLIP, freeze_module
from spectralclip.prompts.prompt_templates import get_prompts
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES, REBEN_NUM_CLASSES
from spectralclip.train.trainer import (
    Trainer,
    TrainerConfig,
    build_class_frequencies_from_loader,
)


def _build_data(cfg_data: DictConfig) -> BigEarthNetV2Module:
    """Build the BigEarthNetV2Module via Hydra's recursive instantiation.

    The data config is shaped as
        _target_: ...BigEarthNetV2Module
        cfg:
          _target_: ...BigEarthNetV2Config
          ...
    so a single instantiate() call gives us a fully wired Module.
    """
    return instantiate(cfg_data)


def _build_model(cfg_model: DictConfig, device: torch.device):
    """Build the SpectralCLIP wrapper from cfg.model.

    Recognised cfg.model.kind values:
      - spectralclip: MS-CLIP backbone + SpectralPromptLearner + temperature
      - msclip_zs:    MS-CLIP backbone + plain class-name prompts (no learnable ctx)
    """
    kind = cfg_model.get("kind", "spectralclip")
    backbone_cfg = cfg_model.backbone
    bundle = load_msclip(
        channels=backbone_cfg.get("channels", 10),
        hf_repo=backbone_cfg.get("hf_repo"),
        hf_file=backbone_cfg.get("hf_file"),
        base_model=backbone_cfg.get("base_model", "ViT-B-16"),
        device=device,
    )
    if backbone_cfg.get("freeze_image_encoder", True):
        freeze_module(bundle.model, frozen=True)
        # But keep logit_scale parameter (open_clip stores it on the model) trainable.
        if hasattr(bundle.model, "logit_scale"):
            bundle.model.logit_scale.requires_grad_(True)

    if kind == "spectralclip":
        learner_cfg = cfg_model.prompt_learner
        prompt_family = learner_cfg.get("prompt_family", "spectral_short")
        class_prompts = get_prompts(prompt_family, REBEN_CLASS_NAMES)
        prompt_learner = SpectralPromptLearner(
            clip_text_backbone=bundle.model,
            tokenizer=bundle.tokenizer,
            class_prompts=class_prompts,
            config=SpectralPromptConfig(
                num_ctx=int(learner_cfg.get("num_ctx", 4)),
                ctx_init_std=float(learner_cfg.get("ctx_init_std", 0.02)),
                ctx_init_phrase=learner_cfg.get("ctx_init_phrase"),
                freeze_backbone=bool(learner_cfg.get("freeze_backbone", True)),
                normalize_output=bool(learner_cfg.get("normalize_output", True)),
            ),
        ).to(device)
    elif kind == "msclip_zs":
        prompts_cfg = cfg_model.prompts
        prompt_family = prompts_cfg.get("prompt_family", "rgb")
        class_prompts = get_prompts(prompt_family, REBEN_CLASS_NAMES)
        prompt_learner = SpectralPromptLearner(
            clip_text_backbone=bundle.model,
            tokenizer=bundle.tokenizer,
            class_prompts=class_prompts,
            config=SpectralPromptConfig(
                num_ctx=0,  # zero-shot baseline: no learnable context
                freeze_backbone=True,
                normalize_output=True,
            ),
        ).to(device)
    else:
        raise ValueError(f"Unknown model kind {kind!r}; expected 'spectralclip' or 'msclip_zs'.")

    model = SpectralCLIP.from_bundle(
        bundle, prompt_learner,
        learnable_logit_scale=bool(cfg_model.get("learnable_logit_scale", True)),
    ).to(device)
    return model, bundle


def _build_loss(cfg_loss: DictConfig, class_freqs: torch.Tensor, train_num: int | None = None):
    """Instantiate any of our loss modules, injecting class statistics.

    CB-ACL and the Distribution-Balanced competitor both need the per-class
    frequency vector; DB-Loss additionally needs the number of training images
    (``train_num``) for its negative-tolerant init bias.
    """
    target = cfg_loss._target_
    if target.endswith("ClassBalancedAsymmetricContrastiveLoss"):
        return instantiate(cfg_loss, class_frequencies=class_freqs.tolist())
    if target.endswith("DistributionBalancedLoss"):
        if train_num is None:
            raise ValueError("DistributionBalancedLoss requires train_num (number of training images).")
        return instantiate(cfg_loss, class_frequencies=class_freqs.tolist(), train_num=int(train_num))
    return instantiate(cfg_loss)


def _build_optimizer(cfg_optim: DictConfig, model: SpectralCLIP, loss_fn=None):
    """AdamW with per-group LRs: ctx, logit_scale, backbone, loss_temperature.

    The loss module can own trainable parameters too -- most importantly the
    CB-ACL class-aware temperature ``log_inv_tau`` (shape (C,)) and the
    InfoNCE ``logit_scale`` scalar. These live on ``loss_fn``, NOT on
    ``model``, so ``model.parameter_groups`` never sees them. If we don't add
    them here they sit frozen at their init for the whole run -- which would
    silently neuter Contribution 3's central mechanism. We give them the same
    LR as the model's logit_scale (they are all temperatures).
    """
    base_lr = float(cfg_optim.get("lr", 1e-4))
    weight_decay = float(cfg_optim.get("weight_decay", 0.05))
    betas = tuple(cfg_optim.get("betas", (0.9, 0.98)))
    ctx_lr = float(cfg_optim.get("ctx_lr", base_lr))
    scale_lr = float(cfg_optim.get("scale_lr", base_lr * 0.1))
    backbone_lr = float(cfg_optim.get("backbone_lr", base_lr * 0.01))
    groups = model.parameter_groups(
        ctx_lr=ctx_lr, scale_lr=scale_lr, backbone_lr=backbone_lr,
    )
    if loss_fn is not None:
        loss_params = [p for p in loss_fn.parameters() if p.requires_grad]
        if loss_params:
            groups.append({"params": loss_params, "lr": scale_lr, "name": "loss_temperature"})
    return torch.optim.AdamW(groups, weight_decay=weight_decay, betas=betas)


def _build_scheduler(cfg_sched: DictConfig | None, optimizer):
    if cfg_sched is None:
        return None
    sched_cfg = OmegaConf.to_container(cfg_sched, resolve=True)
    if "_target_" not in sched_cfg:
        return None
    return instantiate(cfg_sched, optimizer=optimizer)


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")
    print(f"Device: {device}")

    # 1) Data
    data_module = _build_data(cfg.data)
    data_module.setup("fit")
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    print(f"Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

    # 2) Model
    model, bundle = _build_model(cfg.model, device)

    # Optional warm start: load a previous checkpoint's weights into the freshly
    # built model BEFORE training. Used for the Stage-2 unfreeze run, which
    # resumes from the frozen-backbone Stage-1 best.pt and then fine-tunes the
    # backbone at a low LR. requires_grad is set by _build_model from the model
    # config (freeze flags), so warm-starting does not re-freeze anything.
    init_from = cfg.get("init_from")
    if init_from:
        init_path = Path(init_from)
        if not init_path.is_absolute():
            init_path = Path(get_original_cwd()) / init_path
        if not init_path.exists():
            raise FileNotFoundError(f"init_from checkpoint not found: {init_path}")
        blob = torch.load(init_path, map_location=device, weights_only=False)
        state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        missing, unexpected = model.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if not k.endswith(".tokens")]
        if real_missing or unexpected:
            raise SystemExit(
                f"Warm-start state-dict mismatch from {init_path}.\n"
                f"  missing (excl. .tokens): {real_missing}\n  unexpected: {list(unexpected)}"
            )
        print(f"Warm-started model weights from {init_path}")

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_train:,}")

    # 3) Class frequencies (for CB-ACL / sampler / inspection). Cached in the
    # output dir to avoid re-summing on every run.
    freq_cache = Path(cfg.paths.ckpt_dir) / "reben_v2_train_class_freq.pt"
    freq_cache.parent.mkdir(parents=True, exist_ok=True)
    if freq_cache.exists():
        class_freqs = torch.load(freq_cache, weights_only=True)
        print(f"Loaded class frequencies from {freq_cache}: total positives={int(class_freqs.sum())}")
    else:
        print("Computing class frequencies on the train loader (one pass)...")
        class_freqs = build_class_frequencies_from_loader(
            train_loader, num_classes=REBEN_NUM_CLASSES,
        )
        torch.save(class_freqs, freq_cache)
        print(f"Saved to {freq_cache}")

    # 4) Loss. train_num (number of training images) is needed by DB-Loss's
    #    negative-tolerant init bias; derive it from the materialised train set.
    try:
        train_num = len(train_loader.dataset)  # type: ignore[arg-type]
    except TypeError:
        train_num = len(train_loader) * train_loader.batch_size
    loss_fn = _build_loss(cfg.loss, class_freqs, train_num=train_num).to(device)

    # 5) Optimizer + scheduler. Pass loss_fn so its trainable temperature
    #    parameters (CB-ACL class-aware temps / InfoNCE logit_scale) are
    #    actually optimised rather than left frozen at init.
    optimizer = _build_optimizer(cfg.trainer.optimizer, model, loss_fn)
    scheduler = _build_scheduler(cfg.trainer.get("lr_scheduler"), optimizer)
    n_loss_train = sum(p.numel() for p in loss_fn.parameters() if p.requires_grad)
    if n_loss_train:
        print(f"Trainable loss parameters (temperatures): {n_loss_train:,}")

    # 6) Trainer
    trainer_cfg = TrainerConfig(
        max_epochs=int(cfg.trainer.max_epochs),
        max_steps=int(cfg.trainer.get("max_steps", -1)),
        gradient_accumulation_steps=int(cfg.trainer.get("gradient_accumulation_steps", 1)),
        mixed_precision=str(cfg.trainer.get("mixed_precision", "bf16")),
        grad_clip_norm=float(cfg.trainer.get("grad_clip_norm", 1.0)),
        eval_every_n_epochs=int(cfg.trainer.get("eval_every_n_epochs", 1)),
        log_every_n_steps=int(cfg.trainer.get("log_every_n_steps", 50)),
        max_val_batches=int(cfg.trainer.get("max_val_batches", -1)),
        monitor=str(cfg.trainer.get("monitor", "val/mAP_macro")),
        mode=str(cfg.trainer.get("mode", "max")),
    )
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=trainer_cfg,
        output_dir=output_dir,
        device=device,
        image_preprocess=bundle.image_preprocess,
    )

    print(f"Starting fit() for up to {trainer_cfg.max_epochs} epochs "
          f"(or {trainer_cfg.max_steps} steps).")
    trainer.fit()
    print(f"Done. Best {trainer_cfg.monitor} = {trainer.best_metric:.4f}")


if __name__ == "__main__":
    # Hydra captures sys.argv; just call main.
    main()
