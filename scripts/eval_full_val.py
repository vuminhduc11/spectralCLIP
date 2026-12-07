"""Full-validation eval pass for a trained SpectralCLIP ablation checkpoint.

The training runs cap intermediate validation at ``trainer.max_val_batches``
(200 batches / 6400 samples for the Ablation-1 cells) to keep per-epoch
wall-clock tractable. That capped number is fine for *model selection* but is
not the number that belongs in the paper: the headline mAP and -- crucially --
the head / medium / tail bucket breakdown need the entire reBEN validation
split (122,342 patches).

This script rebuilds the exact model an experiment config describes, loads a
checkpoint's weights into it, and runs the **full** val loader (no
``max_val_batches`` cap). It reports:

  - macro / micro mAP over all 19 classes,
  - the per-class AP vector,
  - head / medium / tail bucketed mAP, where the buckets come from the
    training-set class frequencies (the same long-tail split the paper uses).

The head/tail split is defined by *rank* of class frequency, so the cached
0.1-subset frequency vector written during training ranks the 19 classes the
same way the full train split would; we load it when present and fall back to
counting on whatever train loader the config builds.

Usage (workstation):

    python scripts/eval_full_val.py \
        experiment=spectralclip_final \
        +eval.ckpt=outputs/spectralclip_final/best.pt \
        +eval.out_csv=paper/tables/spectralclip_final_perclass.csv \
        +eval.tag=final

``experiment`` must be the SAME config the checkpoint was trained with so the
model architecture (num_ctx, prompt_family, ctx_init_phrase) matches the saved
state_dict exactly.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import hydra
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

# Reuse the exact build helpers the trainer uses so the architecture matches
# the checkpoint byte-for-byte.
from train_spectralclip import _build_data, _build_model
from spectralclip.eval.metrics import (
    bucketed_map,
    head_tail_split,
    mean_average_precision,
)
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES, REBEN_NUM_CLASSES
from spectralclip.train.trainer import build_class_frequencies_from_loader


def _resolve_amp_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def _load_class_frequencies(cfg: DictConfig, data_module) -> torch.Tensor:
    """Class frequencies for the head/tail split.

    Prefers the cached vector the trainer wrote (``reben_v2_train_class_freq.pt``
    under the ckpt dir); falls back to a one-pass count over the train loader.
    """
    freq_cache = Path(cfg.paths.ckpt_dir) / "reben_v2_train_class_freq.pt"
    if freq_cache.exists():
        freqs = torch.load(freq_cache, weights_only=True)
        print(f"Loaded class frequencies from {freq_cache}: "
              f"total positives={int(freqs.sum())}")
        return freqs
    print("Class-frequency cache missing; counting on the train loader...")
    train_loader = data_module.train_dataloader()
    freqs = build_class_frequencies_from_loader(
        train_loader, num_classes=REBEN_NUM_CLASSES,
    )
    return freqs


@torch.no_grad()
def _full_val_scores(model, data_module, image_preprocess, device, amp_dtype,
                     limit_batches: int = -1):
    """Run the entire val split, returning (scores, targets) on CPU.

    ``limit_batches > 0`` stops early -- a smoke knob to verify the whole
    pipeline (ckpt load + preprocess + metrics) end-to-end in seconds before
    committing to the ~25 min full pass. The reported numbers are then NOT
    the paper numbers; the console banner flags this.
    """
    val_loader = data_module.val_dataloader()
    n_batches = len(val_loader) if limit_batches <= 0 else min(limit_batches, len(val_loader))
    print(f"Full val batches: {n_batches} "
          f"(batch_size={data_module.cfg.batch_size}"
          f"{', LIMITED smoke run' if limit_batches > 0 else ''})")

    model.eval()
    # Text embeddings are identical for every image batch -- compute once.
    use_amp = amp_dtype != torch.float32 and device.type == "cuda"

    all_scores: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    t0 = time.time()
    last_report = t0

    # Precompute the (frozen) text tower once.
    if use_amp:
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            txt_emb = model.encode_text()
    else:
        txt_emb = model.encode_text()

    for i, batch in enumerate(val_loader):
        if limit_batches > 0 and i >= limit_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"]
        image = image_preprocess(image)
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                img_emb = model.encode_image(image)
                logits = img_emb @ txt_emb.T
        else:
            img_emb = model.encode_image(image)
            logits = img_emb @ txt_emb.T
        all_scores.append(logits.float().cpu())
        all_targets.append(target.to(torch.int64))

        now = time.time()
        if now - last_report > 30.0:
            done = i + 1
            rate = done / (now - t0)
            eta = (n_batches - done) / max(rate, 1e-9)
            print(f"  val batch {done}/{n_batches}  "
                  f"({rate:.1f} batch/s, ETA {eta/60:.1f} min)", flush=True)
            last_report = now

    scores = torch.cat(all_scores)
    targets = torch.cat(all_targets)
    print(f"Full val complete: {scores.shape[0]} samples in "
          f"{(time.time() - t0)/60:.1f} min")
    return scores, targets


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    # Hydra chdir's into a timestamped run dir, so resolve any relative
    # ckpt / output paths against the directory the user actually launched
    # from, not the run dir.
    orig_cwd = Path(get_original_cwd())

    def _resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (orig_cwd / path)

    eval_cfg = cfg.get("eval", {})
    ckpt_path = eval_cfg.get("ckpt")
    if ckpt_path is None:
        raise SystemExit(
            "Pass the checkpoint to evaluate, e.g. "
            "`+eval.ckpt=outputs/spectralclip_final/best.pt`."
        )
    ckpt_path = _resolve(ckpt_path)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    tag = str(eval_cfg.get("tag", cfg.get("experiment_name", "eval")))
    out_csv = eval_cfg.get(
        "out_csv", f"paper/tables/{cfg.get('experiment_name', 'eval')}_full_val_perclass.csv",
    )
    out_csv = _resolve(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = _resolve_amp_dtype(str(cfg.trainer.get("mixed_precision", "bf16")))
    print(f"Device: {device}  AMP: {cfg.trainer.get('mixed_precision', 'bf16')}")
    print(f"Experiment: {cfg.get('experiment_name')}  ckpt: {ckpt_path}")

    # 1) Data + model rebuilt exactly as the config describes.
    data_module = _build_data(cfg.data)
    data_module.setup("validate")
    model, bundle = _build_model(cfg.model, device)

    # 2) Load the trained weights. Non-persistent buffers (the tokenizer
    #    `tokens` buffer) are excluded from both state_dicts, so strict=True
    #    matches cleanly; the frozen backbone weights are simply overwritten
    #    with the (identical) saved copy.
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The only acceptable "missing" keys are non-persistent buffers we never
    # saved; anything else means the architecture does not match the ckpt.
    real_missing = [k for k in missing if not k.endswith(".tokens")]
    if real_missing or unexpected:
        raise SystemExit(
            f"State-dict mismatch loading {ckpt_path}.\n"
            f"  missing (excl. non-persistent .tokens): {real_missing}\n"
            f"  unexpected: {list(unexpected)}\n"
            "Make sure `experiment=` matches the config the ckpt was trained with."
        )
    saved_metric = (blob.get("extra") or {}).get("value") if isinstance(blob, dict) else None
    if saved_metric is not None:
        print(f"Checkpoint's recorded {blob['extra'].get('monitor')} = {saved_metric:.4f} "
              "(capped val during training)")

    # 3) Full val pass (or a capped smoke run when eval.limit_batches > 0).
    limit_batches = int(eval_cfg.get("limit_batches", -1))
    scores, targets = _full_val_scores(
        model, data_module, bundle.image_preprocess, device, amp_dtype,
        limit_batches=limit_batches,
    )
    if limit_batches > 0:
        print(f"\n*** SMOKE RUN (limit_batches={limit_batches}) -- numbers below "
              "are NOT the paper numbers; rerun without eval.limit_batches. ***")

    # 4) Metrics + long-tail buckets.
    result = mean_average_precision(scores, targets, num_classes=REBEN_NUM_CLASSES)
    freqs = _load_class_frequencies(cfg, data_module)
    split = head_tail_split(freqs, head_fraction=0.2, tail_fraction=0.2)
    buckets = bucketed_map(result.per_class, split)

    bucket_of = {}
    for idx in split.head:
        bucket_of[idx] = "head"
    for idx in split.medium:
        bucket_of[idx] = "medium"
    for idx in split.tail:
        bucket_of[idx] = "tail"

    # 5) Console summary.
    print("\n==== FULL-VAL RESULTS ====")
    print(f"n_samples      : {scores.shape[0]}")
    print(f"mAP_macro      : {result.macro:.4f}")
    print(f"mAP_micro      : {result.micro:.4f}")
    print(f"head mAP  (n={len(split.head)}) : {buckets['head']:.4f}")
    print(f"medium mAP(n={len(split.medium)}): {buckets['medium']:.4f}")
    print(f"tail mAP  (n={len(split.tail)}) : {buckets['tail']:.4f}")
    print("\nPer-class AP (sorted by train frequency, head -> tail):")
    order = sorted(range(REBEN_NUM_CLASSES), key=lambda i: int(freqs[i]), reverse=True)
    for i in order:
        print(f"  [{bucket_of[i]:>6}] freq={int(freqs[i]):>7}  "
              f"AP={float(result.per_class[i]):.4f}  {REBEN_CLASS_NAMES[i]}")

    # 6) Write per-class CSV. A smoke run goes to a *.smoke.csv sidecar so it
    #    never clobbers the real paper table.
    if limit_batches > 0:
        out_csv = out_csv.with_suffix(".smoke.csv")
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tag", "class_idx", "class_name", "train_freq", "bucket", "AP"])
        for i in range(REBEN_NUM_CLASSES):
            w.writerow([
                tag, i, REBEN_CLASS_NAMES[i], int(freqs[i]),
                bucket_of[i], f"{float(result.per_class[i]):.6f}",
            ])
    print(f"\nPer-class AP written to {out_csv}")

    # 7) Write a one-line summary JSON next to it (machine-readable for the
    #    ablation table update step).
    summary = {
        "tag": tag,
        "experiment": cfg.get("experiment_name"),
        "ckpt": str(ckpt_path),
        "n_samples": int(scores.shape[0]),
        "mAP_macro": result.macro,
        "mAP_micro": result.micro,
        "head_mAP": buckets["head"],
        "medium_mAP": buckets["medium"],
        "tail_mAP": buckets["tail"],
        "head_classes": list(split.head),
        "medium_classes": list(split.medium),
        "tail_classes": list(split.tail),
    }
    summary_path = out_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to {summary_path}")

    # 8) Per-sample scores for paired bootstrap (scripts/compare_runs.py).
    #    The val loader does not shuffle, so row i is the same patch in every run;
    #    compare_runs.py asserts identical targets as an alignment check.
    scores_path = out_csv.with_suffix(".scores.pt")
    torch.save({
        "tag": tag,
        "scores": scores,
        "targets": targets.to(torch.uint8),
        "split": {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)},
    }, scores_path)
    print(f"Per-sample scores written to {scores_path}")


if __name__ == "__main__":
    main()
