"""Reproduce IBM Llama3-MS-CLIP zero-shot on BigEarthNet v2.0 val (10-band Sentinel-2).

Phase 1 baseline #3 -- the most competitive baseline for SpectralCLIP. MS-CLIP
(Marimo et al., arxiv:2503.15969, IBM 2025) is a multi-spectral CLIP fine-tuned
from LAION CLIP-ViT-B/16 on SSL4EO-S12 v1.1 (~1M Sentinel-2 images) with
Llama-3-generated captions. By default it consumes 10 Sentinel-2 bands (the
canonical 12-band stack minus B01 coastal aerosol and B09 water vapour, the
two 60 m bands).

We avoid installing the full `msclip` inference layer because it pulls
`tifffile`, `tabulate`, and a GIS stack (fiona/shapely/rtree/pyproj) that
are needed only for the package's CLI / vector-data benchmark scripts.
Instead we use `msclip.model.model_arch.CLIPDualEncoderModel` directly --
that path stays in pure-Python / open_clip territory.

Smoke test (no data needed):
    python scripts/reproduce_msclip.py --smoke

Real eval:
    python scripts/reproduce_msclip.py \\
        --output-csv paper/tables/baselines_bigearthnet.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torchmetrics.functional.classification import multilabel_f1_score

from spectralclip.data.bigearthnet_v2 import BigEarthNetV2Config, BigEarthNetV2Module
from spectralclip.data.spectral_indices import BAND_INDEX
from spectralclip.eval.metrics import (
    bucketed_map,
    head_tail_split,
    mean_average_precision,
)
from spectralclip.prompts.prompt_templates import get_prompts
from spectralclip.prompts.reben_classes import REBEN_NUM_CLASSES

# Llama3-MS-CLIP-Base HF identifiers (resolved 2026-05-23; IBM has shifted
# these in the past).
MSCLIP_HF_REPO = "ibm-esa-geospatial/Llama3-MS-CLIP-base"
MSCLIP_HF_FILE = "Llama3_MS_CLIP_weights.pt"

# 10-band selection: canonical (B01, B02, B03, B04, B05, B06, B07, B08, B8A,
# B09, B11, B12) -> drop B01 (index 0) and B09 (index 9). The remaining order
# is the one the published MS-CLIP stats below expect.
MS10_BAND_INDICES: tuple[int, ...] = (
    BAND_INDEX["B02"], BAND_INDEX["B03"], BAND_INDEX["B04"], BAND_INDEX["B05"],
    BAND_INDEX["B06"], BAND_INDEX["B07"], BAND_INDEX["B08"], BAND_INDEX["B8A"],
    BAND_INDEX["B11"], BAND_INDEX["B12"],
)

# Per-band mean / std published in msclip.inference.utils.pretrained_data_stats
# under the 'ms' key. Values are in raw Sentinel-2 L2A DN units (no division
# by 10000), so we feed the loader raw uint16 reflectance.
MS10_MEAN: tuple[float, ...] = (
    925.161, 1183.128, 1338.041, 1667.254, 2233.633,
    2460.96, 2555.569, 2619.542, 2406.497, 1841.645,
)
MS10_STD: tuple[float, ...] = (
    1205.586, 1223.713, 1399.638, 1403.298, 1378.513,
    1434.924, 1491.141, 1454.089, 1473.248, 1365.08,
)
MSCLIP_IMAGE_SIZE = 224
MSCLIP_BASE_MODEL = "ViT-B-16"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None,
                   help="Override $SPECTRALCLIP_DATA_DIR/bigearthnet_v2.")
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit-batches", type=int, default=0,
                   help="Stop after N batches; 0 = use the whole split.")
    p.add_argument("--smoke", action="store_true",
                   help="Skip real data, run with a synthetic 12-band tensor.")
    p.add_argument("--prompt-family", default="rgb",
                   help="Prompt template family from prompt_templates.PROMPT_FAMILIES.")
    p.add_argument("--hf-repo", default=MSCLIP_HF_REPO,
                   help="Override the HF repo for the MS-CLIP weights.")
    p.add_argument("--hf-file", default=MSCLIP_HF_FILE,
                   help="Override the HF filename for the MS-CLIP weights.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-csv", default="paper/tables/baselines_bigearthnet.csv")
    return p.parse_args()


def load_msclip_model(hf_repo: str, hf_file: str, device: torch.device):
    """Build the IBM CLIPDualEncoderModel and load Llama3-MS-CLIP weights.

    Returns the inner open_clip ViT-B/16 (after the 10-channel conv1 swap) so
    the rest of this script can treat MS-CLIP exactly like any other open_clip
    backbone for encode_image / encode_text.
    """
    # Importing here keeps the smoke-test import surface small and makes the
    # error obvious if pytorch-lightning / msclip itself is missing.
    from msclip.model.model_arch import CLIPDualEncoderModel

    # Silence pytorch-lightning's chatty INFO logs during inference.
    logging.getLogger("lightning").setLevel(logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

    print(f"Building empty MS-CLIP CLIPDualEncoderModel (channels=10, base={MSCLIP_BASE_MODEL})...")
    dual = CLIPDualEncoderModel(
        base_model_str=MSCLIP_BASE_MODEL,
        ckpt="laion2b_s34b_b88K",  # picks the LAION ckpt for initial weight clone
        channels=10,
        clone_weights=True,
    )

    print(f"Downloading {hf_file} from HF {hf_repo}...")
    ckpt_path = hf_hub_download(repo_id=hf_repo, filename=hf_file)
    print(f"  -> {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    # Mirror build_model() in msclip.inference.utils: strict=True.
    dual.load_state_dict(state_dict, strict=True)
    dual = dual.to(device).eval()

    inner = dual.clip_base_model.model  # open_clip ViT-B/16 with 10-channel conv1
    return dual, inner, ckpt_path


def select_10band_for_msclip(image_12: torch.Tensor) -> torch.Tensor:
    """Drop B01 + B09 from a 12-band stack and normalise/resize for MS-CLIP.

    Input:  (B, 12, H, W) raw Sentinel-2 L2A DN (uint16 or float).
    Output: (B, 10, 224, 224) float32 normalised with MS-CLIP's per-band stats.
    """
    if image_12.shape[-3] != 12:
        raise ValueError(f"Expected 12-band input, got {image_12.shape[-3]} bands.")
    x = image_12[:, list(MS10_BAND_INDICES), :, :].to(torch.float32)
    # MS-CLIP's preprocess uses BICUBIC resize then CenterCrop. For square
    # BigEarthNet patches (120 x 120) Resize(224) + CenterCrop(224) is just a
    # 224 x 224 bicubic resize.
    x = F.interpolate(x, size=(MSCLIP_IMAGE_SIZE, MSCLIP_IMAGE_SIZE),
                      mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor(MS10_MEAN, device=x.device).view(1, 10, 1, 1)
    std = torch.tensor(MS10_STD, device=x.device).view(1, 10, 1, 1)
    return (x - mean) / std


def build_text_embeddings(inner_model, tokenizer, prompts, device) -> torch.Tensor:
    tokens = tokenizer(prompts).to(device)
    with torch.no_grad():
        text_emb = inner_model.encode_text(tokens)
    return F.normalize(text_emb, dim=-1)


def _encode_batch(inner_model, image_10: torch.Tensor, text_emb: torch.Tensor,
                  logit_scale: float) -> torch.Tensor:
    with torch.no_grad():
        img_emb = inner_model.encode_image(image_10)
    img_emb = F.normalize(img_emb, dim=-1)
    return (img_emb @ text_emb.T) * logit_scale


def run_smoke(inner_model, text_emb, device, logit_scale) -> None:
    torch.manual_seed(0)
    n_batches, batch = 2, 4
    all_scores, all_targets = [], []
    for _ in range(n_batches):
        # Mimic raw S2 DN distribution: U[0, 3000] per band.
        image = torch.rand(batch, 12, 120, 120, device=device) * 3000.0
        target = (torch.rand(batch, REBEN_NUM_CLASSES, device=device) > 0.85).long()
        logits = _encode_batch(inner_model, select_10band_for_msclip(image),
                               text_emb, logit_scale)
        all_scores.append(logits.cpu())
        all_targets.append(target.cpu())
    scores = torch.cat(all_scores)
    targets = torch.cat(all_targets)
    print(f"[smoke] scores: {tuple(scores.shape)}  targets: {tuple(targets.shape)}")
    result = mean_average_precision(scores, targets)
    print(f"[smoke] mAP macro = {result.macro:.4f}  "
          f"(random data, expect ~{1/REBEN_NUM_CLASSES:.3f})")
    print(f"[smoke] mAP micro = {result.micro:.4f}")
    print("[smoke] pipeline OK")


def run_real_eval(args, inner_model, text_emb, device, logit_scale) -> dict:
    cfg = BigEarthNetV2Config(
        data_root=args.data_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        normalize=False,       # MS-CLIP normalises with its own per-band stats
        shuffle=False,
        drop_last=False,
    )
    dm = BigEarthNetV2Module(cfg)
    dm.setup("validate" if args.split == "val" else "test")
    loader = dm.val_dataloader() if args.split == "val" else dm.test_dataloader()

    all_scores, all_targets = [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        if args.limit_batches and i >= args.limit_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        target = batch["label"].to(torch.int64)
        logits = _encode_batch(inner_model, select_10band_for_msclip(image),
                               text_emb, logit_scale)
        all_scores.append(logits.cpu())
        all_targets.append(target.cpu())
        if (i + 1) % 20 == 0:
            print(f"  batch {i+1}: {(i+1) * args.batch_size} samples / "
                  f"{time.time() - t0:.1f}s elapsed")
    runtime = time.time() - t0
    scores = torch.cat(all_scores)
    targets = torch.cat(all_targets)
    print(f"Eval done: {scores.shape[0]} samples in {runtime:.1f}s.")

    map_result = mean_average_precision(scores, targets)
    probs = torch.sigmoid(scores)
    f1 = multilabel_f1_score(
        probs, targets, num_labels=REBEN_NUM_CLASSES, average="macro"
    ).item()

    class_freq = targets.sum(dim=0)
    split = head_tail_split(class_freq)
    buckets = bucketed_map(map_result.per_class, split)

    return {
        "model": "Llama3-MS-CLIP-Base-10band-zs",
        "split": args.split,
        "n_samples": int(scores.shape[0]),
        "mAP_macro": map_result.macro,
        "mAP_micro": map_result.micro,
        "F1_macro": f1,
        "head_AP": buckets["head"],
        "tail_AP": buckets["tail"],
        # Param count includes the IBM dual-encoder wrapper plus the inner
        # open_clip model; we report the inner backbone params for fairness
        # against CLIP/RemoteCLIP rows in the CSV.
        "params": sum(p.numel() for p in inner_model.parameters()),
        "runtime_s": runtime,
        "prompt_family": args.prompt_family,
    }


def append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    fieldnames = list(row.keys())
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        if is_new:
            w.writeheader()
        w.writerow(row)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    _, inner_model, ckpt_path = load_msclip_model(args.hf_repo, args.hf_file, device)
    tokenizer = open_clip.get_tokenizer(MSCLIP_BASE_MODEL)
    logit_scale = float(inner_model.logit_scale.exp().item())
    print(f"  logit_scale = {logit_scale:.2f}")
    print(f"  checkpoint  = {ckpt_path}")

    prompts = get_prompts(args.prompt_family)
    print(f"Prompts ({args.prompt_family}, n={len(prompts)}):")
    for i, p in enumerate(prompts[:3]):
        print(f"  [{i}] {p}")
    if len(prompts) > 3:
        print(f"  ... ({len(prompts) - 3} more)")
    text_emb = build_text_embeddings(inner_model, tokenizer, prompts, device)
    print(f"Text embeddings: {tuple(text_emb.shape)}")

    if args.smoke:
        run_smoke(inner_model, text_emb, device, logit_scale)
        return 0

    row = run_real_eval(args, inner_model, text_emb, device, logit_scale)
    for k, v in row.items():
        if isinstance(v, float):
            print(f"  {k:14s}: {v:.4f}")
        else:
            print(f"  {k:14s}: {v}")
    append_csv_row(Path(args.output_csv), row)
    print(f"Appended row to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
