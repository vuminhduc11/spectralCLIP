"""Compute cost of the three fusion designs F1 (early) / F2 (mid) / F3 (late), thesis 3.6.3.

Builds each encoder exactly like scripts/train_block_b.py (cells B2, B10, B3:
optical tower frozen, radar A), feeds one real validation batch of 64 and
measures, after warm-up: peak GPU memory and time of one training step
(forward + text prompts + loss + backward + AdamW), and inference throughput.
Data loading is excluded, so the numbers isolate the model.

    python scripts/bench_fusion.py   # -> docs/data/bench_fusion.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.models.fusion import MultiSourceEncoder
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets

from train_block_a import CONFIG as BLOCK_A
from train_block_b import CONFIG, ROOT, build_radar, s1_normalizer

CELLS = {"F1 (B2)": "B2", "F2 (B10)": "B10", "F3 (B3)": "B3"}
WARMUP, STEPS = 5, 20


def sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def main() -> None:
    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    acfg = OmegaConf.to_container(OmegaConf.load(BLOCK_A), resolve=True)
    mc, device = cfg["model"], torch.device("cuda")
    a6 = acfg["cells"][cfg["text_from_block_a"]]
    packed = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed"
    b = next(iter(DataLoader(PackedReBENDataset(packed, "val"), batch_size=cfg["train"]["batch_size"])))
    s2, s1, y = b["s2"].to(device), b["s1"].to(device), b["label"].to(device).float()
    norm = s1_normalizer()

    from spectralclip.models.msclip_loader import load_msclip

    out = {}
    for label, name in CELLS.items():
        cell = cfg["cells"][name]
        bundle = load_msclip(channels=10, device=device)
        radar = build_radar(cell["radar"], bundle.model.visual, device) if "radar" in cell else None
        enc = MultiSourceEncoder(cell["mode"], bundle.model.visual, bundle.image_preprocess, radar,
                                 gate_bias=mc["gate_bias"], cloud_threshold_dn=mc["cloud_threshold_dn"],
                                 mid_block=mc["mid_block"]).to(device)
        learner = SpectralPromptLearner(
            bundle.model, bundle.tokenizer, prompt_sets(a6["prompt_family"]),
            SpectralPromptConfig(num_ctx=acfg["prompt"]["num_ctx"], ctx_init_phrase=acfg["prompt"]["ctx_init_phrase"],
                                 freeze_backbone=True)).to(device)
        params = [p for p in list(enc.parameters()) + list(learner.parameters()) if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-5)

        def train_step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, _ = enc(s2, norm(s1), s1)
                text = learner()
            loss = F.binary_cross_entropy_with_logits(100 * emb.float() @ text.float().T, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        enc.train()
        for _ in range(WARMUP):
            train_step()
        torch.cuda.reset_peak_memory_stats()
        t0 = sync_time()
        for _ in range(STEPS):
            train_step()
        step_s = (sync_time() - t0) / STEPS
        train_peak = torch.cuda.max_memory_allocated() / 2**30

        enc.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(WARMUP):
                enc(s2, norm(s1), s1)
            torch.cuda.reset_peak_memory_stats()
            t0 = sync_time()
            for _ in range(STEPS):
                enc(s2, norm(s1), s1)
            infer_s = (sync_time() - t0) / STEPS
        out[label] = {
            "cell": name,
            "trainable_params_M": round(sum(p.numel() for p in params) / 1e6, 2),
            "train_step_s": round(step_s, 4),
            "train_peak_GiB": round(train_peak, 2),
            "infer_patches_per_s": round(len(y) / infer_s, 1),
            "infer_peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        print(label, json.dumps(out[label]), flush=True)
        del enc, learner, bundle, opt
        torch.cuda.empty_cache()

    dest = ROOT / "docs" / "data" / "bench_fusion.json"
    dest.write_text(json.dumps({"batch": len(y), "gpu": torch.cuda.get_device_name(), "results": out}, indent=2),
                    encoding="utf-8")
    print(f"Written to {dest}")


if __name__ == "__main__":
    main()
