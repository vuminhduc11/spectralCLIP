"""A16: GeoRSCLIP (RGB only) zero-shot on the full reBEN validation split -- external reference for H20 (thesis 3.2.4).

Pre-registered as "GeoRSCLIP (chỉ RGB) zero-shot, prompt tên lớp trần — mốc tham chiếu ngoài", not tested
statistically. Model: Zilun/GeoRSCLIP ckpt/RS5M_ViT-B-32.pt (open_clip ViT-B-32). Input: true-colour B04, B03, B02
L2A DN scaled to [0, 1] by DN / 3000 (an 8-bit-like true-colour stretch, the image domain GeoRSCLIP was trained on),
resized to 224 and normalised with the CLIP mean / std. Prompt: "a satellite image of {class name}." per class.

Writes paper/tables/zeroshot/A16.summary.json and A16.scores.pt.

  python scripts/zeroshot_georsclip.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.data.spectral_indices import BAND_INDEX
from spectralclip.eval.metrics import bucketed_map, head_tail_split, mean_average_precision
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

from zeroshot_eval import multi_hot

ROOT = Path(__file__).resolve().parents[1]
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def main() -> None:
    device = torch.device("cuda")
    packed = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed"
    ckpt = hf_hub_download("Zilun/GeoRSCLIP", "ckpt/RS5M_ViT-B-32.pt")
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained=ckpt)
    model = model.to(device).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        text = F.normalize(model.encode_text(tok([f"a satellite image of {c.lower()}." for c in REBEN_CLASS_NAMES]).to(device)).float(), dim=-1)

    rgb = [BAND_INDEX[b] for b in ("B04", "B03", "B02")]
    scores = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in DataLoader(PackedReBENDataset(packed, "val"), batch_size=256, num_workers=6):
            x = (b["s2"][:, rgb].float() / 3000.0).clamp(0, 1)
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            x = ((x - MEAN) / STD).to(device)
            scores.append((F.normalize(model.encode_image(x).float(), dim=-1) @ text.T).float().cpu())
    scores = torch.cat(scores)
    y = multi_hot(packed / "val_index.parquet")
    split = head_tail_split(multi_hot(packed / "train_index.parquet").sum(0), 0.2, 0.2)
    r = mean_average_precision(scores, y.long())
    summary = {"tag": "A16", "model": "GeoRSCLIP RS5M_ViT-B-32 (RGB, zero-shot)", "n": len(y), "mAP_macro": r.macro,
               "mAP_micro": r.micro, **{f"{k}_mAP": v for k, v in bucketed_map(r.per_class, split).items()},
               "per_class_AP": {c: float(a) for c, a in zip(REBEN_CLASS_NAMES, r.per_class)}}
    out = ROOT / "paper" / "tables" / "zeroshot"
    torch.save({"tag": "A16", "scores": scores, "targets": y,
                "split": {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)}}, out / "A16.scores.pt")
    (out / "A16.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class_AP"}, indent=1))


if __name__ == "__main__":
    main()
