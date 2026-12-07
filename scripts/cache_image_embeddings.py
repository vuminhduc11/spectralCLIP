"""Encode every patch of a packed set once with the frozen MS-CLIP image tower.

Block A (prompt + loss experiments) keeps the image encoder frozen and applies
no image augmentation, so each patch's image embedding is a constant. Computing
it once turns every later block-A run into text-side-only training. Rows follow
the packed index order, so the cache lines up with ``{set}_index.parquet`` and
with the ``*.scores.pt`` files compared by scripts/compare_runs.py.

Variants:
- ``full``     : the 10 bands MS-CLIP consumes (B01, B09 dropped by its preprocess).
- ``rgb_only`` : the 7 non-RGB bands among those 10 (B05, B06, B07, B08, B8A, B11,
                 B12) replaced by their reBEN training-set mean — experiment A15
                 (does information outside RGB carry class signal, same model?).

    python scripts/cache_image_embeddings.py --set val --variant full
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PACKED_SETS, PackedReBENDataset
from spectralclip.data.spectral_indices import BAND_INDEX
from spectralclip.data.transforms import BIGEARTHNET_S2_MEAN_REBEN

NON_RGB_BANDS = ("B05", "B06", "B07", "B08", "B8A", "B11", "B12")


class MaskNonRGB:
    """Replace the 7 non-RGB MS-CLIP bands by their reBEN train mean (raw DN)."""

    def __init__(self) -> None:
        self.idx = [BAND_INDEX[b] for b in NON_RGB_BANDS]
        self.mean = torch.tensor([BIGEARTHNET_S2_MEAN_REBEN[i] for i in self.idx]).view(-1, 1, 1)

    def __call__(self, sample: dict) -> dict:
        s2 = sample["s2"].clone()
        s2[self.idx] = self.mean.expand(-1, *s2.shape[1:])
        sample["s2"] = s2
        return sample


def cache_stem(set_name: str, variant: str, cloud: float = 0.0, cloud_variant: str = "cloud_like") -> str:
    """File stem of a cache, e.g. msclip10_val_full_c0.25_cloud_like.

    Built as a plain string on purpose: Path.with_suffix would treat ".25_cloud_like"
    as the extension and silently collapse every cloud level onto one file.
    """
    suffix = f"_c{cloud:.2f}_{cloud_variant}" if cloud > 0 else ""
    return f"msclip10_{set_name}_{variant}{suffix}"


@torch.no_grad()
def encode_dataset(encode, dataset, batch_size: int = 256, num_workers: int = 0,
                   device: torch.device = torch.device("cpu")) -> np.ndarray:
    """L2-normalised embeddings of every sample, in dataset order, as float32."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                        shuffle=False, pin_memory=device.type == "cuda")
    out = []
    for batch in loader:
        emb = encode(batch["s2"].to(device, non_blocking=True))
        out.append(F.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", choices=PACKED_SETS, required=True)
    p.add_argument("--variant", choices=("full", "rgb_only"), default="full")
    p.add_argument("--cloud", type=float, default=0.0, help="simulated cloud coverage c (thesis 2.8)")
    p.add_argument("--cloud-variant", choices=("cloud_like", "missing"), default="cloud_like")
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=6)
    args = p.parse_args()

    from spectralclip.models.msclip_loader import load_msclip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_msclip(channels=10, device=device)
    model, preprocess = bundle.model.eval(), bundle.image_preprocess

    def encode(s2_12: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model.encode_image(preprocess(s2_12))

    transform = MaskNonRGB() if args.variant == "rgb_only" else None
    if args.cloud > 0:
        from spectralclip.data.cloud_sim import CloudOcclusion
        transform = CloudOcclusion(args.cloud, args.cloud_variant)
    dataset = PackedReBENDataset(args.data_dir / "bigearthnet_v2_packed", args.set, transform)
    t0 = time.time()
    emb = encode_dataset(encode, dataset, args.batch_size, args.num_workers, device)
    seconds = time.time() - t0

    out_dir = args.data_dir / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = cache_stem(args.set, args.variant, args.cloud, args.cloud_variant)
    np.save(out_dir / f"{stem}.npy", emb)
    meta = {
        "set": args.set, "variant": args.variant, "cloud": args.cloud, "cloud_variant": args.cloud_variant, "n": int(emb.shape[0]), "dim": int(emb.shape[1]),
        "checkpoint": bundle.checkpoint_path, "autocast": "bf16" if device.type == "cuda" else "fp32",
        "seconds": round(seconds, 1), "patches_per_second": round(emb.shape[0] / seconds, 1),
        "num_workers": args.num_workers, "batch_size": args.batch_size,
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
