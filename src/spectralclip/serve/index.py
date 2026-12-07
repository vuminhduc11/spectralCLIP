"""Portable patch-archive index for open-vocabulary search and browsing.

``build_index`` runs a checkpoint over a set of patches once and stores everything the product needs at query time:
image embeddings (text -> image search), the model's predicted labels, the reference labels, per-item metadata
(acquisition date, satellite, place, coordinates) and RGB previews. The result is a self-contained directory that
the CLI and the API load without the source dataset.

``ArchiveIndex`` loads such a directory and ranks its items against a free-text query, zero-shot: the query is put in
the frame "A Sentinel-2 image of {query}." (the frame of the zero-shot map, H39) and encoded by the bare text tower.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image

from spectralclip.prompts.prompt_templates import SENTINEL2_FRAME
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES
from spectralclip.serve.engine import SpectralCLIPEngine

# RGB preview channels in the canonical 12-band order: B04 (red), B03, B02.
_RGB_12BAND = (3, 2, 1)


def make_rgb_preview(patch12: torch.Tensor, size: int = 160) -> Image.Image:
    """12-band raw-DN patch -> true-colour PIL image with the fixed stretch of every report figure (DN / 3000).

    A fixed stretch keeps patches comparable: a per-patch percentile stretch turned open sea purple and amplified
    cloud and speckle into noise.
    """
    rgb = np.clip(patch12[list(_RGB_12BAND)].float().numpy() / 3000.0, 0, 1)
    img = (rgb.transpose(1, 2, 0) * 255).astype(np.uint8)
    return Image.fromarray(img).resize((size, size), Image.BILINEAR)


def calibrate_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Per-class decision threshold maximising F1 on (scores, labels)."""
    thresholds: dict[str, float] = {}
    cand = np.linspace(0.02, 0.98, 97)  # sigmoid probabilities of rare classes sit well below 0.3
    for j, name in enumerate(REBEN_CLASS_NAMES):
        y = labels[:, j].astype(bool)
        s = scores[:, j]
        if y.sum() == 0:
            thresholds[name] = 0.5
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in cand:
            pred = s >= t
            tp = int((pred & y).sum())
            fp = int((pred & ~y).sum())
            fn = int((~pred & y).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        thresholds[name] = best_t
    return thresholds


def build_index(
    engine: SpectralCLIPEngine,
    samples: Iterable[dict],
    out_dir: str | Path,
    limit: int = 2000,
    batch_size: int = 64,
    preview_size: int = 160,
    title: str = "",
    description: str = "",
    label_source: str = "",
) -> Path:
    """Build an archive index from an iterable of samples.

    Each sample is a dict with ``s2`` (12, H, W) raw DN, ``s1`` (2, H, W) dB, the reference labels as either
    ``label`` (19-vector, reBEN) or ``label_names`` (list of names), and optionally ``info`` (JSON-able metadata
    shown with each hit: date, platform, place, lon, lat, ids).
    """
    out_dir = Path(out_dir)
    (out_dir / "previews").mkdir(parents=True, exist_ok=True)
    embeds: list[np.ndarray] = []
    items: list[dict] = []
    buf: list[tuple[torch.Tensor, torch.Tensor]] = []

    def flush():
        if not buf:
            return
        s2, s1 = torch.stack([b[0] for b in buf]), torch.stack([b[1] for b in buf])
        embeds.append(engine.image_embed(s2, s1).numpy())
        for it, pr in zip(items[len(items) - len(buf):], engine.classify(s2, s1)):
            it["pred"] = pr.labels
        buf.clear()

    for s in samples:
        if len(items) >= limit:
            break
        img12 = s["s2"].float()
        make_rgb_preview(img12, preview_size).save(out_dir / "previews" / f"{len(items)}.png")
        names = s.get("label_names")
        if names is None:
            names = [REBEN_CLASS_NAMES[j] for j, v in enumerate(s["label"].tolist()) if v > 0]
        items.append({**s.get("info", {}), "labels": list(names)})
        buf.append((img12, s["s1"].float()))
        if len(buf) >= batch_size:
            flush()
    flush()

    emb = np.concatenate(embeds, axis=0).astype(np.float32)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps({
        "n": len(items), "ckpt": engine.ckpt_path, "embed_dim": int(emb.shape[1]),
        "class_names": list(engine.class_names), "preview_size": preview_size,
        "title": title, "description": description, "label_source": label_source,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


@dataclass
class SearchHit:
    rank: int
    patch_id: int              # position in the archive (preview file name)
    score: float               # cosine between the image and the framed query
    preview: str               # path to the RGB preview PNG
    gt_labels: list[str]       # reference labels (reBEN, or WorldCover groups for the Vietnam archive)
    pred_labels: list[str] = field(default_factory=list)  # the model's multi-label prediction
    info: dict = field(default_factory=dict)              # date, platform, place, lon, lat, ids


class ArchiveIndex:
    def __init__(self, index_dir: str | Path) -> None:
        self.dir = Path(index_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.embeddings = np.load(self.dir / "embeddings.npy")          # (N, D)
        if (self.dir / "items.json").exists():
            self.items = json.loads((self.dir / "items.json").read_text(encoding="utf-8"))
        else:  # index built before items.json: reference labels only
            labels = np.load(self.dir / "labels.npy")
            names = self.meta["class_names"]
            self.items = [{"labels": [names[j] for j, v in enumerate(row) if v > 0]} for row in labels]

    def preview_path(self, patch_id: int) -> str:
        return str(self.dir / "previews" / f"{patch_id}.png")

    def gt_labels(self, patch_id: int) -> list[str]:
        return self.items[patch_id]["labels"]

    @staticmethod
    def query_text(query: str) -> str:
        return f"{SENTINEL2_FRAME.format(class_name=query.strip())}."

    def search(self, engine: SpectralCLIPEngine, query: str, topk: int = 12) -> list[SearchHit]:
        q = engine.text_embed([self.query_text(query)]).numpy()[0]     # (D,)
        sims = self.embeddings @ q                                      # (N,)
        order = np.argsort(-sims)[:topk]
        hits = []
        for r, i in enumerate(order):
            it = self.items[int(i)]
            info = {k: v for k, v in it.items() if k not in ("labels", "pred")}
            hits.append(SearchHit(rank=r, patch_id=int(i), score=float(sims[i]), preview=self.preview_path(int(i)),
                                  gt_labels=it["labels"], pred_labels=it.get("pred", []), info=info))
        return hits
