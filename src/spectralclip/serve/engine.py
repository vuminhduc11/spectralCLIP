"""SpectralCLIPEngine -- the reusable inference core of the product (thesis 2.10).

Wraps a trained Sentinel-1 + Sentinel-2 fusion checkpoint (block-B / block-C cell
of configs/experiment/block_b.yaml, default: the final model C1_ft) and exposes:

  * ``classify`` -- per-class probabilities and thresholded multi-label
    predictions for a batch of co-registered patches. Sentinel-2 may be ``None``
    (no usable optical image): the model then runs on radar alone through its
    learned absence vector (2.5.5) -- the all-weather mapping mode.
  * ``image_embed`` / ``text_embed`` -- shared-space embeddings for
    open-vocabulary text -> image search over a patch archive.
  * ``band_importance`` -- per-band sensitivity of one patch, for QA.

Probabilities are sigmoid(s * cos(h, t_k)) with the temperature s learned by the
training loss, i.e. exactly the quantity the classifier was trained on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import Tensor

from spectralclip.data.transforms import NormalizeS1
from spectralclip.models.fusion import MultiSourceEncoder, build_radar
from spectralclip.models.msclip_loader import MSCLIP_10BAND_INDICES, MSCLIP_10BAND_MEAN, load_msclip
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets
from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

ROOT = Path(__file__).resolve().parents[3]
BLOCK_B = ROOT / "configs" / "experiment" / "block_b.yaml"
BLOCK_A = ROOT / "configs" / "experiment" / "block_a.yaml"
MM = ROOT / "configs" / "data" / "bigearthnet_v2_mm.yaml"
DEFAULT_CKPT = ROOT / "paper" / "tables" / "block_c" / "C1_ft.ckpt.pt"

# The 10-band MS-CLIP order, for labelling band-importance output.
BAND_NAMES_10: tuple[str, ...] = (
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
)


@dataclass
class Prediction:
    """One patch's result."""

    scores: dict[str, float]          # class name -> probability in [0, 1]
    labels: list[str]                 # predicted (thresholded) class names
    c_hat: float = 0.0                # estimated optical cloud cover (1.0 when S2 absent)
    mode: str = "S1+S2"               # "S1+S2" or "S1 only"
    extra: dict = field(default_factory=dict)


class SpectralCLIPEngine:
    def __init__(
        self,
        ckpt_path: str | Path = DEFAULT_CKPT,
        cell: str = "C1_ft",
        device: str | torch.device | None = None,
        default_threshold: float = 0.5,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.class_names = list(REBEN_CLASS_NAMES)
        self.default_threshold = default_threshold
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        cfg = OmegaConf.to_container(OmegaConf.load(BLOCK_B), resolve=True)
        acfg = OmegaConf.to_container(OmegaConf.load(BLOCK_A), resolve=True)
        mc, c = cfg["model"], cfg["cells"][cell]
        if c["mode"] not in {"late", "mid", "s2_only", "s1_only"}:
            raise ValueError(f"cell {cell!r} (mode {c['mode']}) is not servable")
        a6 = acfg["cells"][cfg["text_from_block_a"]]
        s1 = OmegaConf.load(MM).cfg
        self.norm = NormalizeS1(mean=tuple(s1.s1_mean), std=tuple(s1.s1_std), clip=tuple(tuple(x) for x in s1.s1_clip))

        self._bundle = load_msclip(channels=10, device=self.device)
        radar = build_radar(c["radar"], self._bundle.model.visual, self.device) if "radar" in c else None
        self.encoder = MultiSourceEncoder(
            c["mode"], self._bundle.model.visual, self._bundle.image_preprocess, radar,
            gate_bias=mc["gate_bias"], cloud_threshold_dn=mc["cloud_threshold_dn"], mid_block=mc["mid_block"],
            s2_trainable=c.get("s2_trainable", False)).to(self.device)
        learner = SpectralPromptLearner(
            self._bundle.model, self._bundle.tokenizer, prompt_sets(a6["prompt_family"]),
            SpectralPromptConfig(num_ctx=acfg["prompt"]["num_ctx"], ctx_init_phrase=acfg["prompt"]["ctx_init_phrase"],
                                 freeze_backbone=True)).to(self.device)

        blob = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        missing = self.encoder.load_state_dict(blob["encoder"], strict=False).missing_keys
        if any(not k.startswith("s2.") for k in missing) or (c.get("s2_trainable") and missing):
            raise RuntimeError(f"Checkpoint does not match cell {cell!r}: missing {missing[:5]}")
        learner.ctx.data.copy_(blob["ctx"].to(self.device))
        self.scale = float(torch.exp(blob["loss"]["log_inv_tau"]).mean())  # learned 1/τ (shared scalar for A6)
        self.encoder.eval()
        with torch.no_grad():
            self._class_text = F.normalize(learner().float(), dim=-1)    # (19, D), fixed at inference

        self.thresholds: dict[str, float] = {k: default_threshold for k in self.class_names}
        thr = ckpt_path.with_name(ckpt_path.name.replace(".ckpt.pt", ".thresholds.json"))
        if thr.exists():  # per-class F1-optimal thresholds calibrated on validation (scripts/calibrate_thresholds.py)
            self.thresholds.update(json.loads(thr.read_text(encoding="utf-8"))["thresholds"])
        self.ckpt_path, self.cell = str(ckpt_path), cell

    def set_thresholds(self, thresholds: dict[str, float]) -> None:
        self.thresholds.update(thresholds)

    def load_head(self, path: str | Path) -> None:
        """Swap the 19 reBEN classes for an adapted label set (scripts/adapt_worldcover.py --export).

        The Vietnam head maps onto the 8 ESA WorldCover groups with Vietnamese names; image towers are unchanged,
        so classify / map output those groups while text search (``text_embed``) keeps working.
        """
        h = torch.load(path, map_location=self.device, weights_only=False)
        if h.get("adapter") is not None:
            raise NotImplementedError("image-side adapters (D5) are not served; H38 rejected them")
        self.class_names = list(h["names_vi"])
        self._class_text = F.normalize(h["text"].to(self.device).float(), dim=-1)
        self.scale = float(h["scale"])
        self.thresholds = {vi: h["thresholds"][n] for vi, n in zip(h["names_vi"], h["names"])}
        self.head = str(path)

    # ----------------------------------------------------------- core scoring

    @torch.no_grad()
    def _embed(self, s2: Tensor | None, s1: Tensor) -> tuple[Tensor, Tensor]:
        """s2 (B, 12, H, W) raw L2A DN or None; s1 (B, 2, H, W) sigma0 dB (VV, VH) -> (embedding, c_hat)."""
        if s1.dim() == 3:
            s1 = s1.unsqueeze(0)
        s1 = s1.to(self.device).float()
        if s2 is not None:
            s2 = (s2.unsqueeze(0) if s2.dim() == 3 else s2).to(self.device).float()
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            emb, aux = self.encoder(s2, self.norm(s1), s1)
        c_hat = aux.get("c_hat", torch.ones(len(s1)) if s2 is None else torch.zeros(len(s1)))
        return emb.float(), c_hat.float().cpu()

    def classify_scores(self, s2: Tensor | None, s1: Tensor) -> Tensor:
        """(B, 19) probabilities sigmoid(s * cos)."""
        emb, _ = self._embed(s2, s1)
        return torch.sigmoid(self.scale * emb @ self._class_text.T).cpu()

    def classify(self, s2: Tensor | None, s1: Tensor, threshold: float | None = None) -> list[Prediction]:
        emb, c_hat = self._embed(s2, s1)
        probs = torch.sigmoid(self.scale * emb @ self._class_text.T).cpu()
        emb = emb.cpu()
        out: list[Prediction] = []
        for row, ch, e in zip(probs, c_hat, emb):
            sc = {c: float(row[i]) for i, c in enumerate(self.class_names)}
            labels = [c for i, c in enumerate(self.class_names)
                      if float(row[i]) >= (threshold if threshold is not None else self.thresholds[c])]
            if not labels:  # always surface the single best class
                labels = [self.class_names[int(row.argmax())]]
            out.append(Prediction(scores=sc, labels=labels, c_hat=float(ch), mode="S1 only" if s2 is None else "S1+S2",
                                  extra={"emb": e}))  # fused image embedding: zero-shot text queries on a mapped scene
        return out

    # --------------------------------------------------------- embeddings

    def image_embed(self, s2: Tensor | None, s1: Tensor) -> Tensor:
        """Fused image embeddings (B, D), L2-normalised, for retrieval."""
        return self._embed(s2, s1)[0].cpu()

    @torch.no_grad()
    def text_embed(self, queries: Sequence[str]) -> Tensor:
        """Open-vocabulary text embeddings (Q, D) from the bare text tower (not limited to the 19 classes)."""
        tokens = self._bundle.tokenizer(list(queries)).to(self.device)
        return F.normalize(self._bundle.model.encode_text(tokens).float(), dim=-1).cpu()

    # --------------------------------------------------------- explainability

    def band_importance(self, s2: Tensor, s1: Tensor) -> dict[str, float]:
        """Mean absolute change of the class probabilities when each of the 10 optical bands is set to its
        MS-CLIP mean (i.e. carries no information) -- one patch."""
        s2 = s2.unsqueeze(0) if s2.dim() == 3 else s2
        base = self.classify_scores(s2, s1)[0]
        out: dict[str, float] = {}
        for idx, mean, name in zip(MSCLIP_10BAND_INDICES, MSCLIP_10BAND_MEAN, BAND_NAMES_10):
            x = s2.clone().float()
            x[:, idx] = mean
            out[name] = float((self.classify_scores(x, s1)[0] - base).abs().mean())
        return out
