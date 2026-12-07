"""Train and evaluate one block-B cell (Sentinel-1 + Sentinel-2 fusion), thesis 2.5–2.7, 3.5–3.8.

Cells: configs/experiment/block_b.yaml; text side and loss are block-A cell A6.
Training: fixed 10 % train subset from the packed arrays, optional cloud
augmentation (2.6.4), modality dropout (2.6.1) and L_align (2.6.2). Model of the
last epoch is evaluated on the full validation split under: clean, simulated
clouds c in {0.25, 0.5, 0.75, 1.0} x {cloud_like, missing}, Sentinel-2 absent,
and the validation part of reBEN's real cloud/shadow set.

For s2_only / s1_only / late the frozen optical embeddings and c_hat under every
condition come from the caches written by scripts/cache_image_embeddings.py and
scripts/cache_cloud_estimate.py (the optical tower is frozen, so they are exactly
what a live pass would compute); the radar tower runs once (clouds do not touch S1).
early / mid mix tokens and are evaluated live.

Writes paper/tables/block_b/<cell>_s<seed>.scores.pt (clean) and
paper/tables/block_b/shift/<cell>_<condition>_s<seed>.scores.pt, plus <cell>.summary.json.

    python scripts/train_block_b.py --cell B3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
from spectralclip.data.cloud_sim import CloudOcclusion, RandomCloudAugment
from spectralclip.data.transforms import NormalizeS1
from spectralclip.eval.metrics import bucketed_map, head_tail_split, mean_average_precision
from spectralclip.models.fusion import MultiSourceEncoder, RadarTowerA, RadarTowerB, build_radar
from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import prompt_sets

from train_block_a import CONFIG as BLOCK_A, build_loss
from zeroshot_eval import multi_hot

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "experiment" / "block_b.yaml"
MM = ROOT / "configs" / "data" / "bigearthnet_v2_mm.yaml"


def s1_normalizer() -> NormalizeS1:
    c = OmegaConf.load(MM).cfg
    return NormalizeS1(mean=tuple(c.s1_mean), std=tuple(c.s1_std), clip=tuple(tuple(x) for x in c.s1_clip))


def text_params(learner) -> list:
    """The text Transformer of the shared CLIP (block F, cell F1); the image tower and logit scale excluded."""
    return [q for n, q in learner.clip.named_parameters() if not n.startswith("visual") and n != "logit_scale"]


def param_groups(enc: MultiSourceEncoder, learner, loss_fn, lr: dict, wd: float, text: bool = False) -> list[dict]:
    groups = [{"params": [learner.ctx], "lr": lr["ctx"], "weight_decay": wd}]
    if text:
        groups.append({"params": text_params(learner), "lr": lr["text"], "weight_decay": wd})
    # block F: a separate (higher) learning rate for the patch embedding of a tower
    embed = {}
    if "radar_embed" in lr and isinstance(enc.radar, RadarTowerA):
        embed[id(enc.radar.vit.conv1.weight)] = lr["radar_embed"]
    if "s2_embed" in lr and enc.s2_trainable is True:
        embed[id(enc.s2.conv1.weight)] = lr["s2_embed"]
    named = {id(q): q for q in enc.parameters()}
    for pid, rate in embed.items():
        groups.append({"params": [named[pid]], "lr": rate, "weight_decay": wd})
    loss_p = [p for p in loss_fn.parameters() if p.requires_grad]
    if loss_p:
        groups.append({"params": loss_p, "lr": lr["loss"], "weight_decay": 0.0})
    radar_vit = set()
    if isinstance(enc.radar, RadarTowerA):
        radar_vit = {id(p) for p in enc.radar.vit.parameters()}
        groups.append({"params": [q for q in enc.radar.vit.parameters() if id(q) not in embed], "lr": lr["radar_a"], "weight_decay": wd})
    if enc.s2_trainable == "conv1":  # Stage-2 of the optical reference (R2): only the 10-band patch embedding
        groups.append({"params": [enc.s2.conv1.weight], "lr": lr["early_conv1"], "weight_decay": wd})
    elif enc.s2_trainable:
        groups.append({"params": [q for q in enc.s2.parameters() if id(q) not in embed], "lr": lr["radar_a"], "weight_decay": wd})
    if enc.mode == "early":
        groups.append({"params": [enc.vit.conv1.weight], "lr": lr["early_conv1"], "weight_decay": wd})
    fusion = [p for n, p in enc.named_parameters()
              if p.requires_grad and id(p) not in radar_vit and not n.startswith(("vit.", "s2."))]
    if fusion:
        groups.append({"params": fusion, "lr": lr["fusion"], "weight_decay": wd})
    return groups


@torch.no_grad()
def radar_embeddings(enc, loader, norm, device) -> torch.Tensor:
    out = []
    for b in loader:
        s1 = b["s1"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = enc.radar(s1 if isinstance(enc.radar, RadarTowerB) else norm(s1))
        out.append(F.normalize(h.float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def live_embeddings(enc, loader, norm, device, absent: bool = False) -> torch.Tensor:
    out = []
    for b in loader:
        s1 = b["s1"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, _ = enc(None if absent else b["s2"].to(device), norm(s1), s1)
        out.append(e.float().cpu())
    return torch.cat(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cell", required=True)
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--out", type=Path, default=ROOT / "paper" / "tables" / "block_b")
    p.add_argument("--max-steps", type=int, default=0, help="smoke test: stop training early")
    p.add_argument("--eval-limit", type=int, default=0, help="smoke test: score only the first N val rows")
    p.add_argument("--seed", type=int, default=None, help="block G4: override train.seed (use a separate --out)")
    args = p.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    acfg = OmegaConf.to_container(OmegaConf.load(BLOCK_A), resolve=True)
    tr, mc, cell = cfg["train"], cfg["model"], cfg["cells"][args.cell]
    if args.seed is not None:
        tr["seed"] = args.seed
    a6 = acfg["cells"][cfg["text_from_block_a"]]
    loss_spec = {**acfg["loss_defaults"], **a6["loss"]}
    torch.manual_seed(tr["seed"])
    np.random.seed(tr["seed"])
    device = torch.device("cuda")
    packed = args.data_dir / "bigearthnet_v2_packed"
    emb_dir = args.data_dir / "embeddings"
    norm = s1_normalizer()

    # ---- data (fixed 10 % subset, same draw for every cell; block-C cells override fraction / eval_set)
    train_full = PackedReBENDataset(packed, "train", RandomCloudAugment() if cell.get("cloud_aug") else None)
    k = int(round(cell.get("fraction", tr["fraction"]) * len(train_full)))
    idx = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(tr["subset_seed"]))[:k].tolist()
    train = train_full.subsample(idx)
    loader = DataLoader(train, batch_size=tr["batch_size"], shuffle=True, drop_last=True,
                        num_workers=tr["num_workers"], persistent_workers=True,
                        generator=torch.Generator().manual_seed(tr["seed"]))
    y_full = multi_hot(packed / "train_index.parquet")
    freqs_sub = y_full[idx].sum(0)
    split = head_tail_split(y_full.sum(0), 0.2, 0.2)

    # ---- model
    from spectralclip.models.msclip_loader import load_msclip

    bundle = load_msclip(channels=10, device=device)
    radar = build_radar(cell["radar"], bundle.model.visual, device) if "radar" in cell else None
    enc = MultiSourceEncoder(cell["mode"], bundle.model.visual, bundle.image_preprocess, radar,
                             gate_bias=mc["gate_bias"], cloud_threshold_dn=mc["cloud_threshold_dn"],
                             mid_block=mc["mid_block"], s2_trainable=cell.get("s2_trainable", False)).to(device)
    learner = SpectralPromptLearner(
        bundle.model, bundle.tokenizer, prompt_sets(cell.get("prompt_family", a6["prompt_family"])),  # H36 overrides
        SpectralPromptConfig(num_ctx=acfg["prompt"]["num_ctx"], ctx_init_phrase=acfg["prompt"]["ctx_init_phrase"],
                             freeze_backbone=True)).to(device)
    loss_fn = build_loss(loss_spec, freqs_sub, k).to(device)
    if cell.get("init_from"):  # block G3: stage 2 starts from a trained stage-1 checkpoint (radar, gate, ctx, loss)
        init = torch.load(ROOT / cell["init_from"], map_location=device)
        enc.load_state_dict(init["encoder"], strict=False)
        learner.ctx.data.copy_(init["ctx"].to(device))
        loss_fn.load_state_dict(init["loss"])
    if cell.get("grad_checkpointing"):  # same maths, less activation memory (two trainable ViTs)
        for vit in (enc.s2, getattr(enc.radar, "vit", None)):
            if vit is not None:
                vit.set_grad_checkpointing(True)
    if enc.s2_trainable:  # the prompt learner just froze all of CLIP, optical tower included
        for q in enc.s2.parameters():
            q.requires_grad_(enc.s2_trainable is True)
        enc.s2.conv1.weight.requires_grad_(True)
    epochs = cell.get("epochs", tr["epochs"])           # block-E cells override (long training)
    lr = {**tr["lr"], **cell.get("lr", {})}
    select_every = cell.get("select_every")             # block E: pick the epoch by clean validation macro mAP
    text_trainable = bool(cell.get("text_trainable"))
    if text_trainable:
        for q in text_params(learner):
            q.requires_grad_(True)
    opt = torch.optim.AdamW(param_groups(enc, learner, loss_fn, lr, tr["weight_decay"], text_trainable),
                            betas=tuple(tr["betas"]))
    total = len(loader) * epochs if not args.max_steps else args.max_steps
    warm = tr["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    p_drop, lam = cell.get("dropout_p", 0.0), cell.get("align_lambda", 0.0)

    def state():
        return {"encoder": {k_: v.detach().cpu().clone() for k_, v in enc.state_dict().items()
                            if enc.s2_trainable or not k_.startswith("s2.")},
                "ctx": learner.ctx.detach().cpu().clone(), "loss": {k_: v.detach().cpu().clone() for k_, v in loss_fn.state_dict().items()},
                **({"text": {n: q.detach().cpu().clone() for n, q in learner.clip.named_parameters()
                             if not n.startswith("visual") and n != "logit_scale"}} if text_trainable else {})}

    sel_rows = list(range(args.eval_limit)) if args.eval_limit else None
    y_sel = multi_hot(packed / "val_index.parquet")[:args.eval_limit or None]

    def val_macro() -> tuple[float, float | None]:
        """Clean validation macro mAP (selects the epoch) and, for fusion models, the optical-absent one (monitored)."""
        enc.eval()
        ds = PackedReBENDataset(packed, "val")
        ds = ds.subsample(sel_rows) if sel_rows else ds
        dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=tr["num_workers"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = learner().float()
        score = lambda e: mean_average_precision((e.to(device) @ t.T).float().cpu(), y_sel.long()).macro
        clean = score(live_embeddings(enc, dl, norm, device))
        absent = score(live_embeddings(enc, dl, norm, device, absent=True)) if cell["mode"] in ("late", "mid") else None
        enc.train()
        return clean, absent

    # ---- train
    t0, step, log, best = time.time(), 0, [], (-1.0, 0)
    enc.train()
    for epoch in range(epochs):
        run = {"loss": 0.0, "align": 0.0, "alpha": 0.0, "n": 0}
        for b in loader:
            s2, s1 = b["s2"].to(device, non_blocking=True), b["s1"].to(device, non_blocking=True)
            y = b["label"].to(device).float()
            drop = (torch.rand(len(y), device=device) < p_drop) if p_drop > 0 else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, aux = enc(s2, norm(s1), s1, drop)
                text = learner()
            loss = loss_fn(emb.float(), text.float(), y)
            if lam > 0:
                clean = (b["cloud_cover"].to(device) == 0) if "cloud_cover" in b else torch.ones_like(y[:, 0], dtype=bool)
                if drop is not None:
                    clean &= ~drop
                if clean.any():
                    align = (1 - F.cosine_similarity(aux["h_s1"][clean], aux["h_s2"][clean].detach(), dim=-1)).mean()
                    loss = loss + lam * align
                    run["align"] += float(align)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run["loss"] += float(loss)
            run["alpha"] += float(aux["alpha"].mean()) if "alpha" in aux else 0.0
            run["n"] += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        log.append({"epoch": epoch + 1, **{k_: v / max(run["n"], 1) for k_, v in run.items() if k_ != "n"},
                    "seconds": round(time.time() - t0, 1)})
        stopping = bool(args.max_steps and step >= args.max_steps)
        if select_every and ((epoch + 1) % select_every == 0 or epoch + 1 == epochs or stopping):
            log[-1]["val_clean_macro"], log[-1]["val_absent_macro"] = val_macro()
            if log[-1]["val_clean_macro"] > best[0]:   # ties keep the earlier epoch
                best = (log[-1]["val_clean_macro"], epoch + 1)
                args.out.mkdir(parents=True, exist_ok=True)
                torch.save({**state(), "epoch": epoch + 1}, args.out / f"{args.cell}.best.ckpt.pt")
        print(log[-1], flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    if select_every:  # evaluate the epoch chosen on validation, not the last one
        bs = torch.load(args.out / f"{args.cell}.best.ckpt.pt", map_location=device)
        enc.load_state_dict(bs["encoder"], strict=False)
        learner.ctx.data.copy_(bs["ctx"].to(device))
        loss_fn.load_state_dict(bs["loss"])
        if "text" in bs:
            learner.clip.load_state_dict(bs["text"], strict=False)
        print(f"selected epoch {bs['epoch']} (val clean macro {best[0]:.4f})", flush=True)
    # Save before evaluating so an evaluation error never costs the training run.
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({**state(), "train_log": log}, args.out / f"{args.cell}.ckpt.pt")

    # ---- evaluate
    enc.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        text = learner().float()
    ev_set = cell.get("eval_set", "val")  # "test" only for the final block-C models
    y_val = multi_hot(packed / f"{ev_set}_index.parquet")
    cl_index = pd.read_parquet(packed / "cloudy_index.parquet", columns=["split"])
    keep = (cl_index["split"] == ("test" if ev_set == "test" else cfg["eval"]["real_clouds_split"])).to_numpy()
    y_real = multi_hot(packed / "cloudy_index.parquet")[torch.from_numpy(keep)]
    lim = args.eval_limit or None
    ev = cfg["eval"]
    conds = [("c0", 0.0, None)] + [(f"c{c:.2f}_{v}", c, v) for v in ev["variants"] for c in ev["levels"]]

    def loader_for(name: str, transform=None, rows=None):
        ds = PackedReBENDataset(packed, name, transform)
        if rows is not None:
            ds = ds.subsample(rows)
        return DataLoader(ds, batch_size=256, shuffle=False, num_workers=tr["num_workers"])

    val_rows = list(range(lim)) if lim else None
    real_rows = np.flatnonzero(keep).tolist()
    results: dict[str, torch.Tensor] = {}
    if cell["mode"] in {"s2_only", "s1_only", "late"} and not enc.s2_trainable and ev_set == "val":
        h1 = h1_real = None
        if cell["mode"] != "s2_only":
            h1 = radar_embeddings(enc, loader_for("val", rows=val_rows), norm, device)
            h1_real = radar_embeddings(enc, loader_for("cloudy", rows=real_rows), norm, device)

        def combine(h2, c_hat, h1_):
            if cell["mode"] == "s2_only":
                return h2
            if cell["mode"] == "s1_only":
                return h1_
            h2g, h1g, cg = h2.to(device), h1_.to(device), c_hat.to(device)
            with torch.no_grad():
                a = enc.gate(h2g, h1g, cg)
            return F.normalize(a * h2g + (1 - a) * h1g, dim=-1).cpu()

        for name, c, v in conds:
            stem = "val_full" + (f"_c{c:.2f}_{v}" if c > 0 else "")
            h2 = torch.from_numpy(np.load(emb_dir / f"msclip10_{stem}.npy"))[:lim]
            c_hat = torch.from_numpy(np.load(emb_dir / f"chat_{stem}.npy"))[:lim]
            results[name] = combine(h2, c_hat, h1)
        if cell["mode"] == "late" and ev["absent_s2"]:
            n = len(h1)
            results["absent"] = combine(enc.absent.detach().cpu().expand(n, -1), torch.ones(n), h1)
        h2r = torch.from_numpy(np.load(emb_dir / "msclip10_cloudy_full.npy")[keep])
        cr = torch.from_numpy(np.load(emb_dir / "chat_cloudy_full.npy")[keep])
        results["realcloud"] = combine(h2r, cr, h1_real)
    else:  # early / mid / fine-tuned optical tower / test set: caches do not apply, evaluate live
        for name, c, v in conds:
            results[name] = live_embeddings(enc, loader_for(ev_set, CloudOcclusion(c, v) if c > 0 else None, val_rows),
                                            norm, device)
        if cell["mode"] in ("mid", "late") and ev["absent_s2"]:
            results["absent"] = live_embeddings(enc, loader_for(ev_set, rows=val_rows), norm, device, absent=True)
        results["realcloud"] = live_embeddings(enc, loader_for("cloudy", rows=real_rows), norm, device)

    out_shift = args.out / "shift"
    out_shift.mkdir(parents=True, exist_ok=True)
    split_d = {"head": list(split.head), "medium": list(split.medium), "tail": list(split.tail)}
    summary = {"cell": args.cell, "config": cell, "loss": loss_spec, "train_log": log,
               **({"selected_epoch": best[1], "selected_val_clean_macro": best[0]} if select_every else {}),
               "train_subset": k, "train_seconds": round(time.time() - t0, 1), "conditions": {}}
    for name, e in results.items():
        targets = y_real if name == "realcloud" else y_val[:lim] if lim else y_val
        scores = (e.to(device) @ text.T).float().cpu()
        res = mean_average_precision(scores, targets.long())
        summary["conditions"][name] = {"n": len(targets), "mAP_macro": res.macro, "mAP_micro": res.micro,
                                       **{f"{k_}_mAP": v for k_, v in bucketed_map(res.per_class, split).items()}}
        path = (args.out / f"{args.cell}_s{tr['seed']}.scores.pt") if name == "c0" else \
            (out_shift / f"{args.cell}_{name}_s{tr['seed']}.scores.pt")
        torch.save({"tag": f"{args.cell}_{name}", "scores": scores, "targets": targets, "split": split_d}, path)
        print(name, json.dumps({k_: round(v, 4) if isinstance(v, float) else v
                                for k_, v in summary["conditions"][name].items()}), flush=True)
    (args.out / f"{args.cell}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
