"""Block D, cells D2 and D3: re-learn the text side for the 8 WorldCover groups, leave-one-region-out (thesis 3.14).

Pre-registered in docs/plan/gia-thuyet-va-thi-nghiem.md ("Khối D"). Image towers stay as trained (C1_ft fusion,
R1_ft optical-only); only the per-group context (4 tokens x 8 groups) and the loss temperature are learned, with
the A6 loss, on the tiles (both dates) of two regions; thresholds are calibrated (per-group F1) on those training
tiles; the third region is held out. D3 = D2 with the test-time radar alignment of D1 (fusion only).

Group text = "A Sentinel-2 image of {group}: {sentence}." over the approved mechanism sentences of every member
reBEN class (prompts.prompt_templates.MECHANISM_DESCRIPTIONS), averaged per eq. (1.75).

Writes paper/tables/block_d/d2_d3.json.

Block H, cell D4 (H37): same as D2 (C1_ft) but the group text is the approved Vietnamese-landscape description of
each group (prompts.prompt_templates.VIETNAM_GROUP_DESCRIPTIONS); D2 is re-run in the same pass for the paired test.
Writes paper/tables/block_d/d4.json.

  python scripts/adapt_worldcover.py          # D2, D3 (H25)
  python scripts/adapt_worldcover.py --h37    # D2 vs D4 (H37)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from spectralclip.models.spectral_text_encoder import SpectralPromptConfig, SpectralPromptLearner
from spectralclip.prompts.prompt_templates import MECHANISM_DESCRIPTIONS, SENTINEL2_FRAME, VIETNAM_GROUP_DESCRIPTIONS
from spectralclip.serve.engine import MM, ROOT, SpectralCLIPEngine
from spectralclip.serve.geotiff import iter_tiles, read_s1, read_scene
from spectralclip.serve.index import calibrate_thresholds

from eval_worldcover import GROUPS, REGIONS, T, block_bootstrap, f1, truth
from train_block_a import CONFIG as BLOCK_A, build_loss

NAMES = list(GROUPS)
NAMES_VI = {"built-up": "Xây dựng", "cropland": "Canh tác", "grassland": "Đồng cỏ", "tree": "Cây gỗ (rừng, cây lâu năm)",
            "shrubland": "Cây bụi", "bare": "Đất trống", "water": "Mặt nước", "wetland": "Đất ngập nước, rừng ngập mặn"}
EPOCHS, BATCH, SEED = 30, 64, 0


@torch.no_grad()
def embed_scene(eng, d: Path, offset):
    """(row, col) keys and fused (or optical-only) embeddings of every tile with enough radar."""
    s2, tf, crs = read_scene(d / "s2.tif")
    s1, _, _ = read_s1(d / "s1.tif", tf, crs, s2.shape[1:])
    if offset is not None:
        s1 = s1 + np.asarray(offset, np.float32)[:, None, None]
    tiles = list(iter_tiles(np.concatenate([s2, s1]), tf, crs, tile=T))
    keys, embs = [], []
    for i in range(0, len(tiles), 64):
        chunk = tiles[i:i + 64]
        x = torch.stack([c[0].float() for c in chunk])
        s1t = x[:, -2:]
        ok = torch.isfinite(s1t).float().mean((1, 2, 3)) >= 0.5
        s1t = torch.where(torch.isfinite(s1t), s1t, torch.nan_to_num(torch.nanmean(s1t, (2, 3), keepdim=True), nan=-20.0))
        idx = ok.nonzero().flatten()
        if len(idx):
            embs.append(eng.image_embed(x[idx, :12], s1t[idx]))
            keys += [(chunk[j][3], chunk[j][2]) for j in idx.tolist()]  # iter_tiles yields (patch, ring, col0, row0)
    return keys, torch.cat(embs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--h37", action="store_true", help="block H: D2 vs D4 (Vietnamese group descriptions)")
    p.add_argument("--h38", action="store_true", help="block H: D2 vs D5 (image-side residual adapter), k-shot curve")
    p.add_argument("--export", action="store_true",
                   help="product: train D2 (C1_ft) on the tiles of all 3 regions and save the Vietnam head")
    a = p.parse_args()
    h37, h38, export = a.h37, a.h38, a.export
    torch.manual_seed(SEED)
    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    acfg = OmegaConf.to_container(OmegaConf.load(BLOCK_A), resolve=True)
    loss_spec = {**acfg["loss_defaults"], **acfg["cells"]["A6"]["loss"]}
    reben_mean = np.asarray(OmegaConf.load(MM).cfg.s1_mean, np.float32)
    frame = SENTINEL2_FRAME.format
    prompts = {"D2": [[f"{frame(class_name=g)}: {s}." for c in GROUPS[g][1] for s in MECHANISM_DESCRIPTIONS[c]] for g in NAMES],
               "D4": [[f"{frame(class_name=g)}: {s}." for s in VIETNAM_GROUP_DESCRIPTIONS[g]] for g in NAMES]}
    prompts["D3"] = prompts["D5"] = prompts["D2"]  # D3, D5 change the radar input / image side, not the text
    # (cell name, model, radar alignment, image-side adapter, k tiles per dominant group or None = all, sampling seed)
    if export:  # one Vietnam head per servable model: fusion (C1_ft) and optical-only (R1_ft, maps without Sentinel-1)
        cells = [("D2", m, False, False, None, 0) for m in ("C1_ft", "R1_ft")]
    elif h38:
        cells = [("D2", m, False, False, None, 0) for m in ("C1_ft", "R1_ft")] + \
                [("D5", m, False, True, None, 0) for m in ("C1_ft", "R1_ft")] + \
                [(f"{c}_k{k}_s{s}", "C1_ft", False, c == "D5", k, s) for c in ("D2", "D5") for k in (1, 4, 16) for s in range(3)]
    elif h37:
        cells = [("D2", "C1_ft", False, False, None, 0), ("D4", "C1_ft", False, False, None, 0)]
    else:
        cells = [("D2", "C1_ft", False, False, None, 0), ("D2", "R1_ft", False, False, None, 0),
                 ("D3", "C1_ft", True, False, None, 0)]

    gt = {}  # (region, date, row, col) -> (multi-hot over groups, dominant group index, SCL cloud + shadow fraction)
    for reg in REGIONS:
        with rasterio.open(base / f"{reg}_clear" / "wc.tif") as src:
            wc = src.read(1)
        for date in ("clear", "cloudy"):
            with rasterio.open(base / f"{reg}_{date}" / "scl.tif") as src:
                scl = src.read(1)
            for r in range(0, wc.shape[0] - T + 1, T):
                for c in range(0, wc.shape[1] - T + 1, T):
                    t = truth(wc, r, c)
                    if t:
                        cloud = float(np.isin(scl[r:r + T, c:c + T], (3, 8, 9, 10)).mean())
                        gt[(reg, date, r, c)] = (torch.tensor([g in t[0] for g in NAMES], dtype=torch.float32),
                                                 NAMES.index(t[1]), cloud)

    rows = []  # (cell, model, held_out, date, row, col, f1, dom_agree, majority_f1, majority_dom, cloud)
    cache = {}  # (model, align) -> (engine, tile embeddings): embedded once, reused by every cell of that model
    for cell, model, align, adapter, kshot, kseed in cells:
        if (model, align) not in cache:
            for old in [c for c in cache if c[0] != model]:
                del cache[old]
            eng = SpectralCLIPEngine(ROOT / "paper" / "tables" / "block_c" / f"{model}.ckpt.pt", cell=model)
            data = {}
            for reg in REGIONS:
                for date in ("clear", "cloudy"):
                    d = base / f"{reg}_{date}"
                    offset = None
                    if align:
                        with rasterio.open(d / "s1.tif") as src:
                            offset = tuple(float(v) for v in reben_mean - np.nanmean(src.read(), axis=(1, 2)))
                    keys, emb = embed_scene(eng, d, offset)
                    for k, e in zip(keys, emb):
                        if (reg, date, *k) in gt:
                            data[(reg, date, *k)] = e
            cache[(model, align)] = (eng, data)
        eng, data = cache[(model, align)]
        dev = eng.device
        for held in (("none",) if export else REGIONS):  # export: train on every region, nothing held out
            tr = [k for k in data if k[0] != held]
            te = [k for k in data if k[0] == held]
            if kshot:  # k training tiles per dominant group (fewer if the group is rarer), drawn with seed kseed
                rng = np.random.default_rng(kseed)
                tr = [tr[i] for gi in range(len(NAMES))
                      for i in (lambda pool: rng.choice(pool, min(kshot, len(pool)), replace=False) if pool else [])(
                          [j for j, k in enumerate(tr) if gt[k][1] == gi])]
            x_tr = torch.stack([data[k] for k in tr]).to(dev)
            y_tr = torch.stack([gt[k][0] for k in tr]).to(dev)
            learner = SpectralPromptLearner(
                eng._bundle.model, eng._bundle.tokenizer, prompts[cell.split("_")[0]],
                SpectralPromptConfig(num_ctx=acfg["prompt"]["num_ctx"], ctx_init_phrase=acfg["prompt"]["ctx_init_phrase"],
                                     freeze_backbone=True)).to(dev)
            loss_fn = build_loss(loss_spec, y_tr.sum(0).clamp(min=1).cpu(), len(tr)).to(dev)
            # D5: residual image-side adapter x' = normalise(x + W x), W zero-initialised (identity at start)
            ada = torch.nn.Linear(x_tr.shape[1], x_tr.shape[1], bias=False).to(dev)
            torch.nn.init.zeros_(ada.weight)
            img = (lambda x: F.normalize(x + ada(x), dim=-1)) if adapter else (lambda x: x)
            groups = [{"params": [learner.ctx], "lr": acfg["train"]["ctx_lr"], "weight_decay": acfg["train"]["weight_decay"]},
                      {"params": [p for p in loss_fn.parameters() if p.requires_grad], "lr": acfg["train"]["loss_lr"], "weight_decay": 0.0}]
            if adapter:
                groups.append({"params": ada.parameters(), "lr": 1e-3, "weight_decay": acfg["train"]["weight_decay"]})
            opt = torch.optim.AdamW(groups, betas=tuple(acfg["train"]["betas"]))
            g = torch.Generator().manual_seed(SEED)
            for _ in range(EPOCHS):
                for idx in torch.randperm(len(tr), generator=g).split(BATCH):
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        text = learner()
                    loss = loss_fn(img(x_tr[idx].float()), F.normalize(text.float(), dim=-1), y_tr[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                text = F.normalize(learner().float(), dim=-1)
                scale = float(torch.exp(loss_fn.log_inv_tau).mean())
                p_tr = torch.sigmoid(scale * img(x_tr.float()) @ text.T).cpu().numpy()
                pad = ((0, 0), (0, 19 - len(NAMES)))  # calibrate_thresholds iterates over the 19 reBEN slots
                thr = np.array(list(calibrate_thresholds(np.pad(p_tr, pad), np.pad(y_tr.cpu().numpy(), pad)).values())[:len(NAMES)])
                if export:  # the Vietnam head of the product: fixed group text, temperature, per-group thresholds
                    dest = ROOT / "paper" / "tables" / "block_d"
                    dest.mkdir(parents=True, exist_ok=True)
                    torch.save({"names": NAMES, "names_vi": [NAMES_VI[n] for n in NAMES], "text": text.cpu(), "scale": scale,
                                "thresholds": {n: float(t) for n, t in zip(NAMES, thr)}, "model": model, "adapter": None,
                                "trained_on": f"{len(tr)} tiles, regions {', '.join(REGIONS)}, both dates"},
                               dest / f"vn_head_{model}.pt")
                    print("saved", dest / f"vn_head_{model}.pt", dict(zip(NAMES, np.round(thr, 3))), flush=True)
                    break
                x_te = torch.stack([data[k] for k in te]).to(dev)
                p_te = torch.sigmoid(scale * img(x_te.float()) @ text.T).cpu().numpy()
            doms = [gt[k][1] for k in te if k[1] == "clear"]
            majority = max(set(doms), key=doms.count)
            for k, p in zip(te, p_te):
                y, gdom, cloud = gt[k]
                pred = {NAMES[i] for i in np.flatnonzero(p >= thr)} or {NAMES[int(p.argmax())]}
                truth_set = {NAMES[i] for i in np.flatnonzero(y.numpy())}
                rows.append((cell, model, held, k[1], k[2], k[3], f1(pred, truth_set), int(p.argmax()) == gdom,
                             f1({NAMES[majority]}, truth_set), majority == gdom, cloud))
            print(cell, model, "held out", held, "done", flush=True)
        del eng

    if export:  # heads saved above; never fall through to (and overwrite) the evaluation summaries
        return
    out = {"summary": {}, "tests": {}}
    for cell, model, *_ in cells:
        for held in REGIONS:
            for date in ("clear", "cloudy"):
                s = [x for x in rows if x[:4] == (cell, model, held, date)]
                out["summary"][f"{cell}/{model}/{held}/{date}"] = {
                    "n": len(s), "group_f1": float(np.mean([x[6] for x in s])), "dominant_agree": float(np.mean([x[7] for x in s])),
                    "majority_f1": float(np.mean([x[8] for x in s])), "majority_dominant": float(np.mean([x[9] for x in s]))}

    def paired(cell_a, model_a, cell_b, model_b, date, cond):
        a = {(x[2], x[4], x[5]): x for x in rows if x[:2] == (cell_a, model_a) and x[3] == date and cond(x)}
        b = {(x[2], x[4], x[5]): x for x in rows if x[:2] == (cell_b, model_b) and x[3] == date}
        ks = sorted(set(a) & set(b))
        return ks, a, b

    dest = ROOT / "paper" / "tables" / "block_d"
    dest.mkdir(parents=True, exist_ok=True)
    if h37:  # D4 - D2 on every held-out tile, both dates; Highlands alone; D4 vs the constant prediction (clear)
        for date in ("clear", "cloudy"):
            for name, cond in (("all", lambda x: True), ("highlands", lambda x: x[2] == "highlands")):
                ks, a, b = paired("D4", "C1_ft", "D2", "C1_ft", date, cond)
                out["tests"][f"H37/D4_minus_D2/{date}/{name}/f1"] = block_bootstrap(ks, np.array([a[k][6] - b[k][6] for k in ks]))
                out["tests"][f"H37/D4_minus_D2/{date}/{name}/dominant"] = block_bootstrap(
                    ks, np.array([float(a[k][7]) - float(b[k][7]) for k in ks]))
        s = [x for x in rows if x[:2] == ("D4", "C1_ft") and x[3] == "clear"]
        ks = [(x[2], x[4], x[5]) for x in s]
        out["tests"]["H37/D4_minus_majority/clear/f1"] = block_bootstrap(ks, np.array([x[6] - x[8] for x in s]))
        out["tests"]["H37/D4_minus_majority/clear/dominant"] = block_bootstrap(ks, np.array([float(x[7]) - float(x[9]) for x in s]))
        (dest / "d4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return
    if h38:  # D5 - D2 (C1_ft, all labels); Highlands; D5 vs constant prediction; H25 re-check with D5; k-shot curve
        for date in ("clear", "cloudy"):
            for name, cond in (("all", lambda x: True), ("highlands", lambda x: x[2] == "highlands")):
                ks, a, b = paired("D5", "C1_ft", "D2", "C1_ft", date, cond)
                out["tests"][f"H38/D5_minus_D2/{date}/{name}/f1"] = block_bootstrap(ks, np.array([a[k][6] - b[k][6] for k in ks]))
                out["tests"][f"H38/D5_minus_D2/{date}/{name}/dominant"] = block_bootstrap(
                    ks, np.array([float(a[k][7]) - float(b[k][7]) for k in ks]))
        s = [x for x in rows if x[:2] == ("D5", "C1_ft") and x[3] == "clear"]
        ks = [(x[2], x[4], x[5]) for x in s]
        out["tests"]["H38/D5_minus_majority/clear/f1"] = block_bootstrap(ks, np.array([x[6] - x[8] for x in s]))
        out["tests"]["H38/D5_minus_majority/clear/dominant"] = block_bootstrap(ks, np.array([float(x[7]) - float(x[9]) for x in s]))
        ks, a, b = paired("D5", "C1_ft", "D5", "R1_ft", "cloudy", lambda x: x[10] > 0.5)
        out["tests"]["H25recheck/D5_fusion_minus_D5_optical/cloudy_heavy/f1"] = block_bootstrap(ks, np.array([a[k][6] - b[k][6] for k in ks]))
        out["tests"]["H25recheck/D5_fusion_minus_D5_optical/cloudy_heavy/dominant"] = block_bootstrap(
            ks, np.array([float(a[k][7]) - float(b[k][7]) for k in ks]))
        out["kshot"] = {f"{c}/k{k}/{date}": {m: float(np.mean([np.mean([x[col] for x in rows if x[0] == f"{c}_k{k}_s{s}" and x[3] == date])
                                                                for s in range(3)]))
                                             for m, col in (("group_f1", 6), ("dominant_agree", 7))}
                        for c in ("D2", "D5") for k in (1, 4, 16) for date in ("clear", "cloudy")}
        (dest / "d5.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return
    for cell in ("D2", "D3"):
        ks, a, b = paired(cell, "C1_ft", "D2", "R1_ft", "cloudy", lambda x: x[10] > 0.5)
        out["tests"][f"H25/{cell}_fusion_minus_D2_optical/cloudy_heavy/f1"] = block_bootstrap(ks, np.array([a[k][6] - b[k][6] for k in ks]))
        out["tests"][f"H25/{cell}_fusion_minus_D2_optical/cloudy_heavy/dominant"] = block_bootstrap(ks, np.array([float(a[k][7]) - float(b[k][7]) for k in ks]))
        s = [x for x in rows if x[:2] == (cell, "C1_ft") and x[3] == "clear"]
        ks = [(x[2], x[4], x[5]) for x in s]
        out["tests"][f"H25/{cell}_fusion_minus_majority/clear/f1"] = block_bootstrap(ks, np.array([x[6] - x[8] for x in s]))
        out["tests"][f"H25/{cell}_fusion_minus_majority/clear/dominant"] = block_bootstrap(ks, np.array([float(x[7]) - float(x[9]) for x in s]))
    (dest / "d2_d3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
