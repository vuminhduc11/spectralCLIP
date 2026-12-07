"""Report figures that are generated from saved results only (no training, CPU) -- thesis 2.8, 3.8, 3.10.2.

  cloud_sim_examples.png   one validation patch under both occlusion variants at c = 0, 0.25, 0.5, 0.75, 1 (2.8)
  robustness_curves.png    mAP(c) and R(c) with 95 % CI for the final models on the test split (3.8.1–3.8.2)
  gate_alpha.png           mean gate alpha vs cloud cover for B3–B7 (3.10.2)
  data_pipeline_sample.png one train patch from raw S2/S1 to what each branch receives (2.9.5)
  data_split_samples.png   random patches of train / val / test / real-cloud test, S2 RGB + S1 VV + labels (2.9.5)
  data_vietnam_scenes.png  block-D scenes: S2 clear / cloudy, S1 VV, SCL clouds, WorldCover (2.9.5, 3.12)
  data_prompt_scores.png   one image vs the 19 class text vectors of C1_ft, clear / cloud / S2 absent (2.9.5)
  architecture_f3.png      data flow of the final fusion model F3 (2.1.2)

All written to docs/data/figures/.

  python scripts/make_figures.py                 # all
  python scripts/make_figures.py pipeline prompt # a subset (robustness gate cloud pipeline splits vietnam prompt)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "data" / "figures"
HYP = ROOT / "paper" / "tables" / "hypotheses"
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def cloud_examples() -> None:
    from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
    from spectralclip.data.cloud_sim import CloudOcclusion
    from spectralclip.data.spectral_indices import BAND_INDEX

    ds = PackedReBENDataset(Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed", "val")
    base = ds[1234]
    rgb = [BAND_INDEX[b] for b in ("B04", "B03", "B02")]
    fig, ax = plt.subplots(2, len(LEVELS), figsize=(2.4 * len(LEVELS), 5))
    for i, variant in enumerate(("cloud_like", "missing")):
        for j, c in enumerate(LEVELS):
            s = {"s2": base["s2"].clone(), "patch_id": base["patch_id"]}
            if c > 0:
                s = CloudOcclusion(c, variant)(s)
            img = np.clip(s["s2"][rgb].float().numpy().transpose(1, 2, 0) / 3000.0, 0, 1)
            ax[i, j].imshow(img)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            ax[i, j].set_title(f"{'giống mây' if variant == 'cloud_like' else 'bị xoá'}, c = {c:g}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "cloud_sim_examples.png", dpi=140)


def robustness() -> None:
    files = {"R1 (S2, đóng băng)": "robustness_R1_cloud_like_macro.json",
             "C1 (hợp nhất, đóng băng)": "robustness_C1_cloud_like_macro_vs_R1.json",
             "R1_ft (S2, tinh chỉnh)": "robustness_R1_ft_cloud_like_macro.json",
             "C1_ft (hợp nhất, tinh chỉnh)": "robustness_C1_ft_cloud_like_macro_vs_R1_ft.json"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (label, f), style in zip(files.items(), ("--o", "-o", "--s", "-s")):
        d = json.loads((HYP / f).read_text(encoding="utf-8"))
        m = [d["mAP"][str(c)] for c in LEVELS]
        r = np.array([d["R"][str(c)] for c in LEVELS])
        ax[0].plot(LEVELS, m, style, label=label)
        ax[1].plot(LEVELS, r[:, 0], style, label=f"{label}, AURC {d['AURC'][0]:.3f}")
        ax[1].fill_between(LEVELS, r[:, 1], r[:, 2], alpha=0.15)
    ax[0].set_ylabel("mAP vĩ mô")
    ax[1].set_ylabel("hệ số duy trì R(c)")
    ax[1].axhline(0.85, color="grey", lw=0.8, ls=":")
    for a in ax:
        a.set_xlabel("mức che phủ mây mô phỏng c (giống mây)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Tập kiểm tra reBEN (119 825 mẫu); dải mờ: CI 95 % bootstrap theo ô MGRS", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "robustness_curves.png", dpi=140)


def gate() -> None:
    d = json.loads((HYP / "H13.json").read_text(encoding="utf-8"))
    names = {"B3": "B3: không cơ chế", "B5": "B5: loại bỏ nguồn", "B6": "B6: tăng cường mây",
             "B4": "B4: cả hai", "B7": "B7: cả hai + L_align"}
    fig, ax = plt.subplots(figsize=(6, 4))
    for cell, label in names.items():
        a = d[cell]["alpha_mean_by_level"]
        ax.plot(LEVELS, [a[f"{c:.2f}"] for c in LEVELS], "-o", label=f"{label} (ρ = {d[cell]['spearman_alpha_c']:+.2f})")
    ax.set_xlabel("mức che phủ mây mô phỏng c")
    ax.set_ylabel("α trung bình (trọng số nhánh quang học)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "gate_alpha.png", dpi=140)


BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
WAVE_NM = (443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1610, 2190)
# ESA WorldCover v200 legend (code -> name, official colour)
WC = {10: ("Cây gỗ", "#006400"), 20: ("Cây bụi", "#ffbb22"), 30: ("Đồng cỏ", "#ffff4c"), 40: ("Canh tác", "#f096ff"),
      50: ("Xây dựng", "#fa0000"), 60: ("Đất trống", "#b4b4b4"), 70: ("Tuyết", "#f0f0f0"), 80: ("Mặt nước", "#0064c8"),
      90: ("Đất ngập nước", "#0096a0"), 95: ("Rừng ngập mặn", "#00cf75"), 100: ("Rêu, địa y", "#fae6a0")}


def _packed():
    return Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "bigearthnet_v2_packed"


def _rgb(s2, bands=("B04", "B03", "B02"), scale=3000.0):
    """Display composite with the fixed stretch used for every report figure (DN / 3000, clipped)."""
    idx = [BANDS.index(b) for b in bands]
    return np.clip(np.asarray(s2, dtype=np.float32)[idx].transpose(1, 2, 0) / scale, 0, 1)


def _off(a):
    a.set_xticks([])
    a.set_yticks([])


def _labels(names, width=34):
    short = [n if len(n) <= width else n[:width - 1] + "…" for n in names]
    return "\n".join(short)


def pipeline_sample(i: int = 1000) -> None:
    """One train patch through the input pipeline: raw S2/S1 -> what each branch actually receives (2.9.5)."""
    import sys

    from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
    from spectralclip.models.fusion import cloud_estimate
    from spectralclip.models.msclip_loader import _make_preprocess
    from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

    sys.path.insert(0, str(ROOT / "scripts"))
    from train_block_b import s1_normalizer

    ds = PackedReBENDataset(_packed(), "train")
    s = ds[i]
    s2, s1 = s["s2"], s["s1"]
    names = [REBEN_CLASS_NAMES[k] for k in np.flatnonzero(s["label"].numpy())]
    x2 = _make_preprocess(10)(s2[None])[0]            # (10, 224, 224) MS-CLIP input
    z1 = s1_normalizer()(s1[None])[0]                  # (2, 120, 120) clip + z-score
    c_hat = float(cloud_estimate(s2[None], 2000.0))

    fig = plt.figure(figsize=(16, 7.6))
    g = fig.add_gridspec(2, 5, height_ratios=(1, 0.9))
    panels = [(_rgb(s2), "S2 màu thật (B04, B03, B02)"), (_rgb(s2, ("B08", "B04", "B03"), 5000), "S2 màu giả hồng ngoại (B08, B04, B03)"),
              (_rgb(s2, ("B12", "B8A", "B04"), 5000), "S2 hồng ngoại sóng ngắn (B12, B8A, B04)")]
    for k, (img, t) in enumerate(panels):
        a = fig.add_subplot(g[0, k])
        a.imshow(img)
        a.plot(60, 60, "c+", ms=12, mew=2)
        a.set_title(t, fontsize=9)
        _off(a)
    for k, (ch, t) in enumerate(((0, "S1 VV (dB)"), (1, "S1 VH (dB)"))):
        a = fig.add_subplot(g[0, 3 + k])
        im = a.imshow(s1[ch].numpy(), cmap="gray", vmin=-25 if ch == 0 else -32, vmax=0 if ch == 0 else -8)
        a.plot(60, 60, "c+", ms=12, mew=2)
        a.set_title(t, fontsize=9)
        _off(a)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)

    a = fig.add_subplot(g[1, 0:2])  # spectrum of the marked pixel
    sel = [BANDS.index(b) for b in ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")]
    a.plot(WAVE_NM, s2[:, 60, 60].numpy(), "o-", color="0.5", label="12 kênh đọc từ reBEN (DN)")
    a.plot([WAVE_NM[k] for k in sel], s2[sel, 60, 60].numpy(), "o", color="C2", label="10 kênh đưa vào MS-CLIP")
    for k, b in enumerate(BANDS):
        a.annotate(b, (WAVE_NM[k], float(s2[k, 60, 60])), fontsize=7, xytext=(2, 4), textcoords="offset points")
    a.set_xscale("log")
    a.set_xlabel("bước sóng (nm)")
    a.set_ylabel("phản xạ L2A (DN)")
    a.set_title("Phổ của điểm ảnh đánh dấu (+): đỏ thấp, red edge dốc, NIR cao = thực vật", fontsize=9)
    a.legend(fontsize=8)

    a = fig.add_subplot(g[1, 2])
    a.hist(s2[BANDS.index("B04")].flatten().numpy(), 60, alpha=0.6, label="B04 (DN)")
    a.hist(s2[BANDS.index("B08")].flatten().numpy(), 60, alpha=0.6, label="B08 (DN)")
    a.set_title("S2 trước chuẩn hoá", fontsize=9)
    a.legend(fontsize=8)
    a = fig.add_subplot(g[1, 3])
    a.hist(x2[2].flatten().numpy(), 60, alpha=0.6, label="B04 (z, 224 px)")
    a.hist(x2[6].flatten().numpy(), 60, alpha=0.6, label="B08 (z, 224 px)")
    a.set_title("S2 sau chọn kênh + z-score + 224 px", fontsize=9)
    a.legend(fontsize=8)
    a = fig.add_subplot(g[1, 4])
    for ch, n in ((0, "VV"), (1, "VH")):
        a.hist(s1[ch].flatten().numpy(), 60, alpha=0.45, label=f"{n} dB")
        a.hist(z1[ch].flatten().numpy(), 60, alpha=0.45, label=f"{n} sau cắt + z")
    a.set_title("S1 trước / sau cắt ngưỡng + z-score", fontsize=9)
    a.legend(fontsize=7)

    fig.suptitle(f"{s['patch_id']}   ·   ĉ = {c_hat:.4f}   ·   nhãn: " + "; ".join(names), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "data_pipeline_sample.png", dpi=140)
    plt.close(fig)


def split_samples(per_set: int = 3) -> None:
    """Random patches of every packed set (train / val / test / real clouds of test): S2 RGB + S1 VV + labels."""
    import pandas as pd

    from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
    from spectralclip.prompts.reben_classes import REBEN_CLASS_NAMES

    rng = np.random.default_rng(7)
    sets = []
    for name, title in (("train", "Huấn luyện (237 871)"), ("val", "Kiểm định (122 342)"), ("test", "Kiểm tra (119 825)")):
        ds = PackedReBENDataset(_packed(), name)
        sets.append((title, ds, rng.choice(len(ds), per_set, replace=False)))
    ds = PackedReBENDataset(_packed(), "cloudy")
    test_rows = np.flatnonzero((pd.read_parquet(_packed() / "cloudy_index.parquet", columns=["split"])["split"] == "test").to_numpy())
    sets.append(("Mây thật – kiểm tra (1 369)", ds, rng.choice(test_rows, per_set, replace=False)))

    fig, ax = plt.subplots(len(sets), 2 * per_set, figsize=(3.0 * 2 * per_set, 3.55 * len(sets)))
    for r, (title, ds, rows) in enumerate(sets):
        for k, i in enumerate(rows):
            s = ds[int(i)]
            names = [REBEN_CLASS_NAMES[j] for j in np.flatnonzero(s["label"].numpy())]
            a, b = ax[r, 2 * k], ax[r, 2 * k + 1]
            a.imshow(_rgb(s["s2"]))
            b.imshow(s["s1"][0].numpy(), cmap="gray", vmin=-25, vmax=0)
            a.set_title("S2 RGB", fontsize=8)
            b.set_title("S1 VV (dB)", fontsize=8)
            a.set_xlabel(_labels(names), fontsize=6.5, loc="left")
            for z in (a, b):
                _off(z)
        ax[r, 0].set_ylabel(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "data_split_samples.png", dpi=120)
    plt.close(fig)


def vietnam_scenes(step: int = 4) -> None:
    """Planetary Computer scenes of block D: S2 clear / cloudy day, S1 VV (cloudy day), SCL clouds, WorldCover."""
    import rasterio
    from matplotlib.colors import ListedColormap

    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    regions = (("red_river", "Đồng bằng sông Hồng"), ("mekong", "Đồng bằng sông Cửu Long"), ("highlands", "Tây Nguyên"))

    def read(p, band=None):
        with rasterio.open(p) as src:
            a = src.read(band) if band else src.read()
        return a[..., ::step, ::step]

    codes = sorted(WC)
    wc_cmap = ListedColormap([WC[c][1] for c in codes])
    fig, ax = plt.subplots(len(regions), 5, figsize=(20, 3.9 * len(regions)))
    for r, (reg, title) in enumerate(regions):
        clear = json.loads((base / f"{reg}_clear" / "meta.json").read_text(encoding="utf-8"))
        cloudy = json.loads((base / f"{reg}_cloudy" / "meta.json").read_text(encoding="utf-8"))
        ax[r, 0].imshow(_rgb(read(base / f"{reg}_clear" / "s2.tif")))
        ax[r, 0].set_title(f"S2 ngày quang {clear['s2_datetime'][:10]}", fontsize=9)
        ax[r, 1].imshow(_rgb(read(base / f"{reg}_cloudy" / "s2.tif")))
        ax[r, 1].set_title(f"S2 ngày nhiều mây {cloudy['s2_datetime'][:10]}", fontsize=9)
        ax[r, 2].imshow(read(base / f"{reg}_cloudy" / "s1.tif", 1), cmap="gray", vmin=-25, vmax=0)
        ax[r, 2].set_title(f"S1 VV (dB) {cloudy['s1_datetime'][:10]}", fontsize=9)
        scl = read(base / f"{reg}_cloudy" / "scl.tif", 1)
        m = np.select([np.isin(scl, (8, 9, 10)), scl == 3], [2, 1], 0)
        ax[r, 3].imshow(m, cmap=ListedColormap(["#dddddd", "#555555", "#ffffff"]), vmin=0, vmax=2)
        ax[r, 3].set_title(f"SCL ngày mây: mây {cloudy['aoi_cloud_fraction_scl']:.0%}, bóng {cloudy['aoi_shadow_fraction_scl']:.0%}", fontsize=9)
        wc = read(base / f"{reg}_clear" / "wc.tif", 1)
        ax[r, 4].imshow(np.searchsorted(codes, np.where(np.isin(wc, codes), wc, 10)), cmap=wc_cmap,
                        vmin=0, vmax=len(codes) - 1, interpolation="nearest")
        ax[r, 4].set_title("ESA WorldCover 2021", fontsize=9)
        ax[r, 0].set_ylabel(title, fontsize=11)
        for a in ax[r]:
            _off(a)
    present = sorted({int(c) for reg, _ in regions for c in np.unique(read(base / f"{reg}_clear" / "wc.tif", 1)) if int(c) in WC})
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=WC[c][1]) for c in present], labels=[WC[c][0] for c in present],
               loc="lower center", ncol=len(present), fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "data_vietnam_scenes.png", dpi=110)
    plt.close(fig)


def convergence() -> None:
    """Blocks E, G: validation curve per epoch (E2), optical-absent curve (G5), test mAP vs train fraction (G1, G4)."""
    tabs = ROOT / "paper" / "tables"
    load = lambda p: json.loads((tabs / p).read_text(encoding="utf-8"))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))

    a, b = ax[0], ax[0].twinx()
    for cell, col, name in (("E2_C1", "C0", "hợp nhất"), ("E2_R1", "C1", "chỉ quang học")):
        log = [r for r in load(f"block_e/{cell}.summary.json")["train_log"] if "val_clean_macro" in r]
        a.plot([r["epoch"] for r in log], [r["val_clean_macro"] for r in log], "o-", color=col, label=f"mAP kiểm định – {name}")
        b.plot([r["epoch"] for r in log], [r["loss"] for r in log], "--", color=col, alpha=0.6)
    a.set_xlabel("epoch (lịch 20 epoch, 100 % train)")
    a.set_ylabel("mAP vĩ mô, toàn bộ tập kiểm định")
    b.set_ylabel("loss huấn luyện (nét đứt)")
    a.set_title("(a) E2: đỉnh ở epoch 2, sau đó quá khớp", fontsize=10)
    a.legend(fontsize=8, loc="lower left")

    a = ax[1]
    for cell, col, name in (("G5_B3ft", "C3", "không loại bỏ nguồn, không mây giả"), ("G5_B4ft", "C2", "có loại bỏ nguồn + mây giả")):
        log = [r for r in load(f"block_g/g5/{cell}.summary.json")["train_log"] if "val_clean_macro" in r]
        e = [r["epoch"] for r in log]
        a.plot(e, [r["val_absent_macro"] for r in log], "o-", color=col, label=f"mất quang học – {name}")
        a.plot(e, [r["val_clean_macro"] for r in log], ":", color=col, alpha=0.7)
    a.set_xlabel("epoch (10 % train)")
    a.set_ylabel("mAP vĩ mô, tập kiểm định")
    a.set_title("(b) G5: mất cân bằng nguồn là tĩnh (nét chấm: ảnh sạch)", fontsize=10)
    a.legend(fontsize=8, loc="center right")

    a = ax[2]
    frac = [10, 25, 50, 100]
    for model, col, name in (("C1", "C0", "hợp nhất"), ("R1", "C1", "chỉ quang học")):
        for cond, ls in (("c0", "o-"), ("c0.50_cloud_like", "s--")):
            ys = [load(f"block_g/g1/G1_{model}_{f}.summary.json")["conditions"][cond]["mAP_macro"] for f in frac[:3]]
            full = [load(f"{d}/{model}_ft.summary.json")["conditions"][cond]["mAP_macro"]
                    for d in ("block_c", "block_g/g4/s1", "block_g/g4/s2")]
            a.errorbar(frac, ys + [float(np.mean(full))], yerr=[0, 0, 0, float(np.std(full, ddof=1))], fmt=ls, color=col,
                       capsize=3, label=f"{name}, {'ảnh sạch' if cond == 'c0' else 'mây 50 %'}")
    a.set_xscale("log")
    a.set_xticks(frac)
    a.set_xticklabels([f"{f} %" for f in frac])
    a.set_xlabel("dữ liệu huấn luyện (100 %: TB ± ĐLC 3 hạt giống)")
    a.set_ylabel("mAP vĩ mô, tập kiểm tra")
    a.set_title("(c) G1: bão hoà từ 50 %; ưu thế dưới mây không co lại", fontsize=10)
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "convergence_learning_curves.png", dpi=130)
    plt.close(fig)


def vietnam_maps() -> None:
    """Product maps with the Vietnam head (8 WorldCover groups) on both dates vs WorldCover, per 1.2 km tile."""
    import sys

    import rasterio
    from matplotlib.colors import ListedColormap

    sys.path.insert(0, str(ROOT / "scripts"))
    from adapt_worldcover import NAMES, NAMES_VI
    from eval_worldcover import T, truth

    base = Path(os.environ["SPECTRALCLIP_DATA_DIR"]) / "scenes"
    code = {"built-up": 50, "cropland": 40, "grassland": 30, "tree": 10, "shrubland": 20, "bare": 60, "water": 80, "wetland": 90}
    cmap = ListedColormap([WC[code[n]][1] for n in NAMES])
    vi2i = {NAMES_VI[n]: i for i, n in enumerate(NAMES)}
    regions = (("red_river", "Đồng bằng sông Hồng"), ("mekong", "Đồng bằng sông Cửu Long"), ("highlands", "Tây Nguyên"))

    def grid(path, h, w):
        g = np.full((h // T, w // T), -1)
        for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
            p = f["properties"]
            g[p["row"] // T, p["col"] // T] = vi2i[p["dominant"]]
        return g

    fig, ax = plt.subplots(len(regions), 4, figsize=(18, 3.9 * len(regions)))
    for r, (reg, title) in enumerate(regions):
        with rasterio.open(base / f"{reg}_clear" / "wc.tif") as src:
            wc = src.read(1)
        h, w = wc.shape
        ref = np.full((h // T, w // T), -1)
        for i in range(h // T):
            for j in range(w // T):
                t = truth(wc, i * T, j * T)
                if t:
                    ref[i, j] = NAMES.index(t[1])
        maps = {d: grid(base / f"{reg}_{d}" / "map_vn.geojson", h, w) for d in ("clear", "cloudy")}
        with rasterio.open(base / f"{reg}_cloudy" / "s2.tif") as src:
            ax[r, 0].imshow(_rgb(src.read()[:, ::4, ::4]))
        ax[r, 0].set_title("S2 ngày nhiều mây", fontsize=9)
        for k, d in enumerate(("clear", "cloudy")):
            m = maps[d]
            ok = (m >= 0) & (ref >= 0)
            ax[r, 1 + k].imshow(np.ma.masked_less(m, 0), cmap=cmap, vmin=0, vmax=len(NAMES) - 1, interpolation="nearest")
            ax[r, 1 + k].set_title(f"Bản đồ ngày {'quang' if d == 'clear' else 'mây'} – khớp nhóm trội WorldCover "
                                   f"{(m[ok] == ref[ok]).mean():.0%}", fontsize=9)
        both = (maps["clear"] >= 0) & (maps["cloudy"] >= 0)
        ax[r, 3].imshow(np.ma.masked_less(ref, 0), cmap=cmap, vmin=0, vmax=len(NAMES) - 1, interpolation="nearest")
        ax[r, 3].set_title(f"WorldCover (nhóm trội ô 1,2 km) · hai ngày trùng nhau {(maps['clear'][both] == maps['cloudy'][both]).mean():.0%}",
                           fontsize=9)
        ax[r, 0].set_ylabel(title, fontsize=11)
        for a in ax[r]:
            _off(a)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(NAMES))],
               labels=[NAMES_VI[n] for n in NAMES], loc="lower center", ncol=len(NAMES), fontsize=9)
    fig.suptitle("Sản phẩm với đầu Việt Nam (D2 huấn luyện trên cả 3 vùng – số khớp là TRONG MẪU, không phải đánh giá "
                 "chuyển giao; đánh giá chuyển giao: H25, H37, H38)", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / "vietnam_product_maps.png", dpi=110)
    plt.close(fig)


def prompt_scores(i: int = 1000) -> None:
    """How the spectral prompts are used: one image vs all 19 class text vectors (C1_ft), clear / cloud / S2 absent."""
    from spectralclip.data.bigearthnet_v2 import PackedReBENDataset
    from spectralclip.data.cloud_sim import CloudOcclusion
    from spectralclip.serve.engine import SpectralCLIPEngine

    eng = SpectralCLIPEngine()
    s = PackedReBENDataset(_packed(), "train")[i]
    cloudy = CloudOcclusion(0.75, "cloud_like")({"s2": s["s2"].clone(), "patch_id": s["patch_id"]})["s2"]
    conds = (("S1 + S2, trời quang", s["s2"]), ("S1 + S2, mây mô phỏng c = 0,75", cloudy), ("chỉ S1 (mất S2)", None))
    truth = s["label"].numpy().astype(bool)
    names = eng.class_names
    y = np.arange(len(names))

    fig = plt.figure(figsize=(17, 8))
    g = fig.add_gridspec(1, 4, width_ratios=(1.1, 1, 1, 1))
    a = fig.add_subplot(g[0, 0])
    a.imshow(np.concatenate([_rgb(s["s2"]), _rgb(cloudy)], axis=0))
    a.set_title("S2: trời quang (trên), mây c = 0,75 (dưới)", fontsize=9)
    _off(a)
    for k, (t, s2) in enumerate(conds):
        p = eng.classify_scores(s2, s["s1"])[0].numpy()
        thr = np.array([eng.thresholds[n] for n in names])
        a = fig.add_subplot(g[0, k + 1])
        a.barh(y, p, color=np.where(truth, "C2", "0.7"))
        a.plot(thr, y, "k|", ms=9, label="ngưỡng theo lớp")
        a.set_xlim(0, 1)
        a.set_yticks(y)
        a.set_yticklabels([n if len(n) <= 30 else n[:29] + "…" for n in names] if k == 0 else [], fontsize=7.5)
        a.invert_yaxis()
        hit = (p >= thr)
        a.set_title(f"{t}\nđúng {int((hit & truth).sum())}/{int(truth.sum())} nhãn, thừa {int((hit & ~truth).sum())}", fontsize=9)
        a.set_xlabel("xác suất = sigmoid(τ⁻¹ · cos(ảnh, văn bản lớp))", fontsize=8)
        if k == 0:
            a.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{s['patch_id']} – mỗi ảnh được so với cả 19 véc-tơ văn bản lớp (xanh = nhãn thật), mô hình C1_ft", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "data_prompt_scores.png", dpi=130)
    plt.close(fig)


def architecture() -> None:
    """Data flow of the final fusion model F3 (2.1.2): two image branches, cloud-conditioned gate, text branch."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")
    S2, S1, TXT, GATE, OUT = "#dbe8f6", "#fbe3d6", "#e3f1df", "#efe3f6", "#f4f4f4"

    def box(x, y, w, h, text, color, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc=color, ec="#555", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9,
                fontweight="bold" if bold else "normal", wrap=True)
        return x, y, w, h

    def arrow(x0, y0, x1, y1, label=None):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, label, ha="center", fontsize=8.5, color="#333")

    # Sentinel-2 branch (top row)
    box(0.1, 4.0, 1.9, 0.8, "Sentinel-2 L2A\n12 kênh, DN", S2, True)
    box(2.4, 4.0, 2.2, 0.8, "chọn 10 kênh → nội suy\n224 × 224 → chuẩn hoá", S2)
    box(5.0, 4.0, 1.9, 0.8, "ViT MS-CLIP\n(nhánh quang học)", S2, True)
    arrow(2.0, 4.4, 2.4, 4.4); arrow(4.6, 4.4, 5.0, 4.4)
    # cloud estimate
    box(2.4, 2.85, 2.2, 0.7, "ước lượng mây ĉ\n(B02, B03, B04 thô)", S2)
    arrow(1.05, 4.0, 2.4, 3.2)
    # Sentinel-1 branch (middle row)
    box(0.1, 1.6, 1.9, 0.8, "Sentinel-1 GRD\nVV, VH (dB)", S1, True)
    box(2.4, 1.6, 2.2, 0.8, "cắt ngưỡng → chuẩn hoá z\n→ nội suy 224 × 224", S1)
    box(5.0, 1.6, 1.9, 0.8, "ViT radar\n(nhánh radar)", S1, True)
    arrow(2.0, 2.0, 2.4, 2.0); arrow(4.6, 2.0, 5.0, 2.0)
    # gate
    box(7.6, 2.7, 2.0, 1.1, "cổng theo chiều\nh = α·h₂ + (1 − α)·h₁", GATE, True)
    arrow(6.9, 4.4, 7.9, 3.8, "h₂"); arrow(6.9, 2.0, 7.9, 2.7, "h₁"); arrow(4.6, 3.2, 7.6, 3.25, "ĉ")
    ax.text(8.6, 4.45, "thiếu S2: h₂ ← véc-tơ vắng mặt, ĉ = 1", ha="center", fontsize=8, style="italic", color="#555")
    # text branch (bottom row)
    box(0.1, 0.2, 3.3, 0.8, "19 lớp × 3 câu mô tả phổ\n+ ngữ cảnh học được", TXT, True)
    box(3.8, 0.2, 3.1, 0.8, "bộ mã hoá văn bản MS-CLIP\n(đóng băng)", TXT)
    arrow(3.4, 0.6, 3.8, 0.6)
    # scores
    box(10.3, 1.6, 2.5, 1.1, "điểm số lớp k\ns · cos(h, t_k)\n→ ASL (huấn luyện) / ngưỡng", OUT, True)
    arrow(9.6, 3.25, 10.6, 2.7, "h"); arrow(6.9, 0.6, 11.55, 1.6, "t₁ … t₁₉")
    fig.tight_layout()
    fig.savefig(FIG / "architecture_f3.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    jobs = {"robustness": robustness, "gate": gate, "cloud": cloud_examples, "pipeline": pipeline_sample,
            "splits": split_samples, "vietnam": vietnam_scenes, "prompt": prompt_scores, "vnmaps": vietnam_maps, "convergence": convergence,
            "architecture": architecture}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
    print("written to", FIG)
