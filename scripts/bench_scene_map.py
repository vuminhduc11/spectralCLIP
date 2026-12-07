"""System processing time on real scenes (thesis Ch.3, criterion "thời gian xử lý" of the approved outline).

End to end per scene: read the GeoTIFFs, tile, classify, build the GeoJSON (classify_scene), measured twice: the first
run reads from the HDD cold, the second from the OS file cache. Also the model load time and the GPU memory peak.

    python scripts/bench_scene_map.py --data-dir D:/Spectral_CLIP/SpectralCLIP_data
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from spectralclip.serve.engine import SpectralCLIPEngine
from spectralclip.serve.geotiff import classify_scene

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("red_river_clear", "red_river_cloudy", "mekong_clear", "mekong_cloudy", "highlands_clear", "highlands_cloudy",
          "reben_test_cloudy")


def run(eng, d: Path, use_s2: bool = True) -> dict:
    torch.cuda.synchronize(); t = time.perf_counter()
    fc = classify_scene(eng, d / "s2.tif" if use_s2 else None, d / "s1.tif")
    torch.cuda.synchronize()
    return {"seconds": round(time.perf_counter() - t, 2), "tiles": fc["meta"]["tiles"],
            "tiles_s1_only": fc["meta"]["tiles_s1_only"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SPECTRALCLIP_DATA_DIR", "")))
    p.add_argument("--ckpt", default=str(ROOT / "paper" / "tables" / "block_c" / "C1_ft.ckpt.pt"))
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "bench_scene_map.json")
    args = p.parse_args()

    t = time.perf_counter()
    eng = SpectralCLIPEngine(args.ckpt, cell="C1_ft")
    out = {"gpu": torch.cuda.get_device_name(0), "model_load_seconds": round(time.perf_counter() - t, 1), "scenes": {}}
    torch.cuda.reset_peak_memory_stats()
    for name in SCENES:
        d = args.data_dir / "scenes" / name
        cold, warm = run(eng, d), run(eng, d)
        mb = sum(f.stat().st_size for f in (d / "s2.tif", d / "s1.tif")) / 2**20
        out["scenes"][name] = {"input_mb": round(mb, 1), "tiles": warm["tiles"], "area_km2": round(warm["tiles"] * 1.44, 1),
                               "tiles_s1_only": warm["tiles_s1_only"], "seconds_cold": cold["seconds"],
                               "seconds_warm": warm["seconds"],
                               "tiles_per_second_warm": round(warm["tiles"] / warm["seconds"], 1)}
        print(name, out["scenes"][name], flush=True)
    d = args.data_dir / "scenes" / "red_river_cloudy"
    out["radar_only_red_river_cloudy"] = run(eng, d, use_s2=False)
    out["gpu_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "scenes"}, indent=2))


if __name__ == "__main__":
    main()
