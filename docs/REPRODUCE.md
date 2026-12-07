# Tái lập kết quả của đề án

Mỗi con số trong quyển đề án trích từ một tệp JSON trong `paper/tables/` (hoặc `docs/data/`). Tài liệu này chỉ đường từ dữ
liệu thô tới các tệp đó. Lệnh mẫu đầy đủ của từng script nằm trong docstring đầu tệp (`python scripts/<tên>.py --help`).

- Máy: GPU 24 GB (RTX 4500 Ada), 256 GB RAM. Mọi lệnh huấn luyện / đánh giá dưới đây chạy trên máy trạm. Phiên bản
  Python, PyTorch, CUDA, open_clip, TorchGeo đã dùng: `paper/tables/provenance/environment.json`
  (`python scripts/export_provenance.py`, kèm metadata 6 cảnh và phân bố ĉ trên tập mây thật).
- `SPECTRALCLIP_DATA_DIR` trỏ tới thư mục dữ liệu (ví dụ `D:/Spectral_CLIP/SpectralCLIP_data`); Docker Compose đọc `.env`.
  Biến môi trường của shell **ghi đè** `.env`: kiểm tra biến trỏ vào thư mục có thật trước khi chạy.
- Hạt giống cố định; mặt nạ mây tất định theo (patch, mức che phủ). Độ lệch chuẩn giữa 3 hạt giống của mô hình cuối
  ≤ 0,004 mAP vĩ mô (H34) – sai khác nhỏ cỡ đó khi chạy lại là bình thường (GPU không tất định hoàn toàn).
- Giả thuyết, tiêu chí, phán quyết và tệp nguồn của từng phán quyết: [plan/gia-thuyet-va-thi-nghiem.md](plan/gia-thuyet-va-thi-nghiem.md).

## 0. Dữ liệu

```bash
scripts/download_bigearthnet_v2.ps1                       # hoặc .sh – reBEN S1 + S2 + metadata
python scripts/verify_bigearthnet_v2.py                   # toàn vẹn so với metadata.parquet
python scripts/precompute_band_stats.py                   # thống kê kênh, ngưỡng cắt S1 → configs/data/bigearthnet_v2_mm.yaml
python scripts/pack_reben.py --workers 12                 # mảng đóng gói (S2 uint16, S1 float16), ~1–2 giờ
python scripts/verify_packed.py                           # đối chiếu mảng đóng gói với GeoTIFF gốc
python scripts/cache_image_embeddings.py --set val --variant full                 # nhúng MS-CLIP tính sẵn (khối A, B đóng băng)
python scripts/cache_image_embeddings.py --set val --cloud 0.5 --cloud-variant cloud_like   # lặp cho mọi mức c, biến thể, tập
python scripts/cache_cloud_estimate.py                    # ĉ cho mọi điều kiện đánh giá
```

## 1. Khối A – prompt và hàm mất mát (H1–H6, H15–H20)

```bash
python scripts/zeroshot_eval.py --family mechanism --set val --tag A1      # A0, A0b, A1, A2, A15: xem docstring
python scripts/zeroshot_georsclip.py                                       # A16 (mốc ngoài)
python scripts/train_block_a.py --cell A6 --seed 0                         # mọi ô A3–A15 trong configs/experiment/block_a.yaml, seed 0 1 2
python scripts/robustness_curve.py --cell A6 --variant cloud_like          # H0
python scripts/eval_block_a_shift.py --cell A6 --emb val_full_c0.50_cloud_like --tag A6_c0.50_cloud_like
python scripts/viz_text_embeddings.py                                      # 3.3.3 → docs/data/text_separability.json
```

Kết quả: `paper/tables/{zeroshot,block_a,shift}/`.

## 2. Khối B–H – hợp nhất S1 + S2 và mô hình cuối

Mọi ô (B*, C1, R1, C1_ft, R1_ft, R2, E*, F*, G*, H_rad) định nghĩa trong `configs/experiment/block_b.yaml` và chạy bằng một lệnh:

```bash
python scripts/train_block_b.py --cell C1_ft                                           # → paper/tables/block_b/ (mặc định)
python scripts/train_block_b.py --cell C1_ft --seed 1 --out paper/tables/block_g/g4/s1  # G4: hạt giống 1, 2
python scripts/train_block_b.py --cell B3 --max-steps 50 --eval-limit 2000            # chạy thử nhanh
```

Ô khối C (C1, R1, C1_ft, R1_ft, R2) huấn luyện trên 100 % tập huấn luyện và chấm **tập kiểm tra một lần**; các ô bóc
tách chấm toàn bộ tập kiểm định. Mỗi lượt sinh `<ô>.summary.json`, `<ô>.ckpt.pt`, `<ô>_s<seed>.scores.pt` (điểm từng mẫu)
và với ô cuối `<ô>.thresholds.json`.

```bash
python scripts/g0_foundation_probe.py --model croma        # H31; --model dofa
```

## 3. So sánh ghép cặp và phán quyết

```bash
python scripts/compare_runs.py --a <A>_s0.scores.pt [...] --b <B>_s0.scores.pt [...] --out paper/tables/hypotheses/<tên>.json
python scripts/robustness_curve.py ...                     # AURC, R(c) có CI (xem docstring, cờ --vs)
```

Bootstrap ghép cặp theo ô MGRS, 1 000 lần; nhiều hạt giống thì truyền đủ các tệp điểm số mỗi bên.

## 4. Phân tích hậu nghiệm

```bash
python scripts/gate_alpha.py --cells B3 B4 B5 B6 B7        # H13 → paper/tables/hypotheses/H13.json
python scripts/viz_fusion_embeddings.py --n 3000            # 3.10.3 → docs/data/fusion_embeddings.json
python scripts/optical_collapse.py                          # 3.10.2 → docs/data/optical_collapse.json
python scripts/bench_fusion.py                              # chi phí F1/F2/F3 → docs/data/bench_fusion.json
python scripts/bench_loader.py                              # thông lượng bộ nạp → docs/data/bench_loader.json
```

## 5. Cảnh thật, Việt Nam và hệ thống (Chương 3)

Sáu cảnh Việt Nam (Microsoft Planetary Computer). Cố định ngày ảnh Sentinel-2 bằng `--start` = `--end` = ngày trong bảng
và `--min-cloud 0 --max-cloud 100`; Sentinel-1 RTC gần nhất trong ±12 ngày được chọn tự động. Mã sản phẩm đã dùng ghi
trong `meta.json` của mỗi cảnh.

| `--name` | `--bbox` (lon_min lat_min lon_max lat_max) | Ngày S2 | Mây cảnh S2 | S1 |
|---|---|---|---|---|
| `red_river_clear` | 106.10 20.25 106.40 20.45 | 2023-11-19 | 0 % | 2023-11-17 |
| `red_river_cloudy` | 106.10 20.25 106.40 20.45 | 2024-03-23 | 79 % | 2024-03-26 |
| `highlands_clear` | 108.00 12.60 108.30 12.80 | 2024-02-16 | 10 % | 2024-02-19 |
| `highlands_cloudy` | 108.00 12.60 108.30 12.80 | 2024-07-30 | 47 % | 2024-07-29 |
| `mekong_clear` | 105.85 9.45 106.15 9.65 | 2024-02-14 | 6 % | 2024-02-16 |
| `mekong_cloudy` | 105.85 9.45 106.15 9.65 | 2024-08-27 | 73 % | 2024-08-26 |

```bash
python scripts/fetch_scene_pc.py --name red_river_cloudy --bbox 106.10 20.25 106.40 20.45 \
    --start 2024-03-23 --end 2024-03-23 --min-cloud 0 --max-cloud 100              # lặp cho 6 dòng trên
python scripts/fetch_worldcover.py --name red_river_cloudy red_river_clear
python scripts/make_reben_scene.py --set cloudy --name reben_test_cloudy
python scripts/eval_scene_maps.py --scene reben_test_cloudy
python scripts/eval_worldcover.py                          # D0, D1 (H23, H24)
python scripts/adapt_worldcover.py                         # D2, D3 (H25); --h37, --h38 (khối H); --export (đầu Việt Nam cho sản phẩm)
python scripts/zeroshot_scene_eval.py                      # H39
python scripts/bench_scene_map.py                          # thời gian xử lý đầu–cuối → docs/data/bench_scene_map.json
docker compose up -d                                       # Studio: docs/PRODUCT.md
```

## 6. Hình

```bash
python scripts/make_figures.py                             # mọi hình kết quả → docs/data/figures/
python scripts/plot_reben_stats.py                         # phân bố lớp, đồng xuất hiện, histogram S1
```

## 7. Tệp cần phát hành kèm mã nguồn (không nằm trong git)

Checkpoint và điểm số từng mẫu không nằm trong git (`*.pt`, khoảng 28 GB cho toàn bộ `paper/tables/`). Bộ tối thiểu để
dùng sản phẩm và tính lại khoảng tin cậy của mô hình cuối:

| Tệp | Dùng để |
|---|---|
| `paper/tables/block_c/C1_ft.ckpt.pt` (≈ 0,7 GB), `C1_ft.thresholds.json` | Mô hình cuối, ngưỡng theo lớp – Studio, CLI |
| `paper/tables/block_c/R1_ft.ckpt.pt` | Mô hình chỉ quang học (chế độ chỉ S2) |
| `paper/tables/block_d/vn_head_C1_ft.pt`, `vn_head_R1_ft.pt` | Đầu Việt Nam (8 nhóm WorldCover) cho hai mô hình trên |
| `paper/tables/block_{c,g/g4/*}/*_s*.scores.pt` | Tính lại MT1–MT3, H14, H34 bằng `compare_runs.py` |

Bốn tệp checkpoint (`C1_ft.ckpt.pt`, `R1_ft.ckpt.pt`, `vn_head_C1_ft.pt`, `vn_head_R1_ft.pt`) và `SHA256SUMS` được phát
hành tại [GitHub Releases v1.0](https://github.com/vuminhduc11/spectralCLIP/releases/tag/v1.0) (lệnh tải: README mục 4).
Tạo lại từ đầu: `train_block_b.py --cell C1_ft` / `--cell R1_ft` (mục 2) và `adapt_worldcover.py --export` (mục 5).
Tệp điểm số từng mẫu (`*.scores.pt`, ≈ 28 GB) không phát hành; sinh lại bằng các lệnh huấn luyện ở mục 1–2.

## 8. Không dùng cho số liệu của đề án

- `reproduce_croma.py`, `reproduce_msclip.py`: di sản pha 1 với lỗi đo đã biết (S1 bị cắt cụt về int32 qua torchgeo; nhóm
  đầu/đuôi chia theo tập kiểm định). Thay bằng `g0_foundation_probe.py`, `zeroshot_eval.py`.
- `train_spectralclip.py`, `eval_full_val.py`: đường huấn luyện Hydra có từ trước lần làm lại 05/10/2026; vẫn dùng được cho
  chạy thử (`experiment=smoke`), nhưng mọi số của đề án đến từ `train_block_a.py`, `train_block_b.py`.
