# SpectralCLIP — phân lớp đa nhãn lớp phủ bề mặt từ Sentinel-2 + Sentinel-1, bền vững với mây

Mã nguồn đề án tốt nghiệp thạc sĩ *"Xây dựng mô hình thị giác – ngôn ngữ giúp phân loại đa nhãn lớp phủ bề mặt cho ảnh vệ
tinh đa phổ"* (Hệ thống thông tin, 2026).

Mô hình thị giác – ngôn ngữ trên xương sống **MS-CLIP** (IBM), phân lớp 19 lớp BigEarthNet v2.0 (reBEN) từ ảnh Sentinel-2
đa phổ, hợp nhất muộn có cổng với radar Sentinel-1 để vẫn suy luận được khi ảnh quang học bị mây che hoặc mất hẳn.
Kèm **SpectralCLIP Studio**: CLI, REST API và giao diện web lập bản đồ từ GeoTIFF, xuất GeoJSON / CSV.

## Kết quả chính (tập kiểm tra reBEN, 119 825 mẫu; trung bình ± độ lệch chuẩn qua 3 hạt giống)

| | Chỉ quang học (R1_ft) | Hợp nhất S1 + S2 (C1_ft) |
|---|---|---|
| Ảnh sạch, mAP vĩ mô | 0,718 ± 0,004 | **0,731 ± 0,001** |
| Mây mô phỏng che 50 %, hệ số duy trì R(0,5) | 0,700 | **0,957** |
| Mất hoàn toàn ảnh quang học, mAP vĩ mô | 0,158 | **0,630 ± 0,002** |
| Mây thật (1 369 mẫu), mAP vĩ mô | 0,605 ± 0,008 | **0,686 ± 0,027** |

Mọi thành phần được kiểm định như một giả thuyết đăng ký trước (40 giả thuyết, kể cả 18 kết quả bị bác bỏ):
[docs/plan/gia-thuyet-va-thi-nghiem.md](docs/plan/gia-thuyet-va-thi-nghiem.md). Mỗi con số trong quyển đề án trích từ một
tệp JSON trong `paper/tables/` hoặc `docs/data/` (được git theo dõi).

## 1. Dữ liệu

| Nguồn | Dùng cho | Lấy về bằng |
|---|---|---|
| **BigEarthNet v2.0 (reBEN)** — [Zenodo 10891137](https://zenodo.org/records/10891137), ≈ 118 GB nén. Cặp Sentinel-2 L2A (12 kênh, bỏ B10) + Sentinel-1 (VV, VH, dB), patch 120 × 120 px, 19 lớp đa nhãn. Chia sẵn: huấn luyện 237 871 · kiểm định 122 342 · kiểm tra 119 825 | Huấn luyện, bóc tách, kết quả chính | `scripts/download_bigearthnet_v2.{sh,ps1}` |
| **Tập mây thật** — patch reBEN gắn cờ mây / bóng mây (`metadata_for_patches_with_snow_cloud_or_shadow.parquet`, cùng bản tải trên) | Kiểm tra trên mây thật (1 369 mẫu kiểm tra) | như trên |
| **6 cảnh Việt Nam** (Sông Hồng, Tây Nguyên, Đồng bằng sông Cửu Long; mỗi nơi một cảnh quang đãng + một cảnh nhiều mây) — Sentinel-2 L2A + Sentinel-1 RTC từ Microsoft Planetary Computer, miễn phí, không cần tài khoản | Đánh giá chuyển miền, sản phẩm | `scripts/fetch_scene_pc.py` (tham số từng cảnh: [REPRODUCE.md §5](docs/REPRODUCE.md#5-cảnh-thật-việt-nam-và-hệ-thống-chương-3)) |
| **ESA WorldCover 2021** (v200, 10 m) | Nhãn tham chiếu cho cảnh Việt Nam (8 nhóm) | `scripts/fetch_worldcover.py` |

Dữ liệu nằm **ngoài** repo, trong thư mục trỏ bởi biến môi trường `SPECTRALCLIP_DATA_DIR`. Mô tả kỹ thuật (toàn vẹn, ghép
cặp S1↔S2, thứ tự kênh, thống kê kênh, hiệu năng đọc): [docs/data/reben-s1-s2.md](docs/data/reben-s1-s2.md).

## 2. Cài đặt

Python ≥ 3.10. Huấn luyện / đánh giá cần GPU ≥ 24 GB; kiểm thử và chạy sản phẩm được trên CPU (chậm).

```bash
git clone https://github.com/vuminhduc11/spectralCLIP.git && cd spectralCLIP
python -m venv .venv && .venv\Scripts\activate           # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # hoặc /whl/cpu
pip install -r requirements.txt && pip install -e ".[dev]"
pytest -q -m "not slow and not data and not gpu"          # kiểm thử CPU, không cần dữ liệu
```

Biến môi trường, tải và kiểm tra dữ liệu: [docs/SETUP.md](docs/SETUP.md).

## 3. Tái lập thí nghiệm

Quy trình: dữ liệu thô → mảng đóng gói → huấn luyện từng ô thí nghiệm (mỗi ô sinh `summary.json` + điểm số từng mẫu) →
so sánh ghép cặp bootstrap → phán quyết giả thuyết. Hạt giống cố định; mặt nạ mây tất định.

| Bước | Lệnh chính | Kết quả |
|---|---|---|
| 0. Chuẩn bị dữ liệu | `verify_bigearthnet_v2.py`, `precompute_band_stats.py`, `pack_reben.py`, `cache_image_embeddings.py` | mảng đóng gói, nhúng ảnh tính sẵn |
| 1. Khối A – prompt, hàm mất mát | `zeroshot_eval.py`, `train_block_a.py --cell A6 --seed 0` | `paper/tables/{zeroshot,block_a,shift}/` |
| 2. Khối B–H – hợp nhất S1 + S2, mô hình cuối | `train_block_b.py --cell C1_ft` (mọi ô trong `configs/experiment/block_b.yaml`) | `paper/tables/block_{b..h}/` |
| 3. Phán quyết giả thuyết | `compare_runs.py`, `robustness_curve.py` | `paper/tables/hypotheses/` |
| 4. Cảnh Việt Nam | `fetch_scene_pc.py`, `eval_worldcover.py`, `adapt_worldcover.py` | `paper/tables/block_d/` |
| 5. Hình | `make_figures.py`, `plot_reben_stats.py` | `docs/data/figures/` |

Chạy thử nhanh một ô (cần dữ liệu đã đóng gói):
`python scripts/train_block_b.py --cell B3 --max-steps 50 --eval-limit 2000`.

Lệnh đầy đủ cho từng bảng, hình và giả thuyết: **[docs/REPRODUCE.md](docs/REPRODUCE.md)**. Mỗi script có docstring kèm
lệnh mẫu (`python scripts/<tên>.py --help`).

## 4. Chạy thử sản phẩm (SpectralCLIP Studio)

**Bước 1 – checkpoint.** Mô hình cuối không nằm trong git; tải từ bản phát hành
[v1.0](https://github.com/vuminhduc11/spectralCLIP/releases/tag/v1.0) về đúng chỗ và kiểm tra mã băm:

```bash
gh release download v1.0 -R vuminhduc11/spectralCLIP -p "*.ckpt.pt"     -D paper/tables/block_c
gh release download v1.0 -R vuminhduc11/spectralCLIP -p "vn_head_*.pt"  -D paper/tables/block_d
gh release download v1.0 -R vuminhduc11/spectralCLIP -p SHA256SUMS && sha256sum -c SHA256SUMS
```

Hoặc tự huấn luyện lại ([REPRODUCE.md §7](docs/REPRODUCE.md#7-tệp-cần-phát-hành-kèm-mã-nguồn-không-nằm-trong-git)):

| Tệp | Tự tạo lại bằng |
|---|---|
| `paper/tables/block_c/C1_ft.ckpt.pt` (mô hình S1 + S2) | `python scripts/train_block_b.py --cell C1_ft` |
| `paper/tables/block_c/R1_ft.ckpt.pt` (chỉ quang học) | `python scripts/train_block_b.py --cell R1_ft` |
| `paper/tables/block_d/vn_head_{C1_ft,R1_ft}.pt` (đầu 8 nhóm Việt Nam, tuỳ chọn) | `python scripts/adapt_worldcover.py --export` |

Ngưỡng theo lớp (`*.thresholds.json`) đã có trong git.

**Bước 2 – một cảnh để lập bản đồ** (Đồng bằng sông Cửu Long, mùa mưa nhiều mây):

```bash
python scripts/fetch_scene_pc.py --name mekong_cloudy --bbox 105.85 9.45 106.15 9.65 \
    --start 2024-08-27 --end 2024-08-27 --min-cloud 0 --max-cloud 100
```

**Bước 3 – chạy.** Dòng lệnh:

```bash
S=$SPECTRALCLIP_DATA_DIR/scenes/mekong_cloudy
python scripts/spectralclip_cli.py map --s1 $S/s1.tif --s2 $S/s2.tif --out map.geojson   # hoặc --out map.csv
python scripts/spectralclip_cli.py map --s1 $S/s1.tif --out map_radar.geojson            # chỉ radar
```

Hoặc giao diện web (Docker, GPU NVIDIA; máy chỉ có CPU: xoá khối `deploy:` trong `docker-compose.yml`):

```bash
echo SPECTRALCLIP_DATA_DIR=/duong/dan/du/lieu > .env
docker compose up -d --build                               # mở http://localhost:8080
```

Mở GeoJSON kết quả bằng QGIS hoặc trên trang Studio. Hướng dẫn CLI, REST API, chỉ mục tìm kiếm:
[docs/PRODUCT.md](docs/PRODUCT.md).

## 5. Bố cục

```
configs/      cấu hình thí nghiệm (khối A: experiment/block_a.yaml; khối B–H: experiment/block_b.yaml)
src/spectralclip/
  data/       bộ nạp reBEN (S2 12 kênh, S1 VV/VH dB), mảng đóng gói, mô phỏng mây
  models/     hợp nhất F1/F2/F3, nhánh radar, nạp MS-CLIP
  losses/     ASL, lề logit, CB, các hàm mất mát đối chứng
  prompts/    19 lớp reBEN, mô tả phổ, mẫu câu
  eval/       mAP vĩ mô/vi mô theo nhóm tần suất, bootstrap ghép cặp
  serve/      engine, đọc GeoTIFF, API — SpectralCLIP Studio
scripts/      tải dữ liệu, huấn luyện, đánh giá, so sánh, hình, CLI sản phẩm
backend/, frontend/, docker-compose.yml   triển khai Studio (FastAPI + nginx/Leaflet)
tests/        pytest
paper/tables/ kết quả dạng JSON (checkpoint, điểm số *.pt không nằm trong git)
docs/         tài liệu (bảng dưới)
```

## 6. Tài liệu

| Tệp | Nội dung |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | Cài môi trường, biến môi trường, tải và kiểm tra dữ liệu |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | Lệnh tái lập từng bảng, hình, giả thuyết của đề án |
| [docs/PRODUCT.md](docs/PRODUCT.md) | SpectralCLIP Studio: CLI, REST API, Docker |
| [docs/plan/gia-thuyet-va-thi-nghiem.md](docs/plan/gia-thuyet-va-thi-nghiem.md) | Sổ đăng ký 40 giả thuyết: tiêu chí, phán quyết, tệp nguồn |
| [docs/plan/mo-ta-bo-sung-vn-radar.md](docs/plan/mo-ta-bo-sung-vn-radar.md) | Mô tả lớp bổ sung (cảnh quan Việt Nam, radar) dùng ở khối H |
| [docs/data/](docs/data/) | Mô tả bộ dữ liệu, số đo phụ (`*.json`), hình của quyển (`figures/`) |
| [docs/references/references.bib](docs/references/references.bib) | Tài liệu tham khảo |

## Nguồn gốc

MS-CLIP (Marimo và cs., 2025) là xương sống và mốc so sánh; đề án **không** tự nhận là mô hình thị giác – ngôn ngữ đa phổ
đầu tiên.
