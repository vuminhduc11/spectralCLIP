# Cài đặt môi trường và dữ liệu

| | Tối thiểu (kiểm thử, chạy sản phẩm) | Tái lập thí nghiệm (cấu hình đã dùng) |
|---|---|---|
| Phần cứng | CPU, 16 GB RAM | GPU 24 GB (RTX 4500 Ada), 256 GB RAM, ≥ 1 TB trống |
| Hệ điều hành | Linux / Windows | Windows 11 |
| PyTorch | bánh xe CPU | CUDA `cu124` |
| Dữ liệu | không cần (sản phẩm: một cảnh vài trăm MB) | BigEarthNet v2.0 đầy đủ (118 GB nén) |

Lệnh có chú thích `# workstation` trong `scripts/` cần GPU và dữ liệu đầy đủ.

## 1. Clone và tạo venv

```bash
git clone https://github.com/vuminhduc11/spectralCLIP.git
cd spectralCLIP
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip wheel setuptools
```

## 2. Cài PyTorch và dự án

```bash
# CPU
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
# GPU — khớp CUDA của máy (dòng "CUDA Version" của nvidia-smi)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
pip install -e ".[dev]"
```

Trọng số MS-CLIP tải tự động từ Hugging Face ở lần chạy đầu (bộ đệm `~/.cache/huggingface`).

## 3. Biến môi trường

Dữ liệu nằm **ngoài** repo. Mọi script và cấu hình đọc vị trí dữ liệu từ `SPECTRALCLIP_DATA_DIR`:

```bash
export SPECTRALCLIP_DATA_DIR=$HOME/spectralclip_data          # Linux (ghi vào ~/.bashrc)
mkdir -p "$SPECTRALCLIP_DATA_DIR"
```

```powershell
setx SPECTRALCLIP_DATA_DIR "D:\spectralclip_data"              # Windows, mở lại terminal sau khi chạy
```

Docker Compose đọc cùng biến từ tệp `.env` ở gốc repo (`SPECTRALCLIP_DATA_DIR=...`). Biến của shell **ghi đè** `.env`.

> **Kiểm tra:** `python -c "import os;print(os.environ['SPECTRALCLIP_DATA_DIR'])"` phải trỏ tới thư mục **có thật**.

Cấu trúc sau khi chuẩn bị xong:

```
$SPECTRALCLIP_DATA_DIR/
  bigearthnet_v2/          reBEN giải nén (S1, S2, metadata*.parquet)
  bigearthnet_v2_packed/   mảng đóng gói (scripts/pack_reben.py)
  embeddings/              nhúng MS-CLIP tính sẵn cho khối A (scripts/cache_image_embeddings.py)
  scenes/<tên>/            cảnh thật s1.tif, s2.tif, scl.tif, meta.json (scripts/fetch_scene_pc.py)
```

## 4. Tải và kiểm tra dữ liệu reBEN

```bash
bash scripts/download_bigearthnet_v2.sh        # Windows: scripts\download_bigearthnet_v2.ps1
```

Script kéo về từ [Zenodo 10891137](https://zenodo.org/records/10891137) (118 GB), **đối chiếu kích thước** từng tệp với
Zenodo trước khi giải nén và dùng `curl -C -` để tải tiếp khi đứt. Đối chiếu **MD5** là tuỳ chọn vì phải đọc hết 118 GB:

```bash
VERIFY_MD5=1 bash scripts/download_bigearthnet_v2.sh    # Windows: $env:VERIFY_MD5 = '1'
```

Kiểm tra toàn vẹn cây thư mục (đối chiếu với `metadata.parquet`):

```bash
python scripts/verify_bigearthnet_v2.py --out outputs/verify_reben_v2.json
```

Thống kê kênh đã có sẵn trong `src/spectralclip/data/_band_stats_bigearthnet_v2{,_s1}.json`; tính lại (tuỳ chọn):

```bash
python scripts/precompute_band_stats.py --data-root "$SPECTRALCLIP_DATA_DIR/bigearthnet_v2" \
    --out-dir src/spectralclip/data --max-patches 20000
```

Các bước tiếp theo (đóng gói, nhúng tính sẵn, huấn luyện): [REPRODUCE.md](REPRODUCE.md).

## 5. Kiểm tra môi trường

```bash
pytest -q -m "not slow and not data and not gpu"     # không cần dữ liệu
python -c "import torch; print(torch.cuda.is_available())"
```

Chạy mô hình đã huấn luyện như một sản phẩm (CLI / REST API / Docker): [PRODUCT.md](PRODUCT.md).
