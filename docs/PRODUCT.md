# SpectralCLIP Studio — hướng dẫn sử dụng sản phẩm

Studio đưa mô hình cuối của đề án vào sử dụng: nhận ảnh Sentinel-1 và / hoặc Sentinel-2 dạng GeoTIFF, chia thành ô
120 × 120 px, phân lớp đa nhãn từng ô và trả về bản đồ có toạ độ (GeoJSON, CSV) để mở trong QGIS hay trên trình duyệt.

| Đầu vào | Mô hình dùng | Ghi chú |
|---|---|---|
| S1 + S2 | `C1_ft` (hợp nhất) | Mặc định; bền vững khi S2 bị mây che |
| Chỉ S1 | `C1_ft`, nhánh radar | Vẫn ra bản đồ khi không có ảnh quang học |
| Chỉ S2 | `R1_ft` (chỉ quang học) | Không bền vững với mây; ô nhiều mây được gắn cờ theo ước lượng mây ĉ |

Nhãn đầu ra: 19 lớp reBEN, hoặc 8 nhóm WorldCover với tên tiếng Việt khi nạp đầu Việt Nam (`vn_head_*.pt`).
Ngoài ra có **truy vấn không cần huấn luyện** (zero-shot): gõ một mô tả tự do, Studio tô mức tương đồng của từng ô với
câu đó (giả thuyết H39).

## Kiến trúc

```
spectralclip.serve.engine   SpectralCLIPEngine: nạp checkpoint + ngưỡng theo lớp, phân lớp, nhúng ảnh / văn bản
spectralclip.serve.geotiff  đọc, cắt ô, gắn toạ độ GeoTIFF S1 / S2 -> GeoJSON
spectralclip.serve.index    chỉ mục tìm kiếm (nhúng + ảnh xem trước + nhãn)
spectralclip.serve.api      dịch vụ REST (FastAPI)
scripts/spectralclip_cli.py dòng lệnh: calibrate | build-index | classify | map | search
frontend/                   giao diện web (nginx + Leaflet), chuyển tiếp /api tới backend
docker-compose.yml          backend (mô hình) + frontend, chạy bằng một lệnh
```

## 1. Chuẩn bị

| Tệp | Bắt buộc | Nguồn |
|---|---|---|
| `paper/tables/block_c/C1_ft.ckpt.pt` | có | [bản phát hành v1.0](https://github.com/vuminhduc11/spectralCLIP/releases/tag/v1.0) (lệnh tải: README mục 4) hoặc `train_block_b.py --cell C1_ft` |
| `paper/tables/block_c/C1_ft.thresholds.json` | có | có sẵn trong git (tạo lại: `spectralclip_cli.py calibrate --limit 20000`) |
| `paper/tables/block_c/R1_ft.ckpt.pt`, `R1_ft.thresholds.json` | khi chỉ có S2 | như trên, `--cell R1_ft` |
| `paper/tables/block_d/vn_head_{C1_ft,R1_ft}.pt` | khi dùng nhãn Việt Nam | bản phát hành hoặc `adapt_worldcover.py --export` |
| `archive/<tên>/` | khi dùng tìm kiếm | `spectralclip_cli.py build-index` (mục 2) |

Cảnh để lập bản đồ: `scripts/fetch_scene_pc.py` (tham số 6 cảnh Việt Nam: [REPRODUCE.md §5](REPRODUCE.md)) ghi
`s1.tif` (VV, VH, dB), `s2.tif` (12 kênh B01…B12, bỏ B10) vào `$SPECTRALCLIP_DATA_DIR/scenes/<tên>/`.
GeoTIFF tự chuẩn bị cần đúng thứ tự kênh này.

## 2. Dòng lệnh

```bash
S=$SPECTRALCLIP_DATA_DIR/scenes/mekong_cloudy

# Bản đồ lớp phủ từ GeoTIFF
python scripts/spectralclip_cli.py map --s1 $S/s1.tif --s2 $S/s2.tif --out map.geojson      # hoặc --out map.csv
python scripts/spectralclip_cli.py map --s1 $S/s1.tif --out map_radar.geojson               # chỉ radar
python scripts/spectralclip_cli.py map --s1 $S/s1.tif --s2 $S/s2.tif \
    --head paper/tables/block_d/vn_head_C1_ft.pt --out map_vn.geojson                       # 8 nhóm, tên tiếng Việt

# Phân lớp patch .npy (14 kênh = 12 S2 + VV, VH; hoặc 2 kênh radar)
python scripts/spectralclip_cli.py classify --inputs p1.npy p2.npy --out predictions.csv
python scripts/spectralclip_cli.py classify --from-dataset 100 --out predictions.csv       # 100 patch kiểm định reBEN

# Chỉ mục tìm kiếm và tìm kiếm bằng văn bản tự do
python scripts/spectralclip_cli.py build-index --source reben --limit 1500 --out archive/reben
python scripts/spectralclip_cli.py build-index --source vn --head paper/tables/block_d/vn_head_C1_ft.pt --out archive/vn
python scripts/spectralclip_cli.py search --index archive/reben --query "coastal wetland near the sea"
```

Mọi lệnh nhận `--ckpt` / `--cell` để đổi mô hình (mặc định `C1_ft`); `--threshold` thay ngưỡng theo lớp bằng một ngưỡng
chung. `--help` của từng lệnh liệt kê đủ tham số.

## 3. Giao diện web (Docker)

```bash
echo SPECTRALCLIP_DATA_DIR=/duong/dan/du/lieu > .env
docker compose up -d --build
```

Mở **http://localhost:8080**. Cần GPU NVIDIA + NVIDIA Container Toolkit; máy chỉ có CPU thì xoá khối `deploy:` của
backend trong `docker-compose.yml`. Compose gắn chỉ-đọc `paper/tables/block_c`, `paper/tables/block_d`, `archive/` và
`$SPECTRALCLIP_DATA_DIR/{scenes,demo}`; trọng số MS-CLIP tải một lần vào volume `hf-cache`.

Trên giao diện: chọn cảnh có sẵn trên máy chủ (thư mục `scenes/`, `demo/`) hoặc tải GeoTIFF lên → xem bản đồ, bật / tắt
lớp, xem nhãn từng ô → xuất GeoJSON / CSV → gõ truy vấn tự do để tô mức tương đồng.

Biến môi trường của backend:

| Biến | Mặc định (Compose) |
|---|---|
| `SPECTRALCLIP_CKPT`, `SPECTRALCLIP_CELL` | `paper/tables/block_c/C1_ft.ckpt.pt`, `C1_ft` |
| `SPECTRALCLIP_CKPT_OPTICAL` | `paper/tables/block_c/R1_ft.ckpt.pt` |
| `SPECTRALCLIP_HEAD` | `paper/tables/block_d/vn_head_C1_ft.pt`; để trống → 19 lớp reBEN |
| `SPECTRALCLIP_INDEX` | `archive/reben,archive/vn` (thư mục không có thì bỏ qua) |
| `SPECTRALCLIP_SCENES` | `/data` |

## 4. REST API

Không dùng Docker: `uvicorn spectralclip.serve.api:app --host 0.0.0.0 --port 8000` (cùng các biến môi trường trên).

| Endpoint | Phương thức | Mô tả |
|---|---|---|
| `/health` | GET | Trạng thái dịch vụ, mô hình đã nạp |
| `/classes` | GET | Tên các lớp đầu ra |
| `/classify` | POST | Tải lên patch `.npy` (14 hoặc 2 kênh) → nhãn đa nhãn |
| `/ingest-geotiff` | POST | Tải lên `s1` và / hoặc `s2` (GeoTIFF) → GeoJSON có `meta.scene_id` |
| `/scenes` | GET | Cảnh có sẵn trên máy chủ |
| `/map-scene` | POST | `{"name": "scenes/mekong_cloudy", "use_s1": true, "use_s2": true}` → GeoJSON (cảnh lớn, không cần tải lên) |
| `/query` | POST | `{"scene_id": "...", "query": "..."}` → độ tương đồng từng ô với câu truy vấn |
| `/archives` | GET | Các chỉ mục tìm kiếm đã nạp |
| `/search` | POST | `{"query": "...", "topk": 12, "archive": "reben"}` → patch xếp hạng |
| `/preview/{archive}/{patch_id}` | GET | Ảnh xem trước RGB của patch trong chỉ mục |

```bash
curl -s -F s1=@$S/s1.tif -F s2=@$S/s2.tif localhost:8000/ingest-geotiff > map.geojson
curl -s localhost:8000/map-scene -H 'Content-Type: application/json' -d '{"name":"scenes/mekong_cloudy"}'
```

## Ghi chú

- Thứ tự kênh cố định: S2 `B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12`; S1 `VV, VH` ở dB.
- Cảnh Việt Nam lấy S1 RTC (γ⁰) trong khi reBEN dùng σ⁰: có lệch miền nhỏ ngoài lệch địa lý (ghi trong `meta.json`).
- Chỉ mục `archive/` không nằm trong git; tạo lại bằng `build-index`.
