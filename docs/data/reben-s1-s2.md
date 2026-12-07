# Bộ dữ liệu BigEarthNet v2.0 (reBEN) — Sentinel-1 & Sentinel-2

> Mô tả kỹ thuật bộ dữ liệu dùng trong đề án: nguồn, kiểm tra toàn vẹn, ghép cặp S1↔S2, tiền xử lý, thống kê kênh,
> hiệu năng đọc. Mọi con số trích từ tệp JSON đầu ra của script — nguồn ghi ngay cạnh từng bảng để tra ngược.

---

## 1. Nguồn và dung lượng

BigEarthNet v2.0 (reBEN), Zenodo record [10891137](https://zenodo.org/records/10891137).
Tải 23/05/2026, giải nén 24/07/2026.

| File | Kích thước (byte) | MD5 (Zenodo) |
|---|---|---|
| `BigEarthNet-S1.tar.zst` | 54 439 153 171 | `a55eaa2cdf6a917e296bd6601ec1e348` |
| `BigEarthNet-S2.tar.zst` | 63 251 710 377 | `2245ed2d1a93f6ce637d839bc856396e` |
| `Reference_Maps.tar.zst` | 282 391 301 | `95d85a222fa983faddcac51a19f28917` |
| `metadata.parquet` | 3 616 349 | `55687065e77b6d0b0f1ff604a6e7b49c` |
| `metadata_for_patches_with_snow_cloud_or_shadow.parquet` | 710 162 | `fe31856f4986d446c9468b59d6387c91` |

Tổng ≈ 118 GB nén. Nguồn số: Zenodo API `https://zenodo.org/api/records/10891137`; giá trị đối
chiếu được nhúng trong `scripts/download_bigearthnet_v2.{ps1,sh}`.

Quy trình tải và giải nén: `scripts/download_bigearthnet_v2.ps1` (Windows) / `.sh` (Linux).
Script **luôn** đối chiếu kích thước trước khi giải nén — rẻ và bắt đúng lỗi hay gặp là tải đứt
giữa chừng. Đối chiếu MD5 là tuỳ chọn (`VERIFY_MD5=1`) vì phải đọc hết 118 GB.

## 2. Kiểm tra toàn vẹn

`scripts/verify_bigearthnet_v2.py` → `outputs/verify_reben_v2.json`, chạy 17/08/2026.

| | S1 | S2 |
|---|---|---|
| Patch kỳ vọng (từ `metadata.parquet`) | 480 038 | 480 038 |
| Thư mục patch tìm thấy trên đĩa | 549 488 | 549 488 |
| Thiếu hẳn | **0** | **0** |
| Thiếu tif lẻ (< 2 với S1, < 12 với S2) | **0** | **0** |
| Thời gian quét | 39 s | 6 895 s |

`ok: true`. Nguồn: `outputs/verify_reben_v2.json`.

Phương pháp: **một lượt `os.scandir` tuần tự** dựng tập tên patch rồi so hiệu với metadata. Cách
hiển nhiên hơn — `os.stat` từng patch được nêu tên trong metadata — đo được ~0,9 s/cặp trên ổ D:,
tức ~120 giờ cho 480 038 cặp. Quét theo thứ tự thư mục nhanh hơn khoảng bốn bậc độ lớn.

## 3. Cấu trúc và ghép cặp S1↔S2

```
bigearthnet_v2/
  BigEarthNet-S1/<tile>/<s1_name>/<s1_name>_{VV,VH}.tif
  BigEarthNet-S2/<tile>/<patch_id>/<patch_id>_{B01..B12}.tif
  Reference_Maps/<tile>/<patch_id>/<patch_id>_reference_map.tif
  metadata.parquet
  metadata_for_patches_with_snow_cloud_or_shadow.parquet
```

Tên thư mục tile suy ra từ tên patch: S2 bỏ 2 hậu tố cuối, S1 bỏ 3.

**Ghép cặp không cần dò tên.** `metadata.parquet` có sẵn cột `s1_name` cho mọi dòng
(**0 giá trị null** trên cả 480 038 dòng), ánh xạ 1–1 với `patch_id` của S2.

### Phân chia chính thức

| Split | Số patch |
|---|---|
| train | 237 871 |
| validation | 122 342 |
| test | 119 825 |
| **Tổng** | **480 038** |

Con số validation 122 342 khớp với tập full-val mà pha 1 đã dùng để báo cáo mọi kết quả.

### Patch mây và tuyết nằm ngoài split chính thức

Cả hai cột `contains_cloud_or_shadow` và `contains_seasonal_snow` trong `metadata.parquet`
**toàn `False`** — reBEN đã loại hết patch mây/tuyết khỏi split chính thức. Chúng được phát hành
riêng trong `metadata_for_patches_with_snow_cloud_or_shadow.parquet`: **69 450 patch**, cùng lược
đồ 8 cột, **có đầy đủ nhãn và cột `split`**.

```
480 038 (split chính thức) + 69 450 (mây/tuyết) = 549 488 = số thư mục patch trên đĩa ✓
```

**Quyết định (18/08): dùng cả mây thật lẫn mây mô phỏng.** Đường cong bền vững E4 sẽ có thêm một
điểm đánh giá trên 69 450 patch mây **thật** này, bên cạnh các mức che phủ mô phỏng
c ∈ {0; 0,25; 0,5; 0,75; 1,0}. Module `cloud_sim` (việc 3) vẫn cần vì mây thật không có núm chỉnh
mức che phủ, nhưng mây thật là bằng chứng mạnh hơn hẳn cho luận điểm ĐG3 — nó nằm trong phân phối
của chính bộ dữ liệu, không phải nhiễu do ta tự sinh.

Lưu ý khi thi hành: các patch này **không** nằm trong split chính thức, nên phải báo cáo tách
riêng khỏi các con số full-val 122 342 mẫu, không trộn lẫn.

## 4. Đặc tính Sentinel-1

**S1 của reBEN đã ở dạng dB.** Đọc trực tiếp file `.tif`: `float32`, σ⁰ theo decibel — **không**
phải công suất tuyến tính. Do đó pipeline **không có bước `10·log10`**; áp dụng nó sẽ là lấy log
của số âm. "Tiền xử lý dB" mà kế hoạch nêu rút gọn còn **clip + z-score**.

Dải giá trị đo trên các patch mẫu (nguồn: chú thích hình trong `docs/data/figures/samples/`):

| Patch | VV min / mean / max (dB) | VH min / mean / max (dB) |
|---|---|---|
| Thuần *Marine waters* | −38,63 / −25,42 / −18,12 | −41,14 / −31,99 / −25,10 |
| Thuần *Urban fabric* | −24,03 / −10,60 / **+10,09** | −32,58 / −15,85 / +5,22 |
| Rừng có mây | −24,60 / −9,11 / +1,53 | −36,40 / −14,85 / −5,95 |

### Thứ tự kênh đóng băng

`S1_BAND_ORDER = ("VV", "VH")`, khai báo trong `src/spectralclip/data/bigearthnet_v2.py`.

Lưu ý: xếp theo thứ tự chữ cái sẽ cho **VH trước VV** — đó là thứ tự mà torchgeo trả về. Thứ tự
của dự án là ngược lại và được test khẳng định (`test_s1_channel_order_is_vv_then_vh`).

S2 giữ nguyên 12 kênh đã đóng băng từ pha 1: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09,
B11, B12` (bỏ B10 cirrus).

### Ngưỡng clip

Kế hoạch đề xuất tạm VV ∈ [−25; 0] dB và VH ∈ [−30; −5] dB. **Số đo cho thấy hai ngưỡng này quá
hẹp ở cả hai đầu**: nước biển xuống dưới −38 dB (VV) và −41 dB (VH), tức toàn bộ patch nước nằm
dưới cận dưới và sẽ bị ép thành hằng số; đô thị lên tới +10 dB (VV) do phản xạ góc từ công trình,
vượt cận trên.

→ Ngưỡng chính thức đã được chốt ở **việc nhỏ C3** theo phân vị đo trên tập train:
VV [−31,1523; −1,5820] và VH [−35,0195; −8,4961] (p0,5 / p99,5). Số đo đầy đủ ở **mục 9**;
giá trị đang dùng nằm trong `configs/data/bigearthnet_v2_mm.yaml`.

## 5. Bẫy kỹ thuật: torchgeo cắt cụt Sentinel-1

`torchgeo/datasets/bigearthnet.py:806` đọc **mọi** băng với `out_dtype='int32'`. Vô hại với S2
(vốn là DN int16), nhưng với S1 float32 thì nó **cắt cụt phần thập phân**: −16,3912 → −16, ép dải
động ~30 dB xuống ~30 mức rời rạc.

Dự án **không** dùng `BigEarthNetV2(bands='all')`. Thay vào đó `ReBENMultiModalDataset` trong
`src/spectralclip/data/bigearthnet_v2.py` đọc thẳng bằng rasterio ở `float32`, đồng thời bỏ luôn
việc đọc `Reference_Maps` (không dùng khi huấn luyện — tiết kiệm 1 trong 15 lượt mở GeoTIFF mỗi
mẫu) và cố định thứ tự kênh.

Test hồi quy `test_s1_keeps_fractional_db_values` trong `tests/test_bigearthnet_s1.py` là chốt
chặn duy nhất bắt được lỗi này nếu ai gỡ workaround.

Đường **S2-only vẫn dùng torchgeo** nguyên vẹn, để số liệu pha 1 tái lập được.

## 6. Đồng đăng ký S1↔S2: đạt

Kiểm bằng mắt trên patch `S2B_MSIL2A_20170930T095019_N9999_R079_T34UEG_09_25` (thuần *Urban
fabric*): mảng công viên tối trong ảnh S2 màu thật hiện đúng vị trí và đúng hình dạng ở cả ba
panel S1 (VV, VH, tổ hợp màu); lưới đường phố trùng khít trên lưới 120×120. Không phát hiện lệch.

Đây là giả định nền của mọi cơ chế hợp nhất trong pha 2, nên được kiểm **trước** khi viết bộ nạp
dữ liệu chứ không phải khi huấn luyện.

Hình: `docs/data/figures/samples/16_S2B_MSIL2A_20170930T095019_N9999_R079_T34UEG_09_25.png`.

## 7. Hình minh họa

`scripts/preview_reben_sample.py` sinh 17 hình, mỗi hình 6 panel cho một patch: S2 màu thật · S2
giả màu NIR · S1 VV · S1 VH · S1 tổ hợp màu (VV, VH, VV−VH) · bản đồ CORINE 19 lớp kèm chú giải.
Danh sách patch đã chọn ghi trong `docs/data/figures/samples/selection.json` để tái lập.

Mẫu được chọn **có chủ đích**: 3 patch mỗi nhóm head/medium/tail (dùng lại `head_tail_split` của
pha 1), 3 patch mây, 2 patch tuyết, và 3 patch thuần một lớp (nước biển / đô thị / rừng lá kim).

Bảng màu 19 lớp lấy từ `torchgeo.datasets.BigEarthNetV2.clc_colors`; thứ tự khoá của nó khớp
**1–1** với `REBEN_CLASS_NAMES` của dự án, và script có `assert` khẳng định điều đó — nếu torchgeo
đổi thứ tự, mọi bản đồ sẽ tô sai màu mà không báo lỗi.

**Hình dùng được luôn cho Chương 3:** patch
`12_S2A_MSIL2A_20170701T093031_N9999_R136_T35VPK_83_68.png` cho thấy mây trắng che khoảng 40 %
ảnh S2 trong khi S1 giữ nguyên kết cấu rừng — chính là luận điểm của đóng góp ĐG3.

### Lưu ý về cách hiển thị

Bản đầu dùng giãn phân vị 2–98 % cho S2 và cho ra **nhiễu màu** trên mặt biển: khi cả patch gần
như phẳng, phép giãn khuếch đại nhiễu cảm biến lên toàn dải. Bản hiện tại dùng **thang phản xạ cố
định** (DN/10000, trần 0,30 cho màu thật và 0,45 cho giả màu NIR), giữ cảnh phẳng phẳng và cho
phép so sánh giữa các patch.

## 8. Hiệu năng I/O

Ổ chứa dữ liệu (D:) chậm ở truy cập ngẫu nhiên: spot-check đo ~0,9 s cho mỗi cặp patch khi máy
đang bận. Điều này định hình hai quyết định:

- Kiểm toàn vẹn quét tuần tự thay vì stat từng patch (mục 2).
- `ReBENMultiModalDataset` bỏ đọc `Reference_Maps`, còn 14 thay vì 15 lượt mở GeoTIFF mỗi mẫu.

Throughput thực của bộ nạp dữ liệu được đo trong lượt band-stats và ghi vào trường
`throughput_patches_per_second` của `src/spectralclip/data/_band_stats_bigearthnet_v2*.json`.
Nếu tốc độ quá thấp thì việc nhỏ E1 quyết định có đóng gói lại dữ liệu thành shard hay không.

## 9. Thống kê per-band

`scripts/precompute_band_stats.py` tích luỹ **histogram** per-channel (2048 bin) chứ không chạy
Welford. Cùng một lượt quét nhưng cho thêm phân vị — thứ cần để chốt ngưỡng clip — và cho phép
tính lại mean/std dưới **bất kỳ** ngưỡng clip nào mà không phải đọc lại dữ liệu. S1 và S2 tích luỹ
chung trong một lượt `bands="all"`.

Mẫu: **20 000 patch train lấy ngẫu nhiên có seed** (fraction 0,0841), **287 998 878 pixel mỗi kênh**.
Nguồn: `src/spectralclip/data/_band_stats_bigearthnet_v2_s1.json` và
`_band_stats_bigearthnet_v2.json`.

### Sentinel-1 (dB)

| Kênh | min | p0,5 | p1 | trung vị | p99 | p99,5 | max | mean | std |
|---|---|---|---|---|---|---|---|---|---|
| VV | −57,56 | −31,15 | −29,47 | −11,74 | −3,26 | −1,58 | +33,15 | −12,626 | 5,131 |
| VH | −63,06 | −35,02 | −33,77 | −18,11 | −9,75 | −8,50 | +26,11 | −19,335 | 5,594 |

**Ngưỡng clip đã chốt: p0,5 / p99,5** — VV [−31,1523; −1,5820], VH [−35,0195; −8,4961].
Thống kê sau clip (giá trị đang dùng trong `configs/data/bigearthnet_v2_mm.yaml`):

| Kênh | mean sau clip | std sau clip |
|---|---|---|
| VV | −12,6300 | 5,0556 |
| VH | −19,3371 | 5,5409 |

Vì sao chọn p0,5/p99,5 mà không phải p1/p99 hay p2/p98 — cả ba đều có trong file JSON: với SAR,
**hai đuôi là tín hiệu lớp chứ không phải nhiễu**. Nước mở nằm quanh −31 dB VV, phản xạ góc từ
công trình đô thị vượt −2 dB. Ngưỡng chặt hơn sẽ ép phẳng đúng những lớp mà nhánh S1 sinh ra để
phân biệt. p0,5/p99,5 vẫn cắt được outlier thật, vốn lên tới +33 dB.

So với ngưỡng dự kiến trong kế hoạch (VV [−25; 0], VH [−30; −5]): hơn 1 % pixel VV nằm dưới
−29,5 dB và hơn 1 % pixel VH dưới −33,8 dB, nên ngưỡng cũ sẽ ép một patch nước thuần thành hằng số.
Hình `docs/data/figures/s1_histogram.png` vẽ cả hai để đối chiếu.

### Sentinel-2 (DN, mức L2A)

| Kênh | min | mean | std | p1 | p99 | max |
|---|---|---|---|---|---|---|
| B01 | 1 | 358,3 | 552,6 | 4,9 | 2 895,5 | 13 179 |
| B02 | 1 | 436,1 | 592,6 | 4,9 | 2 768,6 | 20 688 |
| B03 | 1 | 612,0 | 590,0 | 24,4 | 2 641,6 | 19 008 |
| B04 | 1 | 586,4 | 673,6 | 4,9 | 2 856,4 | 17 936 |
| B05 | 1 | 941,5 | 716,7 | 4,9 | 3 159,2 | 16 667 |
| B06 | 1 | 1 771,2 | 1 081,8 | 4,9 | 4 311,5 | 16 433 |
| B07 | 1 | 2 051,8 | 1 258,0 | 4,9 | 5 141,6 | 16 270 |
| B08 | 1 | 2 195,6 | 1 366,9 | 4,9 | 5 512,7 | 16 496 |
| B8A | 1 | 2 237,8 | 1 339,6 | 4,9 | 5 385,7 | 16 098 |
| B09 | 1 | 2 243,9 | 1 293,8 | 4,9 | 5 180,7 | 14 895 |
| B11 | 1 | 1 570,9 | 1 061,4 | 4,9 | 4 340,8 | 15 403 |
| B12 | 1 | 999,5 | 804,5 | 4,9 | 3 335,0 | 15 264 |

**Đã áp dụng cho pha 2 (quyết định 18/08).** Kế hoạch yêu cầu "không dùng hằng số vay mượn", nên
đường đa nguồn (`bands="all"`) chuẩn hóa bằng chính bảng trên — hằng số
`BIGEARTHNET_S2_MEAN_REBEN` / `_STD_REBEN` trong `transforms.py`, ghi tường minh trong
`configs/data/bigearthnet_v2_mm.yaml`.

**Pha 1 giữ nguyên hằng số cũ.** Đường `bands="s2"` vẫn dùng hằng số BigEarthNet v1 (Sumbul 2019)
vì mọi kết quả đã công bố được tạo ra với chúng; đổi sẽ làm số liệu trong bài báo không tái lập
được. Hai test khẳng định đúng đường nào dùng bộ nào
(`test_multimodal_path_uses_measured_reben_statistics`,
`test_sentinel2_only_path_keeps_the_phase1_constants`).

Chênh lệch giữa hai bộ nhỏ hơn dự kiến — **mean lệch 1–5 %, std lệch 1–3 %** (lớn nhất là B01:
340,77 → 358,28, tức +5,1 %). Hợp lý vì BEN v1 và reBEN dùng chung ảnh gốc, chỉ khác tập patch và
nhãn. Nghĩa là việc đổi sang số đo thật vừa đúng nguyên tắc, vừa không phá tính so sánh được giữa
kết quả pha 1 và pha 2.

### Hạn chế đã biết của phép đo

- Histogram S1 có miền [−60; +20] dB và S2 có miền [0; 20 000] DN. Vài giá trị cực trị nằm ngoài
  (VV đạt +33,1 dB; B02 đạt 20 688 DN) và bị `torch.histc` bỏ qua. Ảnh hưởng lên mean/std là dưới
  mức nhiễu: các giá trị này chiếm phần triệu của 288 triệu pixel, và với S1 thì chúng nằm ngoài
  ngưỡng clip nên đằng nào cũng bị kẹp về biên.
- Phân vị p1 của hầu hết kênh S2 rơi đúng vào bin đầu tiên (4,88 DN = tâm bin 0), nên độ phân giải
  ở đuôi trái của S2 chỉ tới ~9,8 DN. Không ảnh hưởng gì vì S2 không được clip.

### Throughput

| Lượt | patch/s | Thời gian | Ghi chú |
|---|---|---|---|
| Lần 1 — nguội | **7,17** | 2 790 s | 8 worker, 20 000 patch |
| Lần 2 — cùng 20 000 patch | **24,6** | 813 s | **nhanh gấp 3,4×** nhờ page cache |

Hai lượt cho thống kê **trùng khít từng chữ số** (VV mean −12,626, std 5,131), xác nhận phép
lấy mẫu có seed là tất định.

Chênh lệch này quyết định tính khả thi của lịch. Quy ra một epoch train (237 871 patch):

| | patch/s | Một epoch | 23 epoch (E5) |
|---|---|---|---|
| Nguội | 7,17 | 9,2 giờ | ~8,8 ngày |
| Ấm (page cache) | 24,6 | **2,7 giờ** | **~2,6 ngày** |

Ngân sách kế hoạch cho E5 là 2,5–4 ngày, tức **vừa khít ở trạng thái ấm**. Máy có 256 GB RAM so
với ~176 GB dữ liệu giải nén, nên từ epoch thứ hai trở đi phần lớn dataset nằm trong page cache.
Đây là căn cứ để giữ dữ liệu trên ổ HDD thay vì chuyển sang SSD. Xem thêm mục 8.
