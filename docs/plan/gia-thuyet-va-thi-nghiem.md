# ĐĂNG KÝ GIẢ THUYẾT VÀ THIẾT KẾ THÍ NGHIỆM

| | |
|---|---|
| Ngày đăng ký | **05/10/2026** — trước khi chạy bất kỳ thí nghiệm nào dưới đây |
| Nguyên tắc | Coi như chưa có con số nào. Mọi thành phần của mô hình là **giả thuyết** cho tới khi số đo theo giao thức mục 1 xác nhận hoặc bác bỏ |
| Quan hệ với khoá luận | Mục 2 → bảng ở **2.1.3** (thành phần ↔ giả thuyết ↔ thí nghiệm). Cột "Phán quyết" → bảng ở **3.9.3** và **3.12.1** |
| Quy tắc sửa | Ngưỡng và tiêu chí **không được sửa sau khi đã thấy kết quả**. Mọi thay đổi ghi vào mục 6 kèm ngày và lý do |

---

## 1. Giao thức đo và quy tắc ra quyết định

**Đo.** Bóc tách và chọn cấu hình: tập validation chính thức reBEN, **đủ 122 342 mẫu**,
`scripts/eval_full_val.py`. **Phán quyết cuối** (MT1–MT3 cho mô hình cuối C1 so với R1, và H14)
đánh giá **một lần** trên tập test (119 825 mẫu) sau khi cấu hình đã chốt — đúng quy ước ở mục 1.4.5e
chương 1. Val đã dùng để chọn cấu hình nên số trên val của mô hình cuối có thiên lệch lạc quan.
Mỗi lượt đánh giá lưu điểm số từng mẫu (`*.scores.pt`) để so sánh ghép cặp bằng
`scripts/compare_runs.py`.

**Chỉ số.** mAP macro (chính), mAP micro, mAP theo nhóm head / medium / tail (4 / 11 / 4 lớp, chia
theo tần suất trên tập train, `head_tail_split(0.2, 0.2)`). Bền vững: R(c) = mAP(c) / mAP(0),
AURC = diện tích dưới đường R(c) theo quy tắc hình thang trên c ∈ {0; 0,25; 0,5; 0,75; 1,0}, R(0) = 1 — đúng định nghĩa (1.139) mục 1.12.9.

**So sánh hai cấu hình A, B.** Bootstrap ghép cặp **theo khối địa lý** (khối = ô lưới MGRS của
Sentinel-2, ví dụ T33UUP; lấy lại cả khối để tôn trọng tương quan không gian, 1.4.5d, 1.12.10),
1 000 lần, cùng tập khối cho A và B → Δ = B − A, khoảng tin cậy 95 % [Δ_lo, Δ_hi] và trị số p
bootstrap. Khối A chạy **3 seed**; trong mỗi lần lấy lại, mỗi chỉ số được tính riêng cho từng seed rồi lấy
trung bình (so sánh hiệu năng trung bình của *quy trình huấn luyện*, không phải của một mô hình gộp),
và báo kèm trung bình ± độ lệch chuẩn giữa các seed. **Holm** hiệu chỉnh trên từng họ giả thuyết (họ A: H1–H6, H15–H20;
họ B: H0, H7–H14, H21, H22) ở mức 0,05.

| Phát biểu | Điều kiện |
|---|---|
| "B **tốt hơn** A" | Δ_lo > 0 |
| "B **không kém** A" (non-inferiority) | Δ_lo > −0,005 |
| "B **kém hơn** A" | Δ_hi < 0 |
| Còn lại | **Chưa đủ bằng chứng** — không kết luận theo hướng nào |

**Phán quyết cho mỗi giả thuyết:** *Chấp nhận* / *Bác bỏ* / *Chưa đủ bằng chứng*. Kết quả bác bỏ
được báo cáo đầy đủ như kết quả chấp nhận.

**Giới hạn đã biết trước (ghi vào 3.12.4):**
- Khối A: bộ mã hoá ảnh đóng băng, không tăng cường ảnh → nhúng ảnh tính **một lần** và lưu lại; mọi
  cấu hình khối A huấn luyện trên **100 % train** với 3 seed. Khối B có tăng cường mây nên không dùng
  được cách này: chạy ở 10 % train, **một seed** — bootstrap khi đó chỉ đo bất định do mẫu đánh giá,
  không đo bất định do huấn luyện.
- Nhóm tail chỉ có 4 lớp → mAP tail dao động lớn; khoảng tin cậy sẽ rộng, đó là thông tin thật.
- Kết luận khối B là kết luận *ở chế độ 10 %*; mốc S2-only cho khối B là A6 huấn luyện lại ở 10 %.

---

## 2. Danh mục thí nghiệm

Quy ước chung: xương sống MS-CLIP ViT-B/16, 10 kênh S2 (bỏ B01, B09); seed = 0; `fraction=0.1`,
5 epoch, trừ khi ghi khác. "Chỉ đánh giá" = không huấn luyện.

### Khối A — nguồn quang học đơn lẻ (ĐG1, ĐG2)

| Mã | Cấu hình | Loại |
|---|---|---|
| A0 | MS-CLIP zero-shot, bộ 50 câu mẫu gốc của MS-CLIP gộp theo (1.75) — mốc giao thức (1.8.1) | Chỉ đánh giá |
| A0b | MS-CLIP zero-shot, khung câu "A Sentinel-2 image of {lớp}." — cùng khung với A1, không mô tả | Chỉ đánh giá |
| A1 | MS-CLIP zero-shot, khung câu + 3 câu mô tả cơ chế phổ của lớp (`MECHANISM_DESCRIPTIONS`, theo Bảng 1.9, 1.10), gộp theo (1.75) | Chỉ đánh giá |
| A2 | Như A1 nhưng mỗi lớp nhận bộ câu của lớp khác (hoán vị vòng 7/19, không điểm bất động) | Chỉ đánh giá |
| A3 | Ngữ cảnh học được theo lớp, khởi tạo trung tính, **không** mô tả phổ; BCE (sigmoid đa nhãn, cấu hình nền theo 1.6.3, 1.12.8) | Huấn luyện |
| A4 | Ngữ cảnh học được + mô tả phổ; BCE | Huấn luyện |
| A5 | A4 + ASL (γ⁻ = 4, clip = 0,05) | Huấn luyện |
| A6 | A5 + lề logit dương theo tần suất lớp (hệ số 0,5) | Huấn luyện |
| A7 | A4 + lề dương (BCE + lề, **không** ASL) — nhân tố thứ ba của bóc tách 2 × 2 (ASL × lề), 3.4.1 | Huấn luyện |
| A8 | A6 với lề áp **hai phía** (cả mục âm), hệ số 0,5 | Huấn luyện |
| A9 | A6 với hệ số lề ∈ {0,25; 1,0} (A6 là 0,5) | Huấn luyện (2 cấu hình) |
| A10 | A6 + tái trọng số Class-Balanced (β = 0,9999) | Huấn luyện |
| A11 | A6 + nhiệt độ riêng theo lớp | Huấn luyện |
| A12 | Prompt của A6, mất mát thay bằng Focal (γ = 2) | Huấn luyện |
| A13 | Prompt của A6, mất mát thay bằng DB-Focal | Huấn luyện |
| A14 | Prompt của A6, mất mát thay bằng LM-CLIP | Huấn luyện |
| A15 | A6 khi **7 kênh ngoài RGB** (B05–B12) được thay bằng giá trị trung bình kênh — cô lập đóng góp thông tin phổ trong cùng một mô hình; kèm A0 với cùng phép che | Chỉ đánh giá |
| A16 | GeoRSCLIP (chỉ RGB) zero-shot, prompt tên lớp trần — mốc tham chiếu ngoài | Chỉ đánh giá |
| R1 | Cấu hình A6 trên 100 % train, backbone đóng băng (Stage-1) — mốc S2-only cho mô hình cuối | Huấn luyện |
| R2 | (nếu kịp) R1 + tinh chỉnh lớp nhúng 10 kênh (Stage-2) | Huấn luyện |

### Khối B — đa nguồn và bền vững với mây (ĐG3)

| Mã | Cấu hình | Loại |
|---|---|---|
| B0 | A6 (S2-only) dưới mây mô phỏng c ∈ {0; 0,25; 0,5; 0,75; 1,0} + trên patch mây thật | Chỉ đánh giá |
| B1 | S1-only, bộ mã hoá phương án A (ViT sao từ MS-CLIP, conv1 2 kênh khởi tạo ấm) | Huấn luyện |
| B2 | F1 — hợp nhất sớm (12 kênh vào một conv1) | Huấn luyện |
| B3 | F3 — hợp nhất muộn có cổng, p = 0, không tăng cường mây | Huấn luyện |
| B4 | F3, p = 0,25, **có** tăng cường mây (q = 0,3, c ~ U(0,1; 0,9)) | Huấn luyện |
| B5 | F3, p = 0,25, không tăng cường mây | Huấn luyện |
| B6 | F3, p = 0, có tăng cường mây | Huấn luyện |
| B9 | F3, p = 0,5, có tăng cường mây — điểm thứ ba của đường đánh đổi theo p (1.11.3) | Huấn luyện |
| B10 | F2 — hợp nhất giữa: hai dòng token riêng tới khối k = 8, sau đó chú ý chéo hai chiều + cổng học được; bộ mã hoá S1 phương án A; p = 0, không tăng cường mây (cùng điều kiện B2, B3) | Huấn luyện |
| B11 | F3 với bộ mã hoá S1 **phương án B**: bộ mã hoá SAR tiền huấn luyện của CROMA + lớp chiếu tuyến tính về 512 chiều; p = 0, không tăng cường mây (so với B3) | Huấn luyện |
| B12 | S1-only với bộ mã hoá phương án B (so với B1) | Huấn luyện |
| B_ref_ft | S2-only với ViT quang học **được tinh chỉnh** (lr 1e-5, như nhánh radar A) — mốc S2-only cân bằng năng lực huấn luyện | Huấn luyện |
| B3_ft | F3 với **cả hai** nhánh tinh chỉnh (S2 và S1, lr 1e-5, gradient checkpointing) — kiểm H8 đúng nghĩa so với B_ref_ft | Huấn luyện |
| B4_ft | B3_ft + modality dropout p = 0,25 + tăng cường mây (như B4) — ứng viên mô hình cuối; H10 trong thiết kế tinh chỉnh (B4_ft vs B3_ft) | Huấn luyện |
| B7 | Cấu hình tốt nhất của B3–B6, B9 + L_align, λ = 0,1 | Huấn luyện |
| B8 | (tuỳ chọn) như B7 với λ = 0,5 | Huấn luyện |

Mọi mô hình khối B được đánh giá theo cùng bộ: c ∈ {0; 0,25; 0,5; 0,75; 1,0} (biến thể *cloud-like*),
và trên tập mây thật.

**Tập mây thật:** các patch có `contains_cloud_or_shadow = True` trong
`metadata_for_patches_with_snow_cloud_or_shadow.parquet` (**loại patch chỉ có tuyết**): 1 783 patch
thuộc validation (dùng cho khối B) và 1 369 patch thuộc test (dùng một lần cho phán quyết cuối H14).
Trong 69 450 patch reBEN loại ra, chỉ 8 677 là mây/bóng mây; còn lại là tuyết. Báo cáo tách riêng,
ghi rõ nằm ngoài split chính thức; cỡ mẫu nhỏ → khoảng tin cậy rộng.

### Thiết kế khối B (chốt 05/10/2026, trước khi chạy)

| Thành phần | Lựa chọn |
|---|---|
| Nhánh S2 | MS-CLIP đóng băng; nhúng ảnh chuẩn hoá L2 (h_S2) |
| Nhánh S1 – phương án A | Sao ViT ảnh của MS-CLIP; conv1 thay bằng conv 2 kênh khởi tạo = trung bình trọng số 10 kênh × 5 (giữ biên độ); huấn luyện toàn nhánh, lr 1e-5; đầu vào VV, VH cắt + z-score (thống kê đo trên train), nội suy 120 → 224 |
| Nhánh S1 – phương án B | Bộ mã hoá SAR của CROMA đóng băng (tiền xử lý gốc của CROMA: cắt [−30; 0] dB → [0; 1]) + lớp chiếu tuyến tính 768 → 512 |
| F1 (sớm) | Một ViT, conv1 12 kênh = 10 S2 + 2 S1; trọng số 2 kênh S1 khởi tạo 0 (bắt đầu đúng bằng S2-only); huấn luyện conv1 |
| F2 (giữa) | Hai luồng tới khối k = 8, một lớp chú ý chéo hai chiều (residual + LN), chạy tiếp khối 9–12 từng luồng, rồi cổng như F3 |
| F3 (muộn có cổng) | h = α ⊙ h_S2 + (1 − α) ⊙ h_S1 (1.103), α = σ(W[h_S2; h_S1; ĉ] + b) (1.104); W = 0, b = +4 lúc khởi tạo (α ≈ 0,98: bắt đầu gần S2-only, 2.7.3) |
| ĉ | Tỉ lệ điểm ảnh có min(B02, B03, B04) > 2 000 DN trên ảnh S2 đầu vào; ĉ = 1 khi không có S2 (2.5.5) |
| Modality dropout | Với xác suất p, h_S2 thay bằng véc-tơ vắng mặt học được g (1.115) và ĉ = 1 |
| L_align | 1 − cos(h_S1, sg(h_S2)) (1.106), chỉ trên mẫu sạch (không mây tăng cường, không bị dropout) |
| Văn bản + mất mát | Giống A6 (ngữ cảnh khởi tạo "a satellite image of", mô tả cơ chế, ASL + lề dương 0,5) |
| Huấn luyện | 10 % train (tập con cố định, seed 42), 5 epoch, lô 64, AdamW (ctx 5e-3; cổng/chiếu/g 1e-3; nhánh S1-A 1e-5; conv1 F1 1e-4), cosine + 200 bước khởi động, lấy epoch cuối, seed 0 |
| Mốc S2-only khối B | Cùng vòng huấn luyện, chế độ chỉ S2 (α ≡ 1) |
| Đánh giá | val ở c ∈ {0; 0,25; 0,5; 0,75; 1,0} × {cloud_like, missing}; chế độ bỏ S2 (g, ĉ = 1); tập mây thật phần kiểm định |

### Khối C — mô hình cuối

| Mã | Cấu hình |
|---|---|
| C1 | Cấu hình thắng ở khối B, 100 % train, Stage-1 (đóng băng hai xương sống) |
| C2 | (nếu kịp) C1 + Stage-2 (mở lớp nhúng S1 và conv1 S2) |

### Khối D — chuyển giao bối cảnh trong nước (đăng ký 10/10/2026, trước mọi phép đo với WorldCover)

Dữ liệu: 3 vùng × 2 ngày đã tải (`scripts/fetch_scene_pc.py`; sông Hồng, sông Cửu Long, Tây Nguyên; ngày nhiều mây và
ngày quang đãng). Nhãn tham chiếu: **ESA WorldCover 2021 (v200, 10 m)**, chiếu về đúng lưới của cảnh. Đơn vị đánh giá
là ô 120 × 120 điểm ảnh của bản đồ.

Ánh xạ 19 lớp reBEN → 8 nhóm WorldCover (chốt trước):

| Nhóm (mã WorldCover) | Lớp reBEN |
|---|---|
| Xây dựng (50) | Urban fabric; Industrial or commercial units |
| Canh tác (40) | Arable land; Permanent crops; Complex cultivation patterns; Land principally occupied by agriculture…; Agro-forestry areas |
| Cỏ (30) | Pastures; Natural grassland and sparsely vegetated areas |
| Cây gỗ (10) | Broad-leaved forest; Coniferous forest; Mixed forest |
| Cây bụi (20) | Moors, heathland and sclerophyllous vegetation; Transitional woodland, shrub |
| Đất trống (60) | Beaches, dunes, sands |
| Mặt nước (80) | Inland waters; Marine waters |
| Đất ngập nước (90, 95) | Inland wetlands; Coastal wetlands |

Nhãn của ô = các nhóm chiếm ≥ 10 % diện tích ô theo WorldCover; nhóm trội = nhóm chiếm nhiều nhất. Dự đoán của ô = hợp
các nhóm của những lớp reBEN vượt ngưỡng (ngưỡng đã hiệu chỉnh trên reBEN), nhóm trội = nhóm của lớp có xác suất cao
nhất. Chỉ số: F1 theo mẫu trên nhóm; tỉ lệ khớp nhóm trội; **mốc dự đoán hằng** = tỉ lệ ô có nhóm trội WorldCover phổ
biến nhất trong vùng. CI: bootstrap theo khối không gian 6 × 6 ô, 1 000 lần.

| Mã | Cấu hình | Huấn luyện |
|---|---|---|
| D0 | C1_ft và R1_ft nguyên trạng (ngưỡng reBEN) | không |
| D1 | D0 + hiệu chỉnh radar lúc suy luận: dịch VV, VH của mỗi cảnh để trung bình cảnh bằng trung bình tập huấn luyện reBEN | không |
| D2 | Học lại phía văn bản cho 8 nhóm WorldCover (khung "A Sentinel-2 image of {nhóm}" + các câu mô tả cơ chế đã duyệt của mọi lớp reBEN thành viên, ngữ cảnh học được; hàm mất mát A6), xương sống ảnh giữ nguyên của C1_ft / R1_ft; huấn luyện trên ô của 2 vùng (cả hai ngày), đánh giá trên vùng thứ 3, luân phiên 3 lần | ngữ cảnh 8 nhóm |
| D3 | D1 + D2 | ngữ cảnh 8 nhóm |

| ID | Phát biểu (dự đoán) | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H23** | Mô hình huấn luyện trên reBEN không chuyển giao được sang Việt Nam | D0 (C1_ft, R1_ft) vs mốc dự đoán hằng, ngày quang đãng | F1 nhóm và khớp nhóm trội của D0 không vượt mốc dự đoán hằng (CI_lo ≤ 0) ở ít nhất 2/3 vùng |
| **H24** | Hiệu chỉnh lệch radar lúc suy luận cải thiện mô hình hợp nhất | D1 vs D0, C1_ft, ngày nhiều mây | F1 nhóm của D1 tốt hơn D0 (CI_lo > 0), gộp 3 vùng |
| **H25** | Sau khi thích nghi phía văn bản, hợp nhất lấy lại ưu thế dưới mây | D2 (C1_ft) vs D2 (R1_ft), vùng giữ lại, ngày nhiều mây, ô có mây + bóng (SCL) > 50 % | F1 nhóm của hợp nhất tốt hơn chỉ quang học (CI_lo > 0), gộp 3 lần luân phiên; và D2 (C1_ft) vượt mốc dự đoán hằng trên ngày quang đãng |

Giới hạn ghi trước: WorldCover là bản đồ năm 2021 (thay đổi lớp phủ tới 2023–2024 tính là sai số của nhãn tham chiếu);
WorldCover không có lớp lúa nước hay nuôi trồng thuỷ sản, nên khối D đo được độ lệch miền ở mức nhóm thô, không đo
được việc nhận diện lúa.

### Khối E — huấn luyện dài (đăng ký 10/10/2026, trước mọi lượt chạy của khối E)

Lý do: loss huấn luyện của các mô hình học cả ViT (C1, C1_ft, R1_ft) vẫn giảm đều ở epoch 5 (lịch cosin kết thúc,
không phải hội tụ); mô hình học ít tham số (A6, R1, R2) đã bão hoà.

| Mã | Cấu hình | Dữ liệu / đánh giá |
|---|---|---|
| E1a, E1b | Cấu hình B4_ft (= cấu hình của C1_ft) với tốc độ học của hai ViT 5·10⁻⁶ (E1a) và 3·10⁻⁵ (E1b); mốc 10⁻⁵ là B4_ft đã có | 10 % train, 5 epoch; toàn bộ tập kiểm định |
| E2_C1 | Cấu hình C1_ft, **20 epoch**, tốc độ học ViT chọn từ E1; chấm mAP vĩ mô ảnh sạch trên **toàn bộ tập kiểm định** sau mỗi 2 epoch; giữ checkpoint có giá trị cao nhất (hoà → epoch sớm hơn) | 100 % train; mô hình chọn được chấm **một lần** trên tập kiểm tra (mọi điều kiện) |
| E2_R1 | Như E2_C1 với cấu hình R1_ft | như trên |

**Quy tắc chọn tốc độ học (E1):** giá trị có mAP vĩ mô ảnh sạch trên tập kiểm định cao nhất trong {5·10⁻⁶; 10⁻⁵ (B4_ft);
3·10⁻⁵}; nếu không giá trị nào vượt 10⁻⁵ quá 0,002 thì giữ 10⁻⁵. Dùng chung cho E2_C1 và E2_R1.
**Quy tắc chọn epoch (E2):** như bảng trên; tập kiểm định chỉ dùng để chọn epoch của chính mô hình đó, tập kiểm tra
vẫn chỉ dùng một lần.
**Quy tắc phán định hội tụ (E2):** mô hình được ghi là *đã hội tụ* nếu epoch được chọn ≤ 16, tức mAP vĩ mô kiểm định
không tăng ở hai lần chấm cuối (epoch 18, 20); ngược lại ghi *chưa hội tụ ở 20 epoch* và, nếu còn thời gian GPU trước
26/10, chạy tiếp ô mở rộng 40 epoch cùng công thức (E2x) – kết luận về số epoch không được rút từ một đường chưa phẳng.
Báo cáo kèm đường loss huấn luyện và đường mAP kiểm định theo epoch.
**Liên kết với khối F:** thành phần nào của khối F được chấp nhận (H28, H29) được đưa vào công thức của E2 trước khi
chạy E2; thành phần bị bác bỏ thì không.

### Khối G — kiểm chứng tính đúng đắn của hướng đi (đăng ký 10/10/2026, trước mọi lượt chạy của khối G)

Lập luận đầy đủ (mức bằng chứng lúc đăng ký, định nghĩa hội tụ, cơ sở lý thuyết): [mục 8](#8-cơ-sở-lập-luận-của-khối-g-lập-10102026-trước-mọi-lượt-chạy-của-khối-g).

| Mã | Cấu hình | Dữ liệu / đánh giá |
|---|---|---|
| G0 | CROMA (S1+S2) và DOFA, nhúng đóng băng + lớp tuyến tính đa nhãn (hàm mất mát A6), 20 epoch trên nhúng tính sẵn | 100 % train; tập kiểm tra một lần (sạch, mây thật) |
| G1 | Công thức E2_C1 và E2_R1 ở 25 % và 50 % dữ liệu, chọn epoch theo kiểm định | tập kiểm định (đường học); 10 % = B4_ft / B_ref_ft, 100 % = E2 |
| G3 | Hai giai đoạn: công thức C1 (nhánh quang học đóng băng) 20 epoch → khởi tạo từ đó, mở nhánh quang học 10 epoch | 100 % train; chọn epoch theo kiểm định; tập kiểm tra một lần |
| G4 | Công thức cuối (thắng giữa E2 và G3) cho cả hợp nhất và S2-only, thêm hạt giống 1 và 2 | 100 % train; tập kiểm tra |
| G5 | Công thức B3_ft (không cơ chế) và B4_ft (có cơ chế), 20 epoch, chấm kiểm định sạch **và mất quang học** mỗi 2 epoch | 10 % train; tập kiểm định |

| ID | Phát biểu (dự đoán) | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H31** | Đề án tốt hơn mô hình nền viễn thám đa nguồn không có ngôn ngữ | C1_ft (hoặc mô hình cuối) vs G0 CROMA, G0 DOFA, tập kiểm tra | tốt hơn từng mô hình nền ở ảnh sạch **và** mây thật (CI_lo > 0) |
| **H32** | Hai giai đoạn tốt hơn mở ngay ở ngoài phân phối, không kém trong phân phối | G3 vs E2_C1, tập kiểm tra | sạch không kém (CI_lo > −0,005) **và** mây thật tốt hơn (CI_lo > 0) |
| **H33** | Hiệu năng tăng theo lượng dữ liệu; ưu thế hợp nhất dưới mây không co lại | G1 + B4_ft/B_ref_ft + E2, tập kiểm định | mAP vĩ mô sạch đơn điệu tăng theo 10 → 25 → 50 → 100 %; Δ(hợp nhất − S2-only) ở c = 0,5 tại 100 % không thấp hơn tại 10 % (CI của hiệu không nằm hẳn dưới 0) |
| **H34** | Cấu hình cuối ổn định giữa các lần huấn luyện | G4 (3 hạt giống) | độ lệch chuẩn vĩ mô sạch < 0,005 ở cả hai mô hình; MT1, MT2, H14 đạt ở mọi hạt giống |
| **H35** | Không có loại bỏ nguồn, huấn luyện dài làm mô hình hợp nhất ngày càng dựa vào quang học; loại bỏ nguồn ngăn điều đó | G5 hai ô, đường mAP mất quang học theo epoch | hệ số góc hồi quy của mAP mất quang học theo epoch < 0 (CI theo bootstrap các lần chấm) ở ô không cơ chế, và ≥ 0 ở ô có cơ chế |

Thứ tự và quy tắc cắt khi thiếu thời gian: xem tài liệu lập luận, mục 4 (G4 và E2 bắt buộc; G1 cắt trước, rồi G5).

### Khối H — mô tả bổ sung: cơ chế radar và cảnh quan Việt Nam (đăng ký 13/10/2026, trước mọi lượt chạy; câu chữ chốt 13/10/2026, đưa vào `prompt_templates.py` nguyên văn)

Câu mô tả và quy tắc viết: [mo-ta-bo-sung-vn-radar.md](mo-ta-bo-sung-vn-radar.md). Câu chữ được chốt vào mã sau khi
duyệt và **trước** khi chạy; thiết kế và tiêu chí dưới đây không phụ thuộc câu chữ cụ thể.

| Ô | Thiết kế | Đánh giá |
|---|---|---|
| H_rad | Công thức B4_ft (10 % train, 5 epoch, hạt giống 0); họ prompt `mechanism_radar` = 3 câu quang học (`A Sentinel-2 image of {lớp}: …`) + 2 câu radar (`A Sentinel-1 radar image of {lớp}: …`) mỗi lớp, trung bình trong không gian nhúng; mọi thứ khác giữ nguyên | toàn bộ tập kiểm định, sạch và mất quang học; so ghép cặp với B4_ft |
| D4 | Như D2 (thích nghi phía văn bản cho 8 nhóm WorldCover, ảnh giữ nguyên, huấn luyện trên 2 vùng, đánh giá vùng thứ 3, luân phiên 3 lần, cùng số epoch và tốc độ học), thay mô tả nhóm ghép từ lớp reBEN bằng mô tả cảnh quan Việt Nam (bộ 1) | như khối D: F1 nhóm, khớp nhóm trội, CI theo khối 6 × 6 ô |

| ID | Phát biểu | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H36** | Mô tả cơ chế radar giúp chế độ chỉ radar mà không hại ảnh sạch | H_rad vs B4_ft | mAP vĩ mô khi mất quang học tốt hơn (CI_lo > 0) **và** sạch không kém (CI_lo > −0,005) |
| **H37** | Mô tả cảnh quan Việt Nam cải thiện chuyển giao sau thích nghi | D4 vs D2, C1_ft, gộp 3 vùng (luân phiên), ngày quang và ngày mây | F1 nhóm tốt hơn (CI_lo > 0) ở ngày quang **hoặc** ngày mây; báo cáo riêng Tây Nguyên và phép so D4 với mốc dự đoán hằng (lặp lại vế 2 của H25) |

Dự báo ghi trước: H36 có rủi ro trơ như H3 (mô tả thêm không còn tác dụng khi đã học ngữ cảnh); H37 nhắm đúng nguyên
nhân thất bại ở Tây Nguyên (cà phê, cao su thuộc nhóm "tree" nhưng mô tả châu Âu chỉ nói về rừng ôn đới).

**Bổ sung khối H – H38 (đăng ký 13/10/2026, sau phán quyết H37, trước mọi lượt chạy D5).** H37 cho thấy đổi mô tả phía
văn bản không sửa được Tây Nguyên → kiểm tra thích nghi **phía ảnh** bằng ít nhãn trong nước.

| Ô | Thiết kế | Đánh giá |
|---|---|---|
| D5 | Như D2 (mô tả ghép từ lớp reBEN, ngữ cảnh 8 nhóm, hàm mất mát A6, 30 epoch, giữ lại 1 vùng, luân phiên 3 lần) **cộng** bộ chuyển đổi dư phía ảnh x' = chuẩn hoá(x + W x), W ∈ ℝ⁵¹²ˣ⁵¹² khởi tạo 0, học cùng ngữ cảnh với tốc độ học 10⁻³; véc-tơ ảnh của mô hình (C1_ft hoặc R1_ft) giữ nguyên | như khối D |
| D2_k, D5_k | D2 và D5 chỉ dùng k ô huấn luyện cho mỗi nhóm trội (k ∈ {1, 4, 16}), bốc từ 2 vùng huấn luyện, 3 lần bốc (hạt giống 0, 1, 2); ngưỡng hiệu chỉnh trên chính các ô đó | đường học ít mẫu (mô tả, không phép thử) |

| ID | Phát biểu | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H38** | Thích nghi phía ảnh bằng nhãn trong nước cải thiện chuyển giao mà văn bản không làm được | D5 vs D2, C1_ft, toàn bộ nhãn 2 vùng, gộp 3 vùng | F1 nhóm tốt hơn (CI_lo > 0) ở ngày quang **hoặc** ngày mây; báo cáo Tây Nguyên và D5 vs dự đoán hằng. Kèm kiểm tra lại H25 với D5: D5 (C1_ft) − D5 (R1_ft), ngày mây, ô mây + bóng > 50 % |

**Bổ sung khối H – H39 (đăng ký 13/10/2026, trước mọi lượt chạy).** Bản đồ zero-shot theo câu tự do: mỗi ô được tô
theo độ tương đồng cosin giữa véc-tơ ảnh hợp nhất và véc-tơ văn bản của câu truy vấn, khung cố định
`A Sentinel-2 image of {câu}.`, bộ mã hoá văn bản gốc (không ngữ cảnh học được) – tức mô hình **chưa từng được dạy**
các câu này. Đánh giá trên 6 cảnh Việt Nam bằng WorldCover (nhóm có mặt khi chiếm ≥ 10 % ô, như khối D).

| Nhóm | Câu chung (chính) | Câu Việt Nam (phụ) |
|---|---|---|
| water | open water, a river or a lake | rivers and aquaculture ponds |
| tree | trees and forest | rubber and coffee plantations |
| cropland | cropland and agricultural fields | flooded rice paddies |
| built-up | buildings and roads of a town | dense houses of a Vietnamese town |

| ID | Phát biểu | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H39** | Không gian ảnh – văn bản của mô hình cuối cho phép lập bản đồ zero-shot có ý nghĩa ở Việt Nam, kể cả ngày nhiều mây | C1_ft, câu chung, ngày mây, gộp 3 vùng; AUC của độ tương đồng cho sự có mặt của nhóm | AUC có CI_lo > 0,5 (bootstrap theo khối 6 × 6 ô) ở **cả 4** nhóm. Báo cáo kèm (mô tả): ngày quang; câu Việt Nam; hợp nhất − chỉ quang học (R1_ft) về AUC ở ngày mây |

### Khối F — mở rộng phần được học (đăng ký 10/10/2026, trước mọi lượt chạy của khối F)

Hiện trạng: ngữ cảnh prompt luôn học; nhánh radar A học toàn bộ (gồm lớp nhúng mảnh 2 kênh) với tốc độ 10⁻⁵; nhánh
quang học học toàn bộ ở các ô "_ft" (10⁻⁵) hoặc chỉ lớp nhúng mảnh 10 kênh (R2, 10⁻⁴); **bộ mã hoá văn bản chưa bao giờ
được học**. Mọi ô khối F dùng công thức B4_ft (10 % train, 5 epoch, tập kiểm định) và so ghép cặp với B4_ft.

| Mã | Thay đổi so với B4_ft |
|---|---|
| F1 | Học thêm **bộ mã hoá văn bản** (toàn bộ Transformer văn bản, tốc độ 10⁻⁶) |
| F2a | Lớp nhúng mảnh **radar** (2 kênh) học với tốc độ riêng 10⁻⁴ (phần còn lại của ViT radar giữ 10⁻⁵) |
| F2b | Lớp nhúng mảnh **phổ** (10 kênh) của nhánh quang học học với tốc độ riêng 10⁻⁴ |

| ID | Phát biểu (dự đoán) | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H28** | Học bộ mã hoá văn bản cải thiện ảnh sạch mà không làm hỏng suy luận chỉ radar qua không gian văn bản | F1 vs B4_ft | mAP vĩ mô sạch tốt hơn (CI_lo > 0) **và** mAP khi mất quang học không kém (CI_lo > −0,005) |
| **H29** | Tốc độ học riêng cao hơn cho lớp nhúng radar giúp nhánh radar thích nghi với dữ liệu radar | F2a vs B4_ft | mAP khi mất quang học tốt hơn (CI_lo > 0) **và** sạch không kém |
| **H30** | Tốc độ học riêng cao hơn cho lớp nhúng phổ lặp lại đánh đổi của H6 (giúp head, hại tail) | F2b vs B4_ft | dự đoán: Δhead > 0 và Δtail < 0; nếu mAP vĩ mô sạch tốt hơn (CI_lo > 0) và tail không kém thì thành phần được giữ |

| ID | Phát biểu (dự đoán) | So sánh | Tiêu chí chấp nhận |
|---|---|---|---|
| **H26** | Huấn luyện dài cải thiện mô hình có nhánh ảnh được học | E2_C1 vs C1_ft; E2_R1 vs R1_ft (tập kiểm tra, ảnh sạch) | mAP vĩ mô tốt hơn (CI_lo > 0) ở ít nhất một trong hai cặp |
| **H27** | Ưu thế của hợp nhất giữ nguyên khi huấn luyện dài | E2_C1 vs E2_R1 (tập kiểm tra) | MT1 (không kém ở ảnh sạch), MT2 (R(0,5) ≥ 0,85 và tốt hơn; mAP(c = 1) ≥ 0,35) và H14 (mây thật tốt hơn) cùng đạt |

---

## 3. Giả thuyết

Cột "Mục" là nơi phương pháp được trình bày (Chương 2) và nơi kết quả được báo cáo (Chương 3).

### Khối A — prompt phổ và hàm mất mát

| ID | Phát biểu (dự đoán) | So sánh | Tiêu chí chấp nhận | Cơ sở lý thuyết | Mục |
|---|---|---|---|---|---|
| **H1** | Tri thức phổ trong prompt giúp phân lớp không mẫu | A1 vs A0b (A0 báo cáo làm mốc) | A1 tốt hơn A0b về macro | 1.2.7–1.2.8, 1.7.4 | 2.3.2 / 3.3.1 |
| **H2** | Lợi ích của H1 đến từ **nội dung** phổ, không từ hình thức câu dài hơn | A1 vs A2 | A1 tốt hơn A2 về macro | 1.7.4, 1.8.7 | 2.3.2 / 3.3.2 |
| **H3** | Mô tả phổ vẫn có ích **sau** khi ngữ cảnh đã học | A4 vs A3 | A4 tốt hơn A3 về tail **hoặc** macro | 1.8.3, 1.8.7 | 2.3.3 / 3.3.4 |
| **H4** | ASL cải thiện nhóm hiếm so với BCE | A5 vs A4 | A5 tốt hơn A4 về tail, không kém về macro | 1.9.7–1.9.8 | 2.4.1 / 3.4.2 |
| **H5** | Lề dương theo tần suất cải thiện tail mà không phải trả giá ở macro | A6 vs A5 | A6 tốt hơn A5 về tail **và** không kém về macro | 1.9.10 | 2.4.2–2.4.4 / 3.4.3 |
| **H15** | ASL và lề tác động lên hai phần khác nhau của ngân sách gradient (âm / dương) nên **bổ sung** nhau | A7, A5, A6 vs A4 (bóc tách 2 × 2) | A6 tốt hơn cả A5 và A7 về tail | 1.9.2, 1.9.8, 1.9.10 | 2.4.3 / 3.4.1–3.4.2 |
| **H16** | Lề chỉ trên mục dương tốt hơn lề hai phía (lề trên mục âm đẩy điểm âm xuống, phá hiệu chuẩn giữa các lớp) | A6 vs A8 | A6 tốt hơn A8 về micro **và** không kém về macro; thêm: chiều phụ thuộc hệ số lề (A9) báo cáo như đường | 1.7.6, 1.9.10–1.9.11 | 2.4.3 / 3.4.3 |
| **H17** | Tái trọng số CB **không** cải thiện nhóm hiếm khi đã có ASL + lề (trơ) | A10 vs A6 | A10 **không** tốt hơn A6 về tail (Δ_lo ≤ 0) | 1.9.6 | 2.4.5 / 3.4.4 |
| **H18** | Nhiệt độ riêng theo lớp **làm hại** nhóm hiếm (làm mềm phân phối đúng nơi cần gradient mạnh) | A11 vs A6 | A11 kém hơn A6 về tail | 1.7.6, 1.9.9 | 2.4.5 / 3.4.5 |
| **H19** | Mất mát đề xuất không kém các mất mát đuôi dài đã công bố trong cùng điều kiện | A6 vs A12, A13, A14 | A6 không kém từng phương án về tail **và** macro (Holm trên 3 so sánh) | 1.9.7, 1.9.12–1.9.13 | 3.4.6 |
| **H20** | Thông tin ngoài RGB (red-edge, NIR, SWIR) mang tín hiệu phân lớp, đặc biệt cho nhóm hiếm | A6 vs A15; A0 vs A0 che kênh | A6 tốt hơn A15 về macro **và** tail; báo cáo A16 (GeoRSCLIP) làm mốc ngoài, không kiểm định | 1.2.4, 1.2.7 | 2.2.2 / 3.2.4 |
| **H6** | Tinh chỉnh lớp nhúng phổ tăng hiệu năng tổng thể nhưng không giúp tail (đánh đổi) | R2 vs R1 | R2 tốt hơn R1 về macro; tail **không** tốt hơn | 1.6.11–1.6.12 | 2.7.1 / 3.2.3 |

Ghi chú dự báo trung thực: pha 1 từng *quan sát* (chưa kiểm định) rằng ngữ cảnh học được che lấp mô
tả phổ → **H3 có khả năng bị bác bỏ**. Nếu vậy, kết luận đúng là "tri thức phổ có giá trị trong chế độ
không dữ liệu (H1, H2), mất giá trị khi có dữ liệu" — mục 3.3.4 đã có sẵn chỗ cho diễn giải này.

### Khối B — đa nguồn và mây

| ID | Phát biểu (dự đoán) | So sánh | Tiêu chí chấp nhận | Cơ sở lý thuyết | Mục |
|---|---|---|---|---|---|
| **H0** | *(Tiền đề của ĐG3)* Mô hình chỉ quang học suy giảm nghiêm trọng khi bị mây | B0 | R_S2(0,5) < 0,85 | 1.5.2, 1.5.4 | 2.8 / 3.8.1 |
| **H7** | Radar một mình mang đủ ngữ nghĩa cho nhiều lớp, nhưng thua quang học | B1 vs A6 | B1 macro ≥ 0,35; B1 kém A6; AP của B1 cao ở lớp nước/đô thị, thấp ở lớp cây trồng | 1.3.3, 1.3.6 | 2.5.2 / 3.5 |
| **H8** | Hợp nhất muộn có cổng không làm hại ảnh sạch | B3 vs B_ref; B3_ft vs B_ref_ft (cùng năng lực) | B3 không kém S2-only (cả mốc đóng băng lẫn mốc tinh chỉnh) | 1.10.4–1.10.5 | 2.5.1 / 3.6.1 |
| **H9** | Hợp nhất muộn có cổng bền vững hơn hợp nhất sớm | B3 vs B2 | AURC của B3 tốt hơn B2 | 1.10.4, 1.5.2 | 2.5.1 / 3.6.1, 3.8.2 |
| **H21** | Chú ý chéo (F2) biểu đạt mạnh hơn hợp nhất muộn (F3) trên ảnh sạch, đổi lại chi phí tính toán cao hơn | B10 vs B3 | B10 tốt hơn B3 về mAP(c=0); AURC, bộ nhớ và thông lượng của F1/F2/F3 báo cáo cạnh nhau (3.6.3) | 1.6.7, 1.10.4, 1.10.6 | 2.5.1 / 3.6.1, 3.6.3 |
| **H22** | Bộ mã hoá radar tiền huấn luyện trên SAR (CROMA, phương án B) cho biểu diễn radar tốt hơn bộ mã hoá sao từ MS-CLIP (phương án A) | B12 vs B1; B11 vs B3 | B12 tốt hơn B1 về macro; B11 tốt hơn B3 về mAP(c = 1,0) và không kém ở c = 0 | 1.6.8–1.6.9, 1.10.9 | 2.5.2 / 3.5, 3.6.2 |
| **H10** | Modality dropout + tăng cường mây tăng bền vững, không hại ảnh sạch | B4 vs B3 (B5, B6 tách nhân tố) | AURC của B4 tốt hơn B3; mAP(c=0) của B4 không kém B3; đường đánh đổi theo p ∈ {0; 0,25; 0,5} (B6, B4, B9) báo cáo như đường, p = 0,5 dự đoán bắt đầu hại mAP(c=0) | 1.11.3–1.11.4 | 2.6.1, 2.6.4 / 3.7.1–3.7.3 |
| **H11** | Ràng buộc nhất quán cho phép suy luận chỉ-S1 qua văn bản | B7 vs cấu hình gốc của nó | mAP khi bỏ S2 (c = 1,0) của B7 tốt hơn gốc **và** ≥ 0,35; mAP(c=0) không kém | 1.10.7 | 2.6.2–2.6.3 / 3.7.4–3.7.5 |
| **H12** | Khi mây tăng, hợp nhất giúp tail nhiều hơn head | Mô hình hợp nhất tốt nhất vs R2* | Δtail(c=0,75) − Δhead(c=0,75) > 0 (CI) | 1.3.6, 1.9.3 | 3.8.1, 3.10.1 |
| **H13** | Cổng α (trọng số của S2, (1.103)) diễn giải được: giảm khi mức che phủ tăng | B3–B7 | Spearman(α, c) < 0 trên mây mô phỏng **và** α trung bình trên mây thật < trên ảnh sạch | 1.10.5 | 2.5.3–2.5.4 / 3.10.2 |
| **H14** | *(Hiệu lực ngoài)* Lợi ích trên mây mô phỏng chuyển được sang mây thật | Hợp nhất tốt nhất vs R2*, tập mây thật | Hợp nhất tốt hơn S2-only về macro | 1.5.3, 1.5.5e | 2.8.6 / 3.8.4 |

`R2*` = mô hình S2-only tham chiếu **cùng chế độ huấn luyện** với mô hình đem so (10 % → dùng A6;
100 % → dùng R2). So sánh khác chế độ huấn luyện không được dùng làm bằng chứng.

**Nếu H0 bị bác bỏ** (S2-only không suy giảm nhiều dưới mây mô phỏng): động cơ của ĐG3 trong giao
thức mô phỏng yếu đi. Không đổi thiết kế; báo cáo trung thực và dồn trọng tâm vào c = 1,0 (mất hoàn
toàn quang học) và tập mây thật (H14).

**Mối đe doạ đã biết cho H13/H14:** bộ ước lượng m dựa trên thống kê phổ sẽ dễ dàng nhận ra mây mô
phỏng *cloud-like* (vùng sáng đồng nhất), nên cổng có thể trông tốt trên mây mô phỏng mà không chuyển
sang mây thật. H14 là phép thử chính cho mối đe doạ này.

---

## 4. Chỉ tiêu nghiệm thu (thay cho KPI tuyệt đối của kế hoạch gốc)

KPI cũ (≥ 0,700, ≥ 0,48…) được neo vào số pha 1, nay không dùng. Chỉ tiêu mới **tương đối với mốc đo
lại theo cùng giao thức**:

| Chỉ tiêu | Tiêu chí | Giả thuyết kiểm chứng |
|---|---|---|
| MT1 — không hại ảnh sạch | Mô hình cuối không kém S2-only cùng chế độ ở c = 0 | H8 |
| MT2 — bền vững với mây | R(0,5) của mô hình cuối ≥ 0,85 **và** tốt hơn S2-only; mAP(c=1,0) ≥ 0,35 | H0, H9, H10, H11 |
| MT3 — giữ hiệu lực đuôi dài | tail mAP mô hình cuối không kém S2-only cùng chế độ ở c = 0 | H5, H12 |
| MT5 — hệ thống | Studio nhận cặp GeoTIFF S1+S2, xuất bản đồ, chạy Docker end-to-end | RQ4 (định tính) |

Ánh xạ câu hỏi nghiên cứu theo Chương 1 (1.1.6, 1.13): **RQ1 (prompt)** ← H1, H2, H3 ·
**RQ1 bổ sung** ← H20 · **RQ2 (hàm mất mát)** ← H4, H5, H6, H15–H19 · **RQ3 (hợp nhất trên ảnh sạch)** ← H7, H8, H21, H22 ·
**RQ4 (bền vững với mây)** ← H0, H9, H10, H11, H12, H13, H14. Hệ thống minh hoạ (MT5) là sản phẩm,
đánh giá định tính ở 3.11.

---

## 5. Thứ tự thực hiện

Ưu tiên thí nghiệm **rẻ mà quyết định hướng** trước:

0. **Hạ tầng đọc dữ liệu** — loader hiện chỉ đạt 8,1 patch/s (đo 05/10); phải sửa trước mọi lượt chạy.
1. **A0, A1, A2** (chỉ đánh giá, MS-CLIP gốc) → H1, H2.
2. **A6** (mốc S2-only ở chế độ 10 %) → cần cho mọi so sánh khối B.
3. **`cloud_sim` + B0** (đánh giá A6 dưới mây) → H0. Tiền đề của toàn bộ ĐG3, nên chốt sớm.
4. B1 (S1-only) → H7; song song cài F1/F3.
5. A3–A6 và B2–B7 xen kẽ theo lịch máy.
6. C1 (→ C2 nếu kịp), rồi phân tích H12–H14.

---

## 6. Nhật ký thay đổi đăng ký

| Ngày | Thay đổi | Lý do |
|---|---|---|
| 05/10/2026 | Đăng ký lần đầu | — |
| 07/10/2026 | Chốt nền B7/B8 = B9 ("tốt nhất" = AURC cloud_like cao nhất trong B3–B6, B9: B9 0,948 > B4 0,938, hiệu +0,009 [+0,006; +0,012]) | Tiêu chí "tốt nhất" chưa được ghi rõ trong bản đăng ký gốc; ghi trước khi có kết quả B7/B8 |
| 07/10/2026 | Thêm B4_ft (ứng viên mô hình cuối) | B3_ft bỏ qua radar (α ≈ 0,97) khi huấn luyện trên ảnh sạch; thêm trước khi có kết quả B4 hay B4_ft |
| 10/10/2026 | **Thêm khối G** (G0 mô hình nền CROMA/DOFA, G1 đường học theo dữ liệu, G3 hai giai đoạn, G4 ba hạt giống, G5 cạnh tranh giữa nguồn theo thời gian; H31–H35) và lập luận đi kèm (nay ở mục 8) | Cần làm rõ tính đúng đắn của hướng đi bằng giả thuyết gắn cơ sở lý thuyết và thực nghiệm dài hơi, không dừng ở tinh chỉnh ngắn. Đăng ký trước mọi lượt chạy của khối G |
| 12/10/2026 | **Sửa thiết kế G3, G1 trước khi chạy** – G3: giai đoạn 1 = C1 đã có (nhánh quang học đóng băng, 5 epoch, khối C), giai đoạn 2 = công thức C1_ft (5 epoch, cùng tốc độ học) khởi tạo từ C1 (ô `G3`, `init_from`); H32 so **G3 vs C1_ft** (thay E2_C1), tiêu chí giữ nguyên (sạch không kém, mây thật tốt hơn). G1: công thức cuối 5 epoch (C1_ft, R1_ft) ở 10 / 25 / 50 % train (tập con lồng nhau), chấm **tập kiểm tra**; 100 % = C1_ft, R1_ft (3 hạt giống); tiêu chí H33 giữ nguyên | E2 (H26 bác bỏ): lịch 20 epoch quá khớp từ epoch 2 và kém lịch 5 epoch, nên (i) G3 thiết kế cũ (20 + 10 epoch) sẽ đo quá khớp chứ không đo hiệu ứng hai giai đoạn, và so với E2_C1 – mô hình không phải công thức cuối; (ii) G1 phải dùng công thức cuối để đường học nói về mô hình được báo cáo. Đổi trước khi chạy G1, G3; chưa có số nào của G1, G3 |
| 13/10/2026 | **Thêm khối H** (H36 mô tả radar, ô H_rad; H37 mô tả cảnh quan Việt Nam, ô D4) | Xem xét mô tả cho từng ảnh; giữ mô tả mức lớp, bổ sung mô tả radar (hiện chỉ có mô tả quang học dù văn bản được so với ảnh hợp nhất) và mô tả cảnh quan Việt Nam (lỗ hổng H23, H25 vế 2). Đăng ký trước khi chạy; câu chữ chờ duyệt |
| 13/10/2026 | **Thêm H38** (ô D5 – bộ chuyển đổi dư phía ảnh; đường học ít mẫu D2_k, D5_k) | H37 bác bỏ: nút thắt ở phía ảnh; thử thích nghi phía ảnh bằng ít nhãn trong nước (hướng "few-shot"). Đăng ký trước khi chạy |
| 13/10/2026 | **Thêm H39** (bản đồ zero-shot theo câu tự do, đánh giá bằng WorldCover) | Cần làm rõ đa nhãn và zero-shot trong sản phẩm theo đề tài; câu truy vấn và tiêu chí chốt trước khi chạy |
| 10/10/2026 | **Thêm khối E** (E1a/E1b dò tốc độ học; E2_C1, E2_R1 20 epoch, chọn epoch theo kiểm định; quy tắc hội tụ; H26, H27) và **khối F** (F1 học bộ mã hoá văn bản, F2a/F2b tốc độ học riêng cho lớp nhúng radar/phổ; H28–H30) | Loss huấn luyện của C1, C1_ft, R1_ft còn giảm đều ở epoch 5; chưa từng đánh giá hội tụ bằng tập kiểm định; cần xem lại số epoch và mở rộng phần được học. Đăng ký trước mọi lượt chạy của khối E, F |
| 10/10/2026 | **Chạy R2** (ô `R2` trong configs/experiment/block_b.yaml): R1 + chỉ lớp nhúng mảnh 10 kênh (conv1) của nhánh quang học được học, tốc độ học 10⁻⁴ (như lớp chiếu của F1), cùng giao thức khối C (100 % train, 5 epoch, đánh giá một lần trên test). H6 = R2 vs R1 trên test | Bổ sung lượt chạy R2. Thêm trước khi chạy; R1 và R1_ft đã có kết quả test |
| 10/10/2026 | D2: mô tả của nhóm = ghép các câu mô tả cơ chế đã duyệt của các lớp thành viên, thay vì viết mô tả mới | Tránh văn bản chưa được duyệt; không đổi gì khác. Trước khi chạy D2 |
| 10/10/2026 | **Thêm khối D** (chuyển giao trong nước: D0–D3, H23–H25, ánh xạ reBEN → WorldCover, quy tắc nhãn ô 10 %) | Thử nghiệm cảnh thật (3.13) cho thấy bản đồ trên cảnh Việt Nam không vượt mốc dự đoán hằng khi đo bằng độ ổn định; chọn đo bằng nhãn tham chiếu WorldCover và thử thích nghi. Đăng ký trước khi tải hay đo WorldCover; đã xem kết quả độ ổn định (không có nhãn) nên H23 dự đoán chiều phủ định |
| 09/10/2026 | **Sửa định nghĩa chỉ số (sau khi đã có kết quả):** AP của lớp không có mẫu dương nào trong tập được chấm là không xác định; trước đây được tính bằng 0 và vẫn vào trung bình vĩ mô / nhóm, nay bị loại (`metrics.mean_average_precision`, `bucketed_map`). Toàn bộ 76 phép so sánh và đường bền vững được tính lại từ điểm số đã lưu; bản trước lưu ở scratchpad `hypotheses_before_nanfix/` | Phát hiện khi phân tích theo lớp: tập mây thật kiểm tra có 3/19 lớp không có mẫu dương, kiểm định 2/19. Hệ quả: mAP vĩ mô mây thật bị kéo thấp 0,05–0,11 và mọi Δ trên mây thật bị co theo tỉ lệ 16/19 (17/19). Ảnh sạch và mây mô phỏng: không đổi (cả 19 lớp có mẫu; |Δ| = 0 ở mọi summary). Đây là sửa lỗi đo lường chứ không phải chọn chỉ số theo kết quả: định nghĩa mới là định nghĩa chuẩn (AP không xác định khi không có mẫu dương), và nó **không làm đổi phán quyết đăng ký nào** (dòng 09/10 "Tính lại sau sửa chỉ số" ở mục 7) |
| 08/10/2026 | **Khối C chốt** (configs/experiment/block_b.yaml, ô C1, R1, C1_ft, R1_ft): 100 % train, cùng vòng lặp/số epoch/lô với khối B, đánh giá **một lần trên test** (mây mô phỏng, mất S2, 1 369 patch mây thật test). Cặp chính đúng đăng ký: C1 = F3 + radar A + dropout 0,25 + tăng cường mây, hai xương sống đóng băng; R1 = S2-only đóng băng cùng văn bản và hàm mất mát A6 (dùng vòng lặp khối B thay cho bộ huấn luyện khối A để hai bên chỉ khác ở nhánh radar). Cặp bổ sung: C1_ft = cấu hình B4_ft, R1_ft = B_ref_ft, cùng 100 % train. MT1–MT3 và H14 phán quyết trên cả hai cặp, cặp chính là kết luận chính thức | Khối B: B4_ft thắng (H10 mốc tinh chỉnh), radar A giữ theo quy tắc B4_ft_B; L_align bị loại (H11). p = 0,25 dùng cho cả hai cặp để chúng chỉ khác nhau ở việc tinh chỉnh. Chạy cả hai cặp. Chốt trước khi chạy; test chưa chạm |
| 08/10/2026 | Thêm B4_ft_B (B4_ft với radar B). **Quy tắc chọn radar cho C1:** radar B nếu AURC (cloud_like, macro) của B4_ft_B cao hơn B4_ft có ý nghĩa (CI_lo > 0) **và** mAP(c = 0) không kém (CI_lo > −0,005); ngược lại giữ radar A | H22 phần 2 cho thấy radar B tốt hơn trong hợp nhất nhưng chưa thử cùng dropout + mây. Thêm trước khi có bất kỳ số nào của B4_ft_B; test chưa chạm |
| 07/10/2026 | Thêm B3_ft (F3, hai nhánh tinh chỉnh); H8 chính thức = B3_ft vs B_ref_ft | B_ref_ft (0,757) vượt B3 (0,683): so B3 với B_ref_ft lẫn lộn năng lực theo chiều ngược lại. Thêm trước khi có kết quả B3_ft |
| 07/10/2026 | Thêm B_ref_ft; H8 kiểm với cả mốc tinh chỉnh | B1 (radar, ViT tinh chỉnh toàn bộ) cho thấy năng lực huấn luyện chênh lệch giữa nhánh S1 (87 M tham số học) và S2-only (chỉ ngữ cảnh) là biến gây nhiễu. Thêm trước khi có kết quả B3 hay bất kỳ ô hợp nhất nào |
| 05/10/2026 | Chốt thiết kế khối B (bảng 'Thiết kế khối B') | Trước khi có số khối B nào |
| 05/10/2026 | Thêm B10 (F2 chú ý chéo), B11–B12 (bộ mã hoá radar phương án B, CROMA) và H21–H22 | Giữ lời hứa ba phương án hợp nhất và hai phương án khởi tạo radar của Chương 1. Chưa có kết quả nào được xem |
| 05/10/2026 | Thêm A0b; A0 = bộ câu mẫu MS-CLIP; A1/A2 dùng bộ mô tả cơ chế viết lại theo Bảng 1.9/1.10 (mô tả cũ dùng giá trị chỉ số và NDVI cho rừng, trái quy tắc 1.2.9a, 2.3.2); H1 so A1 với A0b để cô lập phần mô tả | Khớp thiết kế Chương 1. Chưa có kết quả nào được xem |
| 05/10/2026 | Thêm A7–A16, B9 và H15–H20 (thí nghiệm Chương 1 hứa); bootstrap theo khối MGRS + Holm; khối A 3 seed trên 100 % train nhờ lưu sẵn nhúng ảnh | Giữ các lời hứa của Chương 1. Chưa có kết quả nào được xem |
| 05/10/2026 | Khớp quy ước Chương 1: A3/A4 dùng BCE thay InfoNCE; AUC-R → AURC theo (1.139); α là trọng số S2 nên H13 đổi chiều (α giảm khi c tăng); ánh xạ RQ theo 1.1.6; mục Bàn luận là 3.12 | Chương 1 hoàn chỉnh là văn bản gốc của đề án. Chưa có kết quả nào được xem |
| 05/10/2026 | Phán quyết cuối (MT1–MT3, H14) chuyển sang tập test; nêu rõ cỡ tập mây thật (1 783 val / 1 369 test) | Khớp quy ước mục 1.4.5e chương 1 (val dùng để chọn cấu hình). Chưa có kết quả nào được xem |
| 05/10/2026 | R1, R2 đổi từ "đánh giá lại checkpoint" sang "huấn luyện mới"; B0 dùng A6 làm mô hình S2-only; thêm bước 0 (hạ tầng đọc dữ liệu) | Checkpoint pha 1 được gỡ theo quyết định làm lại từ đầu. Chưa có kết quả nào được xem |

---

## 7. Phán quyết (ghi ngay khi có số, không sửa lại)

Quy ước: Δ = B − A; CI 95 % bootstrap ghép cặp theo khối MGRS (val có 52 ô), 1 000 lần; p bootstrap
hai phía (p = 0 nghĩa là < 0,001). Holm áp khi đủ họ giả thuyết. Nguồn: `paper/tables/zeroshot/*.summary.json`,
`paper/tables/hypotheses/*.json`.

| Ngày | ID | So sánh | Δ macro [CI] | Δ tail [CI] | Phán quyết | Ghi chú |
|---|---|---|---|---|---|---|
| 05/10/2026 | H1 | A1 vs A0b | +0,0075 [+0,0038; +0,0110] | −0,0043 [−0,0087; +0,0020] | **Chấp nhận** (macro) | Lợi ích dồn vào head (+0,0317); tail không cải thiện |
| 05/10/2026 | H2 | A1 vs A2 | +0,0326 [+0,0271; +0,0379] | +0,0126 [−0,0013; +0,0267] | **Chấp nhận** (macro) | Nội dung phổ đúng/sai tạo khác biệt; bộ mã hoá văn bản phân biệt được thuật ngữ phổ |
| 05/10/2026 | (mốc) | A1 vs A0 | −0,0081 [−0,0140; −0,0033] | −0,0431 [−0,0531; −0,0324] | — (không phải giả thuyết) | Bộ 50 câu mẫu MS-CLIP vẫn mạnh nhất về macro và tail; A1 hơn ở head, micro |
| 05/10/2026 | (mốc) | A0 vs A0b | +0,0156 [+0,0121; +0,0204] | +0,0388 [+0,0307; +0,0468] | — | Chỉ riêng gộp 50 câu (1.75) lợi hơn cả mô tả phổ 3 câu, nhất là ở tail |
| 05/10/2026 | H20 (phần zero-shot, bổ trợ) | A0 vs A0 che 7 kênh ngoài RGB | +0,0043 [−0,0007; +0,0101] | +0,0012 [−0,0022; +0,0062] | Chưa đủ bằng chứng | Với câu mẫu gốc, MS-CLIP zero-shot gần như không khai thác red-edge/NIR/SWIR |
| 05/10/2026 | H20 (phần zero-shot, bổ trợ) | A1 vs A1 che 7 kênh ngoài RGB | +0,0055 [+0,0006; +0,0118] | +0,0056 [+0,0011; +0,0128] | Tốt hơn (nhỏ) | Mô tả cơ chế phổ làm mô hình dùng thông tin ngoài RGB, kể cả ở tail. Phép thử chính của H20 vẫn là A6 vs A15 sau huấn luyện. Giới hạn: phép che bằng trung bình kênh tạo đầu vào ngoài phân phối |
| 05/10/2026 | H3 | A4 vs A3 (3 seed mỗi bên) | −0,0001 [−0,0004; +0,0001] | −0,0010 [−0,0017; −0,0001] | **Bác bỏ** | Đúng dự báo đăng ký trước: khi đã học ngữ cảnh trên 100 % train, mô tả phổ không còn đóng góp; tail giảm rất nhỏ (p = 0,038, chưa Holm). Độ lệch chuẩn giữa seed ≈ 0,0005 macro |
| 06/10/2026 | H4 | A5 vs A4 | +0,0319 [+0,0232; +0,0328] | +0,0464 [+0,0191; +0,0505] | **Chấp nhận** | ASL là đòn bẩy chính cho nhóm hiếm (micro +0,0157) |
| 07/10/2026 | H5 | A6 vs A5 | −0,0008 [−0,0023; −0,0001] | +0,0014 [−0,0055; +0,0048] | **Bác bỏ** | Lề dương không cải thiện tail khi đã có ASL trên 100 % train; macro giảm rất nhỏ (p = 0,026, không qua Holm) |
| 07/10/2026 | H15 | 2×2: A7 vs A4, A6 vs A7, A6 vs A5 | A7−A4: −0,0015; A6−A7: +0,0326 | A7−A4: −0,0015; A6−A7: +0,0492 | **Bác bỏ** | Toàn bộ lợi ích đến từ ASL; lề không cộng thêm, kể cả khi không có ASL |
| 07/10/2026 | (đường A9) | lề 0,25 / 0,5 / 1,0 | 0,25 ≈ 0,5 (+0,0003); 1,0: −0,0024 | 1,0: −0,0041 | — | Lề lớn có hại; 0,25 cho micro +0,0024 |
| 07/10/2026 | H16 | A6 vs A8 (lề hai phía) | −0,0015 [−0,0023; +0,0004] (không kém) | −0,0032 [−0,0071; +0,0052] | **Chấp nhận** | Micro +0,0983 [+0,0874; +0,1063]: lề trên mục âm phá hiệu chuẩn giữa các lớp (1.7.6) |
| 07/10/2026 | H17 | A10 vs A6 (CB) | −0,0011 [−0,0013; −0,0008] | −0,0016 [−0,0020; −0,0001] | **Chấp nhận** | CB trơ / hại nhẹ, đúng dự báo 1.9.6 |
| 07/10/2026 | H18 | A11 vs A6 (nhiệt độ theo lớp) | −0,0209 [−0,0216; −0,0140] | −0,0467 [−0,0503; −0,0202] | **Chấp nhận** | Nhiệt độ theo lớp làm sụp nhóm hiếm |
| 07/10/2026 | H19 | A6 vs Focal / DB-Focal / LM-CLIP | +0,0065 / −0,0045 / +0,0450 | +0,0189 / −0,0003 / +0,0558 | **Bác bỏ một phần** | Không kém Focal, hơn hẳn LM-CLIP; DB-Focal nhỉnh hơn 0,0045 macro (CI [−0,0052; −0,0013]) |
| 07/10/2026 | H20 | A6 vs A15 (che 7 kênh ngoài RGB) | +0,0204 [+0,0138; +0,0243] | +0,0134 [−0,0065; +0,0242] | **Chấp nhận một phần** (macro) | Sau huấn luyện thông tin ngoài RGB đóng góp ~2 điểm macro, micro +0,027; tail chưa đủ bằng chứng |
| 07/10/2026 | (Holm, họ A) | — | — | — | — | Mọi phát biểu "tốt hơn" được chấp nhận có p ≤ 0,002 → giữ ý nghĩa sau Holm (m ≈ 10). Tail của H3 (p = 0,038) và macro của H5 (p = 0,026) không qua Holm → coi là không khác biệt |
| 07/10/2026 | H0 | A6 (S2-only, 100 % train) dưới mây mô phỏng | R(0,5) = 0,635 [0,614; 0,661] (cloud_like); 0,727 [0,711; 0,767] (missing) | tail: 0,486 → 0,222 (c = 0,5) → 0,015 (c = 1) | **Chấp nhận** | AURC 0,612 [0,597; 0,634] (cloud_like), 0,680 (missing); mAP(c = 1) = 0,158. Vùng mây sáng hại hơn vùng bị xoá. Nguồn: hypotheses/robustness_A6_*_macro.json |
| 07/10/2026 | H7 | B1 (S1-only, radar A) vs B_ref (S2-only đóng băng), 10 % train, 1 seed | −0,0092 [−0,0218; +0,0075] | −0,0780 [−0,1308; −0,0151] | **Chấp nhận một phần** | B1 = 0,630 ≥ 0,35 (đạt); radar KHÔNG thua quang học có ý nghĩa ở macro (micro +0,0100), chỉ thua ở tail. Theo lớp: radar mạnh ở nước nội địa (+0,090), đầm lầy, cây bụi, 3 lớp rừng; yếu ở bãi cát (−0,178), đầm ven biển, khu công nghiệp, cây lâu năm. Lưu ý: B1 tinh chỉnh toàn bộ ViT (năng lực lớn hơn B_ref) — xem B_ref_ft. Nguồn: hypotheses/H7.json, H7_perclass.json |
| 07/10/2026 | H8 (phần 1/2) | B3 (F3) vs B_ref (S2-only đóng băng), c = 0 | +0,0444 [+0,0371; +0,0537] | +0,0321 [+0,0088; +0,0751] | **Chấp nhận** (tốt hơn, không chỉ không kém) | B3 cũng hơn B1 (radar): +0,0535 macro, +0,1101 tail. Phần 2/2: so với B_ref_ft (mốc cân bằng năng lực) — chờ. Dưới mây B3 tụt về 0,453 (c = 1) < B1 0,630 vì α chỉ giảm tới 0,856 (chưa học mây) |
| 07/10/2026 | H8 (phần 2/2, sơ bộ) | B3 vs B_ref_ft | −0,0733 [−0,0810; −0,0530] | −0,1226 [−0,1511; −0,0421] | **Chưa phán quyết** (so sánh lệch năng lực) | Tinh chỉnh nhánh quang học là đòn bẩy lớn nhất trên ảnh sạch (+0,118 so với đóng băng). Lợi ích +0,044 của B3 so với B_ref chủ yếu do năng lực huấn luyện. H8 chính thức chờ B3_ft. Dưới mây B_ref_ft vẫn sụp: R(0,5) ≈ 0,70, c = 1 → 0,158; mây thật 0,562 |
| 07/10/2026 | **H8** (chính thức) | B3_ft vs B_ref_ft (cùng năng lực), c = 0 | −0,0002 [−0,0011; +0,0025] | −0,0064 [−0,0097; +0,0059] | **Chấp nhận** (không kém) | Micro +0,0009. Nhưng α ≈ 0,97: khi huấn luyện trên ảnh sạch, mô hình hợp nhất gần như bỏ qua radar → c = 1: 0,196; mất S2: 0,243 (radar một mình 0,630). Xác nhận dự báo 1.3.6c / 1.4.7 |
| 07/10/2026 | **H10** | B4 (dropout 0,25 + mây) vs B3, S2 đóng băng | AURC +0,114 [+0,092; +0,124]; c = 0: +0,0005 [−0,0030; +0,0042] (không kém) | c = 0: −0,0036 [−0,0138; +0,0081] | **Chấp nhận** | R(0,5) = 0,941, R(1) = 0,872, AURC 0,938; mAP(c = 1) = 0,596; mây thật 0,604 (> radar 0,579 > S2 0,466). Tách nhân tố chờ B5, B6, B9. Nguồn: hypotheses/robustness_B4_cloud_like_macro_vs_B3.json, H10_clean.json |
| 07/10/2026 | H10 (tách nhân tố 2 × 2) | AURC: B3 ≈ 0,824 · B5 (dropout) 0,903 · B6 (mây) 0,915 · B4 (cả hai) 0,938 | B5 − B3 +0,079 [+0,062; +0,085]; B6 − B3 +0,091 [+0,077; +0,100]; B4 − B5 +0,035 [+0,029; +0,041]; B4 − B6 +0,023 [+0,014; +0,027] | — | Cả hai cơ chế có hiệu ứng riêng; gộp tốt nhất | Dropout mạnh ở "mất S2" (0,608 vs 0,557), tăng cường mây mạnh ở mây một phần (c = 0,5: 0,630 vs 0,617). Đường theo p (mây bật): p = 0 / 0,25 / 0,5 → sạch 0,682 / 0,684 / 0,680; c = 1 0,553 / 0,596 / 0,609; mây thật 0,590 / 0,604 / 0,602 |
| 07/10/2026 | **H9** | B3 (F3) vs B2 (F1), S2 đóng băng, không cơ chế bền vững | AURC +0,187 [+0,158; +0,199]; c = 0: +0,0544 [+0,0434; +0,0649] | c = 0: +0,1153 [+0,0736; +0,1631] | **Chấp nhận** | AURC F3 0,825 vs F1 ≈ 0,64. F1 (chỉ conv1 học, kênh S1 khởi tạo 0) không khai thác được radar: sạch 0,629 < S2-only 0,639; c = 1: 0,181. Dự đoán "F1 nhỉnh hơn ở c = 0" bị bác bỏ |
| 08/10/2026 | **H21** | B10 (F2, chú ý chéo sau khối 8) vs B3 (F3), S2 đóng băng, không cơ chế bền vững | c = 0: +0,0174 [+0,0026; +0,0248], p = 0,020; AURC −0,037 [−0,044; −0,028] | c = 0: −0,0031 [−0,0601; +0,0270] | **Chấp nhận** (c = 0, p = 0,020 — cần kiểm lại sau Holm họ B khi đủ họ) | B10 sạch 0,701 (micro +0,018, medium +0,026; tail không khác). Đổi lại kém bền vững hơn: AURC 0,788 vs 0,825; c = 1: 0,310 vs 0,453; α = 0,942 (B3: 0,856). Mây thật: macro −0,004 [−0,025; +0,056] (không khác), micro +0,024. **Lưu ý năng lực:** chú ý chéo sửa token quang học nên F2 có thêm năng lực trên nhánh S2 mà F3 không có; B10 vẫn thua B3_ft (0,756). Chi phí: ~1 090 s/epoch vs ~125–130 s/epoch của F1 (B2) và F3 (B4), ≈ 8,5×; bộ nhớ đỉnh chưa đo (bổ sung bằng benchmark khi GPU rảnh). Nguồn: hypotheses/H21_B10_vs_B3_{clean,realcloud}.json, robustness_B10_cloud_like_macro_vs_B3.json |
| 08/10/2026 | **H10** (mốc tinh chỉnh) | B4_ft (dropout 0,25 + mây, hai nhánh tinh chỉnh) vs B3_ft | c = 0: +0,0070 [+0,0034; +0,0125]; AURC +0,246 [+0,228; +0,255] | c = 0: +0,0161 [−0,0009; +0,0389] | **Chấp nhận** (tốt hơn cả ở ảnh sạch) | AURC 0,927 vs 0,681; R(0,5) = 0,949; c = 1: 0,588 vs 0,196; mất S2: 0,596 vs 0,243. So với S2-only tinh chỉnh (B_ref_ft): sạch +0,0068 [+0,0035; +0,0138]; mây thật +0,0636 [+0,0430; +0,0990], tail +0,061. So với B4 (đóng băng) trên mây thật: +0,021 [+0,010; +0,070]. B4_ft mây thật 0,625 — cao nhất khối B. α cuối 0,895. Nguồn: hypotheses/H10ft_clean.json, robustness_B4_ft_cloud_like_macro_vs_B3_ft.json, B4ft_vs_{Brefft_clean,Brefft_realcloud,B4_realcloud}.json |
| 08/10/2026 | **H22** (phần 1/2) | B12 (S1-only, radar B = CROMA đóng băng + chiếu tuyến tính) vs B1 (S1-only, radar A = ViT MS-CLIP tinh chỉnh toàn bộ) | −0,0209 [−0,0268; −0,0132] | +0,0002 [−0,0157; +0,0135] | **Bác bỏ** (B kém A khi đứng một mình) | Lệch năng lực ngược chiều: B chỉ học lớp chiếu (~0,4 M tham số), A học ~87 M. Dù vậy B đạt 0,609 vs 0,630; mây thật không khác (−0,003 [−0,019; +0,014]). Nguồn: hypotheses/H22_B12_vs_B1{,_realcloud}.json |
| 08/10/2026 | **H22** (phần 2/2) | B11 (F3 + radar B) vs B3 (F3 + radar A), S2 đóng băng | c = 0: +0,0102 [+0,0029; +0,0140], p = 0,012; c = 1: +0,0506 [+0,0286; +0,0584] | c = 1: +0,0805 [+0,0506; +0,0955] | **Chấp nhận** (tốt hơn ở c = 1, không kém — thực ra tốt hơn — ở c = 0) | AURC 0,853 vs 0,825 (+0,028 [+0,018; +0,032]); mây thật +0,036 [+0,002; +0,050]; α cuối 0,844 (B3: 0,856). Trong hợp nhất, biểu diễn SAR tiền huấn luyện bổ sung cho quang học tốt hơn ViT radar sao từ quang học, dù đứng một mình kém hơn. Chưa kiểm tra radar B cùng dropout + mây (B4 dùng radar A). p = 0,012 và 0,034 cần kiểm lại sau Holm họ B. Nguồn: hypotheses/H22_B11_vs_B3_{clean,c1,realcloud}.json, robustness_B11_cloud_like_macro_vs_B3.json |
| 08/10/2026 | **H11** | B7 (B9 + L_align λ = 0,1) và B8 (λ = 0,5) vs B9 | B7: c = 1 +0,0097 [+0,0017; +0,0183]; mất S2 +0,0070 [+0,0010; +0,0138]; **c = 0 −0,0074 [−0,0109; −0,0029]** | B7: c = 1 +0,0353 [+0,0081; +0,0689] | **Bác bỏ** (điều kiện "không kém ở c = 0" thất bại: CI_lo −0,0109 < −0,005) | B7 đạt vế bền vững (c = 1: 0,619 ≥ 0,35; AURC 0,958 vs 0,948, +0,010 [+0,004; +0,015]; lợi nhiều ở tail) nhưng trả giá ~0,007 trên ảnh sạch; mây thật không khác (−0,001). B8 kém B9 ở mọi mAP tuyệt đối (sạch −0,025, mây thật −0,043) dù AURC 0,954 (+0,006 [+0,002; +0,010]) — AURC tương đối bị thổi phồng khi mAP sạch giảm; lợi AURC của B7 cũng một phần do vậy: ràng buộc mạnh kéo nhúng hai nguồn về một chỗ và làm mất thông tin riêng của quang học. Kết luận: L_align là đánh đổi, không phải cải tiến thuần; không đưa vào C1. Nguồn: hypotheses/H11_B{7,8}_vs_B9_{clean,c1,absent,realcloud}.json, robustness_B7_cloud_like_macro_vs_B9.json |
| 08/10/2026 | (chọn radar C1) | B4_ft_B (radar B) vs B4_ft (radar A), dropout 0,25 + mây, hai nhánh tinh chỉnh | c = 0: −0,0017 [−0,0048; +0,0021] (không kém); AURC +0,001 [−0,002; +0,004] | c = 1: +0,0391 [+0,0153; +0,0744] | **Giữ radar A** theo quy tắc đăng ký (AURC không tốt hơn có ý nghĩa) | Khi đã có loại bỏ nguồn + tăng cường mây, ưu thế của radar B ở H22 (không cơ chế) gần như biến mất: c = 1 +0,004, mây thật +0,014 [−0,005; +0,026] — đều không có ý nghĩa; chỉ tail ở c = 1 tốt hơn. Cách hiểu: hai cơ chế buộc radar A học thông tin bổ sung, thu hẹp khoảng cách với SAR tiền huấn luyện. **C1 = cấu hình B4_ft** (F3, radar A, dropout 0,25, tăng cường mây, hai nhánh tinh chỉnh, không L_align). Nguồn: hypotheses/C1_radar_B4ftB_vs_B4ft_{clean,c1,realcloud}.json, robustness_B4_ft_B_cloud_like_macro_vs_B4_ft.json |
| 09/10/2026 | **MT1** (test) | C1 vs R1 (đóng băng, cặp chính) · C1_ft vs R1_ft (tinh chỉnh) | Cặp chính +0,0315 [+0,0128; +0,0614] · cặp tinh chỉnh +0,0181 [+0,0099; +0,0233] | — | **Đạt** cả hai cặp (tốt hơn, không chỉ không kém) | Test 119 825 mẫu, CI theo ô MGRS của test. C1 0,657 vs R1 0,626; C1_ft 0,733 vs R1_ft 0,714. Nguồn: hypotheses/MT_C1_vs_R1_clean.json, MT_C1_ft_vs_R1_ft_clean.json |
| 09/10/2026 | **MT2** (test) | như trên | AURC: cặp chính +0,366 [+0,339; +0,376] · cặp tinh chỉnh +0,280 [+0,257; +0,292] | — | **Đạt** cả hai cặp | R(0,5): C1 0,975 [0,962; 0,978] vs R1 0,634; C1_ft 0,957 [0,939; 0,964] vs R1_ft 0,703 (ngưỡng ≥ 0,85). mAP(c = 1): C1 0,633, C1_ft 0,631 (ngưỡng ≥ 0,35) vs S2-only 0,158. Nguồn: hypotheses/robustness_{C1_vs_R1,C1_ft_vs_R1_ft,R1,R1_ft}*.json |
| 09/10/2026 | **MT3** (test) | tail ở c = 0 | — | Cặp chính −0,0005 [−0,0983; +0,1148] · cặp tinh chỉnh **+0,0412 [+0,0060; +0,0600]** | Cặp chính **chưa đủ bằng chứng** (CI_lo < −0,005) · cặp tinh chỉnh **Đạt** (tốt hơn) | Tail của cặp chính có khoảng tin cậy rất rộng (bốn lớp hiếm, phân bố không đều giữa các ô MGRS của test); điểm ước lượng bằng nhau (0,326 vs 0,327). Không được ghi là "không kém" |
| 09/10/2026 | **H14** (test, phán quyết cuối) | mây thật test, 1 369 patch | Cặp chính +0,1593 [+0,1010; +0,1875] · cặp tinh chỉnh +0,0581 [+0,0142; +0,0924] | Cặp chính +0,1129 [+0,0070; +0,2568] · cặp tinh chỉnh +0,0256 [−0,0074; +0,1914] | **Chấp nhận** | C1 0,550 vs R1 0,390; C1_ft 0,575 vs R1_ft 0,517. Nguồn: hypotheses/H14_{C1_vs_R1,C1_ft_vs_R1_ft}_realcloud_test.json |
| 09/10/2026 | **H12** (test) | Δtail − Δhead ở c = 0,75 (mây giống mây), hợp nhất vs S2-only cùng chế độ (R1/R1_ft thay cho R2*, vì R2 chưa huấn luyện) | Cặp chính: Δhead +0,344, Δtail +0,266 | Cặp chính **−0,078 [−0,214; −0,014]** · cặp tinh chỉnh +0,054 [−0,074; +0,116] | **Bác bỏ** (cặp chính ngược chiều dự đoán; cặp tinh chỉnh chưa đủ bằng chứng) | Hợp nhất giúp cả hai nhóm rất lớn dưới mây (+0,22 đến +0,34), nhưng không ưu tiên nhóm đuôi. Lưu ý: so sánh trên thang tuyệt đối; nhóm đuôi xuất phát thấp hơn nên trần cải thiện tuyệt đối nhỏ hơn. Chỉ số `tail_minus_head` thêm vào metrics._summary (Δ cùng lần lấy mẫu lại). Nguồn: hypotheses/H12_{C1_vs_R1,C1_ft_vs_R1_ft}_c075.json |
| 09/10/2026 | **H13** (val) | α theo mẫu (trung bình 512 chiều) của B3–B7, tính lại từ checkpoint, mây giống mây c ∈ {0; 0,25; 0,5; 0,75; 1} + mây thật val | Spearman(α, c): B3 +0,71 · B4 +0,17 · B5 +0,73 · B6 +0,20 · B7 +0,19 | α mây thật vs sạch: B3 0,857 vs 0,854 · B4 0,828 vs 0,834 · B5 0,847 vs 0,834 · B6 0,826 vs 0,833 · B7 0,761 vs 0,774 | **Bác bỏ** (Spearman > 0 ở mọi ô) | Ô có tăng cường mây (B4, B6, B7): α giảm đúng chiều từ c = 0 đến 0,25–0,75 (B4: 0,834 → 0,769) và thấp hơn một chút trên mây thật, nhưng **tăng vọt ở c = 1** (B4: 0,884). Ô không tăng cường mây (B3, B5): α tăng đều theo c. Giải thích (hậu kiểm, không đăng ký trước): ở c = 1 nhúng quang học gần như hằng giữa các mẫu (tổng phương sai 0,006 so với 0,476 ảnh sạch; độ dài trung bình 0,997), nên phần α·h2 chỉ cộng một véc-tơ hằng, không đổi thứ hạng của mẫu trong từng lớp – thứ hạng do (1 − α)·h1 quyết định. Hệ quả: **độ lớn trung bình của α không phải thước đo mức dựa vào nguồn**; tính diễn giải được của cổng (1.10.5) không đứng vững ở dạng đã phát biểu. Nguồn: hypotheses/H13.json, scripts/gate_alpha.py |
| 09/10/2026 | H7 (bổ sung, mốc cùng năng lực) | B1 (S1-only, radar A tinh chỉnh) vs B_ref_ft (S2-only tinh chỉnh) | −0,1268 [−0,1352; −0,0997] | −0,2327 [−0,2475; −0,1467] | Vế "radar thua quang học" **đạt** khi so cùng năng lực | Xác nhận lưu ý ở dòng H7 ngày 07/10: việc B1 ngang B_ref (đóng băng) là do lệch năng lực. Cùng năng lực, radar thua rõ ở mọi nhóm, nặng nhất ở tail. Mây thật: +0,017 [−0,035; +0,043] (không khác). Phán quyết đăng ký của H7 (so với B_ref) giữ nguyên là "chấp nhận một phần"; dòng này là phân tích bổ trợ. Nguồn: hypotheses/H7_vs_Bref_ft.json |
| 09/10/2026 | (Holm, họ B) | 12 phép thử có hướng chính của H7, H9, H10 (+ mốc tinh chỉnh), H11, H12, H14 (hai cặp), H21, H22 (a, b, b-sạch); p bootstrap = 0 đặt bằng 0,001 | — | — | — | Giữ ý nghĩa: H9, H10, H10ft, H14, H14ft, H22a, H22b (p_adj = 0,012); H11 tại c = 1 (0,030); H22b ở c = 0 (0,048, sát ngưỡng). **Không qua Holm:** **H21** (p = 0,020 → p_adj = 0,054) → **đổi phán quyết thành "chưa đủ bằng chứng"**: F2 nhỉnh hơn F3 trên ảnh sạch không còn ý nghĩa sau hiệu chỉnh; **H12** chiều ngược (tail được lợi ít hơn head, p_adj = 0,054) → H12 vẫn bác bỏ nhưng chỉ ở dạng "không có bằng chứng tail được lợi hơn". H7 macro (0,244) như cũ. Phát biểu "không kém" (H8, MT1) và ngưỡng (H0, MT2) dựa trên CI, không thuộc họ; H13 là mô tả. Nguồn: hypotheses/holm_family_B.json |
| 09/10/2026 | (Tính lại sau sửa chỉ số) | 76 tệp so sánh / đường bền vững | — | — | **Không phán quyết đăng ký nào đổi** | Thay đổi duy nhất về nhãn phán quyết: B4_ft_B vs B4_ft trên mây thật (chỉ số phụ, không thuộc quy tắc chọn radar) từ "không kém" sang "chưa đủ bằng chứng" (+0,0151 [−0,0053; +0,0286]). Số mây thật cập nhật: **H14** cặp chính +0,1892 [+0,1313; +0,2284] (C1 0,653 vs R1 0,463), cặp tinh chỉnh +0,0690 [+0,0187; +0,1150] (C1_ft 0,683 vs R1_ft 0,614); H22b mây thật +0,0402 [+0,0026; +0,0561]; B4_ft vs B_ref_ft mây thật +0,0710 [+0,0509; +0,1124]. H12 cặp chính: p 0,018 → 0,032. **Holm họ B tính lại:** cùng kết luận – H21 p_adj 0,060 và H12 p_adj 0,064 không qua; mọi phát biểu khác giữ. CI tail rộng của MT3 cặp chính không đổi (−0,0005 [−0,0983; +0,1151]) → độ rộng là thật, không do lỗi |
| 10/10/2026 | **H23** (khối D) | D0 (C1_ft, R1_ft) vs dự đoán hằng nhóm WorldCover phổ biến nhất, ngày quang đãng, 3 vùng (468–486 ô/vùng, CI theo 15 khối 6 × 6 ô) | C1_ft F1 nhóm − mốc: sông Hồng +0,219 [+0,164; +0,268] · sông Cửu Long −0,146 [−0,197; −0,100] · Tây Nguyên −0,292 [−0,368; −0,215] | khớp nhóm trội − mốc (C1_ft): −0,568 · −0,377 · −0,704 (đều CI_hi < 0) | **Chấp nhận** (không chuyển giao; tiêu chí đạt ở 2/3 vùng: sông Cửu Long, Tây Nguyên) | R1_ft cùng mẫu hình (F1 −0,115 và −0,385 ở hai vùng đó). Sông Hồng: F1 vượt mốc chỉ vì nhãn đa nhóm (canh tác + xây dựng), nhóm trội sai (mô hình "xây dựng", WorldCover "canh tác" chiếm 56 %). Tây Nguyên: WorldCover 74 % "cây gỗ" (cà phê, cao su), mô hình gần như không nhận ra. Nguồn: paper/tables/block_d/d0_d1.json |
| 10/10/2026 | **H24** (khối D) | D1 (dịch radar về trung bình reBEN) vs D0, C1_ft, ngày nhiều mây, gộp 3 vùng (1 440 ô, 45 khối) | F1 nhóm +0,018 [−0,011; +0,049] | khớp nhóm trội +0,049 [−0,002; +0,102] | **Bác bỏ** (chưa đủ bằng chứng) | Lệch radar ~4,5 dB không phải nguyên nhân chính; danh mục lớp và cảnh quan chi phối. Nguồn: paper/tables/block_d/d0_d1.json |
| 10/10/2026 | **H25** (khối D) | D2 (thích nghi phía văn bản cho 8 nhóm WorldCover, giữ lại 1 vùng, luân phiên 3 lần): hợp nhất C1_ft vs chỉ quang học R1_ft, ngày nhiều mây, ô mây + bóng > 50 % (841 ô, 45 khối); và D2 C1_ft vs dự đoán hằng, ngày quang đãng | Vế 1: F1 nhóm **+0,107 [+0,064; +0,154]**, khớp nhóm trội +0,262 [+0,182; +0,346] · Vế 2: F1 +0,020 [−0,040; +0,085], nhóm trội −0,336 [−0,443; −0,233] | — | **Chấp nhận một phần** (vế 1 đạt, vế 2 không) | Sau khi thích nghi, ưu thế của hợp nhất dưới mây xuất hiện lại trên cảnh thật Việt Nam; nhưng mô hình đã thích nghi chưa vượt dự đoán hằng ngày quang đãng – Tây Nguyên kéo xuống (nhóm trội 0,140 vs mốc 0,912: cà phê/cao su là "cây gỗ" trong WorldCover). D3 (D2 + dịch radar): vế 1 +0,112 [+0,064; +0,164] / nhóm trội +0,340; vế 2 F1 +0,022 [−0,033; +0,086]. Sông Cửu Long D3: nhóm trội 0,903 (ngày quang đãng) và 0,852 (ngày nhiều mây) vs mốc 0,895. Một hạt giống, 30 epoch. Nguồn: paper/tables/block_d/d2_d3.json |
| 10/10/2026 | (A16, mốc ngoài) | GeoRSCLIP RS5M_ViT-B-32, RGB (DN/3 000), không mẫu, "a satellite image of {lớp}.", toàn bộ tập kiểm định | 0,3261 (không kiểm định) | tail 0,1284 | — (mốc, không phải giả thuyết) | Cao hơn MS-CLIP không mẫu (A0 0,2637): ở chế độ không mẫu, dữ liệu tiền huấn luyện ảnh – văn bản quan trọng hơn số kênh. Sau thích nghi, đa phổ đóng góp +0,020 (H20). Nguồn: zeroshot/A16.summary.json |
| 10/10/2026 | (E1 – chọn tốc độ học) | Công thức B4_ft, 10 % train, tập kiểm định, ảnh sạch: tốc độ học ViT 5·10⁻⁶ (E1a) / 10⁻⁵ (B4_ft) / 3·10⁻⁵ (E1b) | 0,7513 / 0,7634 / 0,7644 | tail 0,5609 / 0,5890 / 0,5852 | **Giữ 10⁻⁵** theo quy tắc (3·10⁻⁵ chỉ hơn 0,0010 < 0,002) | Tốc độ thấp hơn kém rõ (−0,012); tốc độ cao hơn không cải thiện. Nguồn: paper/tables/block_e/E1{a,b}.summary.json, block_b/B4_ft.summary.json |
| 10/10/2026 | **H6** | R2 (R1 + chỉ lớp nhúng mảnh 10 kênh học, tốc độ 10⁻⁴) vs R1, 100 % train, tập kiểm tra (119 825 mẫu, 46 ô MGRS) | −0,0061 [−0,0225; +0,0079] | −0,0523 [−0,1281; −0,0071] | **Bác bỏ** (vế "vĩ mô tốt hơn" không đạt) | Đánh đổi dự đoán có thật và mạnh hơn dự đoán: vi mô +0,0149 [+0,0079; +0,0211], head +0,0238 [+0,0161; +0,0369], tail **giảm** (p = 0,038, phép thử phụ, không đưa vào Holm họ A); tail − head −0,0761 [−0,1568; −0,0289]. Mây thật test: vĩ mô −0,0115 [−0,0340; +0,0433] (không khác). So với tinh chỉnh toàn bộ nhánh quang học (R1_ft: vĩ mô 0,714, tail 0,416), chỉ tinh chỉnh lớp nhúng không đủ. Nguồn: hypotheses/H6.json, H6_realcloud.json, block_c/R2.summary.json |
| 10/10/2026 | **H28** (khối F) | F1 (B4_ft + học bộ mã hoá văn bản, tốc độ 10⁻⁶) vs B4_ft, 10 % train, toàn bộ tập kiểm định (52 ô MGRS) | sạch −0,0030 [−0,0046; +0,0007] | khi mất quang học −0,0030 [−0,0071; +0,0001] | **Bác bỏ** (sạch không tốt hơn; khi mất quang học CI_lo < −0,005) | Vi mô xấu hơn ở cả hai chế độ (−0,0012; −0,0020); medium khi mất quang học −0,0073 [−0,0135; −0,0025]. Mở văn bản không thêm gì ở chế độ này. Nguồn: hypotheses/F1_vs_B4ft_{clean,absent}.json |
| 10/10/2026 | **H29** (khối F) | F2a (B4_ft + lớp nhúng radar tốc độ 10⁻⁴) vs B4_ft, như trên | sạch −0,0022 [−0,0055; +0,0014] | khi mất quang học **−0,0180 [−0,0210; −0,0123]** | **Bác bỏ** (chiều ngược) | Tốc độ học cao ở lớp nhúng radar làm *hại* chế độ chỉ radar, mạnh nhất ở tail (−0,036). Nguồn: hypotheses/F2a_vs_B4ft_{clean,absent}.json |
| 10/10/2026 | **H30** (khối F) | F2b (B4_ft + lớp nhúng phổ tốc độ 10⁻⁴) vs B4_ft, như trên | sạch **−0,0418 [−0,0513; −0,0297]** | head −0,0161, tail −0,0950 [−0,1316; −0,0270] | **Bác bỏ** dự đoán đánh đổi (head cũng giảm); **thành phần bị loại** | Khác H6 (R2, nhánh quang học đóng băng, head tăng): khi cả nhánh quang học đã học ở 10⁻⁵, đẩy riêng lớp nhúng lên 10⁻⁴ hại mọi nhóm. Quan sát hậu nghiệm, không phải phép thử: khi mất quang học F2b +0,0115 [+0,0046; +0,0158] – có thể vì nhánh quang học kém hơn nên mô hình dựa vào radar nhiều hơn (liên quan H35). Nguồn: hypotheses/F2b_vs_B4ft_{clean,absent}.json |
| 10/10/2026 | (Công thức E2) | Kết quả khối F | — | — | **Không thành phần nào của F được nhận**; E2 dùng nguyên công thức B4_ft / C1_ft, tốc độ học ViT 10⁻⁵ (E1) | Kết luận cho mục 3.x: ở chế độ này, mở rộng phần được học ra ngoài nhánh ảnh (văn bản, tốc độ riêng cho lớp nhúng) không cải thiện; đòn bẩy còn lại là lịch huấn luyện (E2) và dữ liệu (G1) |
| 11/10/2026 | (Quy tắc hội tụ, E2) | E2_C1, E2_R1: 20 epoch, 100 % train, mAP vĩ mô toàn bộ tập kiểm định mỗi 2 epoch | E2_C1: 0,795 (ep 2) → 0,793 → 0,773 → … → 0,716 (ep 20) · E2_R1: 0,794 (ep 2) → 0,778 → … → 0,742 (ep 14) → 0,746 (ep 20) | loss huấn luyện E2_C1 0,066 → 0,0004; E2_R1 0,057 → 0,0003 | **Đã hội tụ** theo quy tắc (epoch chọn = 2 ≤ 16); E2x không cần | Đúng chữ của quy tắc nhưng nghĩa thực tế là **quá khớp sớm**: mAP kiểm định đạt đỉnh ở epoch ≤ 2 rồi giảm đơn điệu trong khi loss huấn luyện về gần 0 (mô hình ghi nhớ tập huấn luyện). Epoch 1 không được chấm nên đỉnh có thể sớm hơn. Epoch 2 của lịch 20 epoch là điểm tốc độ học còn cao (cosine chưa giảm). E2_C1 mAP khi mất quang học: 0,669 (ep 2) → 0,678 (ep 4) → 0,637 (ep 20). Hệ số cổng α trung bình huấn luyện 0,68 → 0,30. Nguồn: block_e/E2_{C1,R1}.summary.json, block_e_runs/E2_*.log |
| 11/10/2026 | **H26** | E2_C1 vs C1_ft; E2_R1 vs R1_ft; tập kiểm tra (46 ô MGRS) | E2_C1 − C1_ft **−0,0147 [−0,0287; −0,0037]** · E2_R1 − R1_ft +0,0107 [−0,0008; +0,0192] | head −0,0075 / +0,0041 [+0,0018; +0,0068] | **Bác bỏ** (không cặp nào CI_lo > 0) | Huấn luyện dài hơn không cải thiện; với mô hình hợp nhất còn làm xấu đi. Lịch 5 epoch cosine (giảm tốc độ học về 0) tốt hơn hoặc ngang điểm tốt nhất của lịch 20 epoch → nút thắt là quá khớp, không phải thiếu huấn luyện. Mây thật: E2_C1 − C1_ft −0,0384 [−0,0573; +0,0015]. Nguồn: hypotheses/H26_*.json, E2C1_vs_C1ft_realcloud_test.json |
| 11/10/2026 | **H27** | E2_C1 vs E2_R1, tập kiểm tra | MT1 sạch −0,0073 [−0,0157; +0,0016] (không đạt "không kém") · MT2: R(0,5) 0,965 [0,951; 0,969] vs 0,720; mAP(c = 1) 0,621; AURC +0,278 [+0,259; +0,289] (đạt) · H14 mây thật +0,0242 [+0,0041; +0,0750] (đạt) | head sạch −0,0045 [−0,0079; −0,0020] | **Bác bỏ** (MT1 không đạt) – ưu thế dưới mây giữ nguyên, ưu thế trên ảnh sạch mất | Khi huấn luyện dài, nhánh S2-only quá khớp chậm hơn nhánh hợp nhất (hai tháp ViT, nhiều tham số hơn) nên cặp ở epoch 2 không còn tương đương với cặp 5 epoch. Không đổi kết luận chính (MT1–MT3, H14 ở khối C). Nguồn: hypotheses/H27_*.json, robustness_E2_C1_cloud_like_macro_vs_E2_R1.json, robustness_E2_R1_cloud_like_macro.json |
| 11/10/2026 | (Công thức cuối sau E2) | H26 bác bỏ | — | — | Công thức cuối **giữ C1_ft / R1_ft (5 epoch)** trừ khi G3 thắng; G4 (3 hạt giống) dùng công thức này; G3 so thêm (bổ sung) với C1_ft; G1, G5 giữ chọn epoch theo kiểm định | Số liệu khối C vẫn là số chính của khoá luận |
| 12/10/2026 | **H34** (G4) | C1_ft và R1_ft, hạt giống 0 (khối C), 1, 2; 100 % train; tập kiểm tra | mAP vĩ mô sạch: C1_ft 0,7325 / 0,7312 / 0,7302 → **0,7313 ± 0,0011** · R1_ft 0,7144 / 0,7215 / 0,7186 → **0,7182 ± 0,0036** | MT1 (CI_lo > −0,005) mọi hạt giống: +0,018 (khối C) · +0,0097 [+0,0076; +0,0184] · +0,0116 [−0,0011; +0,0167] · MT2: R(0,5) 0,957 / 0,956 / 0,959, mAP(c = 1) 0,631 / 0,628 / 0,631 · H14 mây thật: +0,069 · +0,110 [+0,017; +0,129] · +0,064 [+0,016; +0,081] | **Chấp nhận** (độ lệch chuẩn < 0,005; MT1, MT2, H14 đạt ở cả 3 hạt giống) | Gộp 3 hạt giống (bootstrap ô MGRS, 3 cặp): sạch +0,0131 [+0,0086; +0,0176] (tốt hơn, không chỉ "không kém"); mây thật +0,0809 [+0,0223; +0,0978], tail mây thật +0,0668 [+0,0035; +0,1468]; AURC +0,283 [+0,259; +0,292]; R(0,5) 0,957 [0,936; 0,963] vs 0,700. Mây mô phỏng c = 0,5: 0,7000 ± 0,0010 vs 0,5030 ± 0,0046; mất quang học 0,6309 ± 0,0021. **Lưu ý:** mây thật dao động lớn giữa hạt giống (C1_ft 0,683 / 0,714 / 0,661, ± 0,027; R1_ft ± 0,008) – tập nhỏ (1 369 patch, 23 ô) nên số mây thật phải báo cáo kèm độ lệch chuẩn. Nguồn: hypotheses/H34_*.json, robustness_*_3seeds.json, block_g/g4/ |
| 12/10/2026 | **H35** (G5) | G5_B3ft (không loại bỏ nguồn, không tăng cường mây) và G5_B4ft (có), 10 % train, 20 epoch, mAP vĩ mô toàn bộ tập kiểm định khi **mất quang học**, chấm mỗi 2 epoch (10 lần) | Hệ số góc theo epoch: B3ft **+0,0016 [+0,0010; +0,0026]** · B4ft +0,0003 [−0,0024; +0,0027] | mAP mất quang học B3ft 0,244 (ep 2) → 0,266 (ep 20); B4ft 0,524 → 0,600 (ep 6) → 0,569 (ep 20) | **Bác bỏ** (ô không cơ chế có hệ số góc dương, không âm) | Không thấy cạnh tranh giữa nguồn *theo thời gian*: mô hình không cơ chế không dồn dần vào quang học, mà ngay từ epoch 2 nhánh radar dùng một mình đã gần vô dụng (0,24 so với 0,52) – mất cân bằng là *tĩnh*, có từ đầu, và loại bỏ nguồn là thứ tạo ra khả năng dùng radar một mình. Hệ số cổng α (trọng số quang học) giảm theo thời gian ở cả hai ô (0,98 → 0,71; 0,96 → 0,53), ngược với dự đoán "dồn vào quang học". Quá khớp lặp lại: mAP sạch đạt đỉnh ở epoch 4 (B3ft 0,753) và 6 (B4ft 0,746) rồi giảm, loss huấn luyện → 0,0003–0,001. Nguồn: hypotheses/H35_absent_slopes.json, block_e_runs/G5_*.log, block_g/g5/ |
| 13/10/2026 | **H32** (G3) | G3 (giai đoạn 2 = công thức C1_ft khởi tạo từ C1 đã huấn luyện) vs C1_ft, tập kiểm tra | sạch **−0,0953 [−0,1183; −0,0788]** | mây thật −0,0905 [−0,1412; −0,0384] | **Bác bỏ** | G3 (sạch 0,637) còn kém cả C1 đóng băng (0,657). Loss huấn luyện G3 0,058 → 0,014 sau 5 epoch (C1_ft 0,080 → 0,045): tháp radar, cổng và vectơ ngữ cảnh được học thêm 5 epoch với tốc độ học khởi động lại (tổng 10 epoch) → quá khớp nặng, cùng cơ chế với E2. Hạn chế của thiết kế: chỉ thử một biến thể hai giai đoạn (giai đoạn 2 học lại mọi phần với tốc độ đầy đủ); biến thể giai đoạn 2 chỉ mở nhánh quang học, giữ đầu đã học, chưa thử – không kết luận chung về LP-FT. Nguồn: hypotheses/H32_G3_vs_C1ft_{clean,realcloud}.json, block_g/g3/G3.summary.json |
| 13/10/2026 | **H33** (G1) | Công thức cuối 5 epoch ở 10 / 25 / 50 / 100 % train (tập con lồng nhau), tập kiểm tra; 100 % = trung bình 3 hạt giống | Hợp nhất: 0,696 → 0,719 → 0,730 → 0,731 · S2-only: 0,684 → 0,706 → 0,719 → 0,718 | Δ hợp nhất − S2-only ở c = 0,5: +0,170 → +0,195 → +0,211 → +0,197; ở ảnh sạch +0,012 → +0,014 → +0,011 → +0,013 | **Chấp nhận** (đường tăng, ở 100 % trong độ lệch chuẩn giữa hạt giống; ưu thế hợp nhất dưới mây không co lại) | Đường học **bão hoà từ 50 %** ở cả hai mô hình (50 → 100 %: +0,001 / −0,001): thêm dữ liệu reBEN không còn cải thiện ở công thức này. Ưu thế hợp nhất trên ảnh sạch ổn định ~+0,013 ở mọi cỡ dữ liệu. Mây thật hợp nhất 0,643 → 0,658 → 0,659 → 0,686 ± 0,027; mất quang học 0,564 → 0,595 → 0,620 → 0,631 (tăng đều – nhánh radar dùng một mình hưởng lợi từ dữ liệu nhiều nhất). Nguồn: block_g/g1/*.summary.json, block_c, block_g/g4 |
| 13/10/2026 | **H31** (G0) | CROMA base (S1+S2, `joint_GAP`) và DOFA base (14 kênh S1+S2, bước sóng) đóng băng + lớp tuyến tính đa nhãn (BCE, 30 epoch, chọn epoch trên 20 000 patch kiểm định), 100 % train; tập kiểm tra một lần | CROMA sạch 0,637, mây thật 0,515 · DOFA 0,591, 0,433 | C1_ft − CROMA: sạch **+0,096 [+0,083; +0,130]**, mây thật **+0,168 [+0,115; +0,192]** · C1_ft − DOFA: +0,141 [+0,118; +0,179], +0,250 [+0,200; +0,283] | **Chấp nhận** | Phép so công bằng hơn với C1 (nhánh quang học đóng băng, như thăm dò tuyến tính): vẫn tốt hơn – CROMA sạch +0,020 [+0,010; +0,041], mây thật +0,138 [+0,075; +0,164]; DOFA +0,066, +0,220. Tail sạch C1 vs CROMA không khác (−0,007 [−0,031; +0,055]). Khoảng cách lớn nhất ở mây thật: mô hình nền không được huấn luyện với loại bỏ nguồn / tăng cường mây. Giới hạn: mô hình nền chỉ được thăm dò tuyến tính, không tinh chỉnh; DOFA dùng giá trị giữ chỗ 3,75 cho VV, VH (theo trọng số v1). Nguồn: hypotheses/H31_*.json, block_g/g0/ |
| 13/10/2026 | **H36** (khối H) | H_rad (B4_ft + 2 câu cơ chế radar mỗi lớp, khung "A Sentinel-1 radar image of …") vs B4_ft, 10 % train, toàn bộ tập kiểm định | sạch −0,0002 [−0,0036; +0,0024] (không kém) | khi mất quang học **−0,0077 [−0,0116; −0,0030]**, tail −0,0251 [−0,0362; −0,0089] | **Bác bỏ** (chiều ngược) | Đúng rủi ro ghi trước (như H3): khi ngữ cảnh đã học, câu mô tả thêm không giúp – ở đây còn làm hại chế độ chỉ radar, tập trung ở lớp hiếm: bãi cát −0,045, cây bụi thạch nam −0,029, cây lâu năm −0,021, đầm lầy ven biển −0,020, đầm lầy nội địa −0,017; các lớp nước, đô thị, rừng (nơi câu radar mô tả rõ nhất) gần như không đổi (±0,006). Giải thích khả dĩ: trung bình 5 câu kéo véc-tơ văn bản của lớp về phía câu radar mà bộ mã hoá văn bản CLIP (huấn luyện trên ảnh – câu quang học) không hiểu, làm loãng phần mô tả quang học. Mây thật (kiểm định) −0,0074 [−0,0181; +0,0263]. Thành phần **không** đưa vào mô hình cuối. Nguồn: hypotheses/H36_{clean,absent,realcloud}.json, block_h/ |
| 13/10/2026 | **H37** (khối H) | D4 (thích nghi phía văn bản với mô tả cảnh quan Việt Nam) vs D2 (mô tả ghép từ lớp reBEN), C1_ft, giữ lại 1 vùng, luân phiên 3 lần, chạy lại D2 trong cùng lượt (1 440 ô, 45 khối) | F1 nhóm: ngày quang −0,0016 [−0,0081; +0,0045] · ngày mây −0,0038 [−0,0098; +0,0013] | Tây Nguyên ngày quang: F1 −0,0133 [−0,0246; −0,0039], khớp nhóm trội −0,0247 [−0,0406; −0,0103] (khớp nhóm trội D4 0,111 vs mốc 0,912) · D4 − dự đoán hằng, ngày quang: F1 +0,020 [−0,040; +0,087], nhóm trội −0,341 | **Bác bỏ** (không ngày nào CI_lo > 0; Tây Nguyên còn kém hơn) | Mô tả đúng cảnh quan (cà phê, cao su, lúa nước, ao nuôi) không sửa được thất bại ở Tây Nguyên → nút thắt nằm ở **phía ảnh**: véc-tơ ảnh học trên reBEN không tách được vườn cây lâu năm nhiệt đới khỏi các nhóm khác, nên đổi câu chữ phía văn bản không đủ. Hướng còn lại: thích nghi phía ảnh bằng ít nhãn trong nước (học ít mẫu). **Lưu ý tái lập:** D2 chạy lại cho số khác lần 10/10 tới 0,02 F1 mỗi vùng (ví dụ sông Hồng ngày quang 0,742 → 0,723) do tính toán GPU không tất định trong bước thích nghi – nhỏ so với hiệu ứng H25 (+0,107) nhưng phải báo cáo. Nguồn: block_d/d4.json |
| 13/10/2026 | **H38** (khối H) | D5 (D2 + bộ chuyển đổi dư phía ảnh 512 × 512) vs D2, C1_ft, toàn bộ nhãn 2 vùng, giữ lại vùng thứ 3, luân phiên 3 lần (1 440 ô, 45 khối) | F1 nhóm: ngày quang **−0,030 [−0,049; −0,011]** · ngày mây **−0,038 [−0,055; −0,024]** | khớp nhóm trội: ngày quang +0,038 [−0,006; +0,082], ngày mây +0,014; Tây Nguyên +0,140 [+0,095; +0,186] (quang), +0,097 [+0,056; +0,136] (mây) | **Bác bỏ** (F1 nhóm kém hơn ở cả hai ngày) | Đánh đổi: bộ chuyển đổi cải thiện nhóm trội (đúng chỗ Tây Nguyên thất bại: 0,138 → 0,278) nhưng làm xấu tập nhãn đa nhóm – bộ chuyển đổi đầy đủ học trên 2 vùng khớp quá mức với cảnh quan của chúng, kém khi sang vùng thứ 3. Đường ít mẫu (mô tả, trung bình 3 lần bốc, gộp 3 vùng; F1 nhóm ngày quang): D2 0,600 / 0,628 / 0,695 và D5 0,614 / 0,650 / 0,708 ở k = 1 / 4 / 16 – với ít nhãn, bộ chuyển đổi nhỉnh hơn; với toàn bộ nhãn thì kém. **Kiểm tra lại H25 với D5:** hợp nhất − chỉ quang học, ngày mây, ô mây + bóng > 50 %: F1 +0,076 [+0,046; +0,112], nhóm trội +0,219 [+0,139; +0,308] – ưu thế hợp nhất dưới mây giữ nguyên. D5 vs dự đoán hằng (ngày quang): F1 −0,013 [−0,081; +0,059], nhóm trội −0,298. Chạy lại D2 trong lượt này lệch lần trước ≤ 0,02 / vùng (đã ghi ở H37). Nguồn: block_d/d5.json |
| 13/10/2026 | (Mô hình cho sản phẩm – Việt Nam) | H37, H38 bác bỏ | — | — | Sản phẩm dùng **D2** (thích nghi phía văn bản, mô tả ghép từ lớp reBEN) trên ảnh C1_ft, huấn luyện lại trên ô của **cả 3 vùng** để xuất | Phát biểu phạm vi: chuyển giao sang vùng **chưa có nhãn** chưa vượt dự đoán hằng ở ngày quang; lợi ích được đo là độ ổn định dưới mây (H25) |
| 13/10/2026 | **H39** (khối H) | Bản đồ zero-shot theo câu tự do, C1_ft, câu chung, ngày mây, 6 cảnh Việt Nam gộp (1 440 ô, khối 6 × 6), AUC cho sự có mặt của nhóm WorldCover | nước **0,838 [0,747; 0,953]** · cây gỗ **0,622 [0,516; 0,720]** · canh tác **0,806 [0,769; 0,844]** · xây dựng **0,859 [0,815; 0,900]** | hợp nhất − chỉ quang học, ngày mây: nước **+0,189 [+0,096; +0,318]**, canh tác **+0,303 [+0,227; +0,378]**, xây dựng **+0,186 [+0,114; +0,254]**, cây gỗ +0,002 | **Chấp nhận** (CI_lo > 0,5 ở cả 4 nhóm) | Ngày quang (C1_ft, câu chung): 0,849 / 0,735 / 0,701 / 0,928; chỉ quang học ngày mây gần đoán mò với canh tác (0,503) – ưu thế bền vững với mây của hợp nhất cũng có ở chế độ zero-shot. Câu Việt Nam (mô tả): nước 0,900 / 0,857 (tốt hơn câu chung), xây dựng 0,884 / 0,850; nhưng "flooded rice paddies" 0,430 (ngày quang, **dưới mức đoán**) / 0,691, "rubber and coffee plantations" 0,693 / 0,502 – các khái niệm riêng của Việt Nam mà mô hình chưa thấy là điểm yếu, nhất quán với H37. Cây gỗ yếu nhất (cà phê, cao su – xem H23). Nguồn: block_h/h39_zeroshot.json |
| 14/10/2026 | (Đối chiếu CI, việc 15) | Mọi khoảng [lo; hi] trong bản thảo khoá luận so với `paper/tables/**/*.json` (82 khoảng) | — | — | **Không phán quyết nào đổi** (delta khớp ở mọi dòng) | Ba dòng của bảng này còn cận CI trước lần tính lại ngày 09/10; số đúng theo JSON: **H20** A6 vs A15 macro +0,0204 [**+0,0142**; +0,0243] (`H20.json`); **H22** phần 2, c = 1: +0,0506 [**+0,0302**; +0,0584] (`H22_B11_vs_B3_c1.json`); **H12** cặp tinh chỉnh +0,0541 [−0,0744; **+0,1235**] (`H12_C1_ft_vs_R1_ft_c075.json`). Bản thảo 3.2, 3.4 (LM-CLIP: +0,0450 [+0,0326; +0,0466]), 3.6 đã sửa theo JSON. Số trích vào khoá luận lấy theo JSON, không theo các dòng cũ |

## 8. Cơ sở lập luận của khối G (lập 10/10/2026, trước mọi lượt chạy của khối G)

Lập luận gốc khi đăng ký khối G: mức bằng chứng lúc đó, định nghĩa hội tụ, cơ sở lý thuyết của H31–H35.

### 8.1. Hướng đi đã được chứng minh đến đâu (tại thời điểm đăng ký)

Hướng đi của đề án gồm ba luận điểm: (L1) mô hình thị giác – ngôn ngữ đa phổ thích nghi bằng prompt và hàm mất mát
đuôi dài phân lớp tốt reBEN; (L2) hợp nhất radar vào cùng không gian ngôn ngữ không hại ảnh sạch; (L3) với cơ chế huấn
luyện phù hợp, hợp nhất bền vững với mây, kể cả mây thật.

| Mức bằng chứng | Luận điểm | Căn cứ |
|---|---|---|
| **Chắc chắn** (100 % dữ liệu, kiểm tra một lần, CI theo ô MGRS, qua Holm) | Hợp nhất + loại bỏ nguồn + tăng cường mây tốt hơn S2-only cùng chế độ trên ảnh sạch, mây mô phỏng, mây thật (MT1, MT2, H14) | khối C |
| | Tinh chỉnh toàn bộ nhánh ảnh là đòn bẩy lớn nhất trên ảnh sạch (+0,09 vĩ mô) | khối B, C |
| | Hàm mất mát bất đối xứng là đòn bẩy chính cho nhóm hiếm trong học prompt (H4) | khối A, 3 hạt giống |
| **Có bằng chứng nhưng trong chế độ hạn chế** | Thứ tự các kiến trúc hợp nhất (F3 > F1; F2 không hơn F3), vai trò của từng cơ chế bền vững (H9, H10, H21, H22) | 10 % dữ liệu, 5 epoch, 1 hạt giống |
| | Giá trị tuyệt đối của mô hình cuối (sạch 0,732) | 5 epoch, loss còn giảm, 1 hạt giống |
| **Chưa có bằng chứng** | Mô hình đã hội tụ; ưu thế hợp nhất không phụ thuộc vào việc huấn luyện ngắn hay ít dữ liệu | chưa có đường kiểm định theo epoch / theo lượng dữ liệu |
| | Kết quả ổn định giữa các lần huấn luyện | khối B, C chỉ 1 hạt giống |
| | Đề án tốt hơn các mô hình nền viễn thám không có ngôn ngữ (CROMA, DOFA) | chưa chạy theo giao thức mới |
| | Cách mở dần nhánh ảnh tối ưu (đóng băng → mở, hay mở ngay) | chưa so |

Hàng "chưa có bằng chứng" là phạm vi của khối G.

### 8.2. "Hội tụ" nghĩa là gì và đo thế nào

Bài toán huấn luyện mạng sâu là không lồi; không có phương pháp nào bảo đảm hay kiểm chứng được *cực tiểu toàn cục*
(mục 1.6.1, 1.6.13). Điều kiểm chứng được – và là điều khoá luận cần – là bốn điều kiện thực nghiệm sau. Một kết luận
về "mô hình tốt nhất" chỉ được viết khi cả bốn được kiểm tra:

| Điều kiện | Câu hỏi | Cách đo | Thí nghiệm |
|---|---|---|---|
| (a) Không bị giới hạn bởi lịch huấn luyện | Huấn luyện thêm có còn tăng hiệu năng kiểm định? | Đường mAP kiểm định theo epoch phẳng trước khi lịch kết thúc (epoch chọn ≤ 80 % tổng epoch) | E2 (20 epoch), E2x (40 epoch nếu cần) |
| (b) Không bị giới hạn bởi tốc độ học | Tốc độ học có ở vùng tốt? | Dò ×0,5 / ×1 / ×3 | E1 (xong: giữ 10⁻⁵) |
| (c) Không bị giới hạn bởi dữ liệu | Thêm dữ liệu còn giúp? Ưu thế hợp nhất có co lại khi nhiều dữ liệu? | Đường học theo 10 / 25 / 50 / 100 % dữ liệu | G1 |
| (d) Ổn định | Kết quả có lặp lại giữa các lần chạy? | 3 hạt giống cho cấu hình cuối | G4 |

Ngoài ra, khoảng cách giữa hiệu năng huấn luyện và kiểm định theo epoch (mục 1.6.1, 1.6.5) cho biết khi nào mô hình bắt
đầu quá khớp; nó được báo cáo cùng đường kiểm định.

### 8.3. Giả thuyết mới, cơ sở lý thuyết và thí nghiệm

Thiết kế G1, G3 trong bảng dưới được sửa trước khi chạy (12/10/2026, mục 6); kết quả H31–H35: mục 7.

| ID | Phát biểu (dự đoán) | Cơ sở lý thuyết | Thí nghiệm | Tiêu chí chấp nhận | GPU |
|---|---|---|---|---|---|
| **H26, H27** (đã đăng ký) | Huấn luyện dài cải thiện mô hình có nhánh ảnh được học; ưu thế hợp nhất giữ nguyên | 1.6.1, 1.6.13 | E2 | như sổ đăng ký | ≈ 24 h |
| **H28–H30** (đã đăng ký) | Mở thêm bộ mã hoá văn bản / tốc độ học riêng cho lớp nhúng radar, phổ | 1.6.11, 1.6.12, 1.7.2 | F1, F2a, F2b | như sổ đăng ký | ≈ 2 h |
| **H31** | Đề án tốt hơn mô hình nền viễn thám đa nguồn không có ngôn ngữ ở cùng giao thức thăm dò tuyến tính | 1.6.10 (mô hình nền viễn thám), 1.10.9 | G0: CROMA S1+S2 và DOFA, nhúng đóng băng + lớp tuyến tính đa nhãn, 100 % dữ liệu, tập kiểm tra một lần | C1_ft tốt hơn từng mô hình nền ở ảnh sạch **và** mây thật (CI_lo > 0) | ≈ 4 h |
| **H32** | Huấn luyện hai giai đoạn (nhánh quang học đóng băng tới hội tụ rồi mới mở) tốt hơn mở ngay từ đầu ở dữ liệu ngoài phân phối, không kém ở trong phân phối | 1.6.11–1.6.12 (huấn luyện nhiều giai đoạn, quên thảm hoạ); biến dạng đặc trưng khi tinh chỉnh toàn bộ (LP-FT) – *cần bổ sung vào 1.6.12* | G3: C1 20 epoch (đóng băng) → mở nhánh quang học thêm 10 epoch; so với E2_C1 cùng tổng số bước | sạch không kém (CI_lo > −0,005) **và** mây thật tốt hơn (CI_lo > 0) | ≈ 13 h |
| **H33** | Hiệu năng tăng theo lượng dữ liệu cho cả hai mô hình, và ưu thế hợp nhất dưới mây không co lại khi dữ liệu tăng | 1.6.1 (khoảng cách khái quát hoá theo N); 1.4.4 | G1: C1_ft và R1_ft ở 25 % và 50 % dữ liệu (công thức E2, chọn epoch theo kiểm định), cộng 10 % (B4_ft, B_ref_ft) và 100 % (E2) | đường đơn điệu tăng; Δ(hợp nhất − S2-only) ở c = 0,5 không giảm có ý nghĩa từ 10 % lên 100 % | ≈ 10 h |
| **H34** | Kết quả của cấu hình cuối ổn định giữa các lần huấn luyện | 1.12.10, 1.12.12 | G4: cấu hình thắng ở E2 / G3, thêm 2 hạt giống cho cả hợp nhất và S2-only | độ lệch chuẩn vĩ mô giữa hạt giống < 0,005; MT1, MT2, H14 đạt ở **mọi** hạt giống | ≈ 40 h |
| **H35** | Khi huấn luyện dài, mô hình hợp nhất không có loại bỏ nguồn ngày càng dựa vào quang học (cạnh tranh giữa nguồn); loại bỏ nguồn ngăn hiện tượng này | 1.10.2, 1.10.8, 1.11.3; học "tham lam" / mất cân bằng giữa nguồn – *cần bổ sung vào 1.10.8* | G5: B3_ft-như (không cơ chế) và B4_ft-như (có cơ chế), 10 % dữ liệu, 20 epoch, chấm kiểm định sạch và **mất quang học** mỗi 2 epoch | mAP khi mất quang học của bản không cơ chế giảm theo epoch (hệ số góc < 0) trong khi bản có cơ chế không giảm | ≈ 5 h |

### 8.4. Thứ tự thực hiện và quy tắc ra quyết định

| Thứ tự | Việc | Phụ thuộc | Ra quyết định |
|---|---|---|---|
| 1 | Khối F (H28–H30) | — | thành phần được chấp nhận vào công thức E2 |
| 2 | G0 mô hình nền (H31) – chạy được song song về mặt nội dung, GPU tuần tự | — | xếp hạng đề án so với mô hình nền |
| 3 | E2_C1, E2_R1 (H26, H27) + quy tắc hội tụ | 1 | nếu chưa hội tụ ở 20 epoch → E2x (40 epoch) |
| 4 | G5 cạnh tranh giữa nguồn (H35) | — | giải thích vai trò của loại bỏ nguồn trên trục thời gian |
| 5 | G3 hai giai đoạn (H32) | 3 | công thức cuối = phương án tốt hơn giữa E2 và G3 (sạch không kém, mây thật tốt hơn) |
| 6 | G1 đường học theo dữ liệu (H33) | 5 | — |
| 7 | G4 ba hạt giống cho công thức cuối (H34) | 5 | số liệu cuối của khoá luận là trung bình ± độ lệch chuẩn |

Nếu thiếu thời gian, cắt theo thứ tự ngược: G1 trước, rồi G5; G4 và E2 là bắt buộc vì chúng trả lời trực tiếp hai lỗ
hổng lớn nhất (hội tụ, ổn định).
