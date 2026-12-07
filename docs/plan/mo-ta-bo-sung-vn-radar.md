# Mô tả bổ sung: cảnh quan Việt Nam và cơ chế radar — ĐÃ DUYỆT 13/10/2026

Lập 13/10/2026. Hai bộ mô tả mức lớp, viết tay theo đúng ba quy tắc của mục 1.2.9a / 2.3.2 đã áp dụng cho
`MECHANISM_DESCRIPTIONS`:

1. Mô tả **cơ chế vật lý** (hình dạng đường phổ, kiểu tán xạ), **không** ghi giá trị chỉ số, ngưỡng hay số dB.
2. Tên kênh / phân cực viết bằng chữ (bộ tách từ CLIP không hiểu "B08", "VH").
3. Lớp gộp liệt kê cơ chế của các thành phần.

Câu viết bằng tiếng Anh vì bộ mã hoá văn bản MS-CLIP chỉ hiểu tiếng Anh; bản dịch tiếng Việt đi kèm để duyệt.
Sau khi duyệt (sửa, bỏ, thêm câu), câu chữ được chốt vào mã **trước** khi chạy; mọi sửa sau khi chạy phải
ghi vào nhật ký thay đổi của sổ đăng ký. Giả thuyết và tiêu chí: [gia-thuyet-va-thi-nghiem.md](gia-thuyet-va-thi-nghiem.md),
khối H.

---

## Bộ 1 — Mô tả 8 nhóm lớp phủ theo cảnh quan Việt Nam (H37)

Dùng trong khung thích nghi D2 (8 nhóm ESA WorldCover, học lại ngữ cảnh văn bản, ảnh giữ nguyên). Khung câu giữ
nguyên: `A Sentinel-2 image of {nhóm}: {mô tả}.` Hiện D2 dùng mô tả châu Âu của các lớp reBEN thành viên (ví dụ nhóm
"tree" = mô tả rừng lá rộng / lá kim / hỗn giao), nên không có câu nào nói về cà phê, cao su, lúa nước hay ao nuôi –
nguyên nhân khả dĩ của thất bại ở Tây Nguyên (H25 vế 2).

| Nhóm (mã WorldCover) | Câu (tiếng Anh, đưa vào mô hình) | Nghĩa |
|---|---|---|
| **built-up** (50) | dense rows of narrow houses with metal and tile roofs, with no red edge and a flat spectrum | dãy nhà ống mái tôn, mái ngói; không có bờ đỏ, phổ phẳng |
| | villages of houses and gardens embedded among rice fields | làng xen vườn nằm giữa đồng lúa |
| | roads, industrial zones and concrete yards bright across visible and shortwave infrared | đường, khu công nghiệp, sân bê tông sáng từ khả kiến tới SWIR |
| **cropland** (40) | flooded rice paddies early in the season, dark in near-infrared and shortwave infrared because of standing water | ruộng lúa ngập nước đầu vụ, tối ở NIR và SWIR do nước |
| | rice canopy at full growth with a deep red absorption and a steep red edge to a high near-infrared plateau | lúa đang thì sinh trưởng mạnh: hấp thụ đỏ sâu, bờ đỏ dốc, NIR cao |
| | small parcels separated by narrow earthen bunds, alternating between water, green rice and harvested stubble | thửa nhỏ ngăn bằng bờ đất, xen kẽ nước, lúa xanh và gốc rạ |
| | upland annual crops such as maize and cassava over reddish bare soil | cây hằng năm vùng đồi (ngô, sắn) trên nền đất đỏ |
| **tree** (10) | closed natural forest canopy with strong near-infrared scattering and low shortwave infrared | rừng tự nhiên tán kín: tán xạ NIR mạnh, SWIR thấp |
| | rubber and cashew plantations of evenly spaced trees in regular rows | rừng trồng cao su, điều: cây cách đều, theo hàng |
| | coffee and pepper gardens of dense shrubs and shade trees over reddish basalt soil | vườn cà phê, hồ tiêu: cây bụi dày và cây che bóng trên đất đỏ bazan |
| | acacia and eucalyptus plantations in blocks of uniform canopy | rừng trồng keo, bạch đàn thành lô tán đồng đều |
| **grassland** (30) | open grass and herbaceous cover with a red edge but no tall canopy shadowing | cỏ, cây thân thảo: có bờ đỏ, không bóng tán cao |
| | dry grassland on hills with elevated shortwave infrared in the dry season | đồi cỏ khô, SWIR tăng vào mùa khô |
| | grassy dikes, fallow land and abandoned fields | đê cỏ, đất bỏ hoá, ruộng bỏ |
| **shrubland** (20) | low shrubs and regrowth after forest clearing, with uneven canopy cover | cây bụi, thảm tái sinh sau phát rừng, tán không đều |
| | a vegetation red edge mixed with exposed soil between bushes | bờ đỏ thực vật lẫn đất trống giữa các bụi |
| | degraded hill vegetation between grassland and forest | thảm thực vật đồi thoái hoá, giữa cỏ và rừng |
| **bare** (60) | sand bars along rivers and sandy beaches bright from visible to shortwave infrared | bãi bồi cát ven sông, bãi biển sáng từ khả kiến tới SWIR |
| | bare reddish soil of cleared land and construction sites with no red edge | đất đỏ trống của đất mới phát quang, công trường; không bờ đỏ |
| | a smooth soil curve rising toward the shortwave infrared without vegetation | đường phổ đất trơn tăng dần về SWIR, không có thực vật |
| **water** (80) | rivers carrying suspended sediment, brownish and brighter in visible light than clear water | sông nhiều phù sa, màu nâu, sáng hơn nước trong ở khả kiến |
| | rectangular aquaculture ponds for shrimp and fish separated by thin dikes | ao nuôi tôm, cá hình chữ nhật ngăn bằng bờ mảnh |
| | lakes and reservoirs absorbing strongly from the near-infrared onward | hồ, hồ chứa hấp thụ mạnh từ NIR trở đi |
| **wetland** (90, 95) | mangrove forest along the coast with a vegetation red edge over tidal water | rừng ngập mặn ven biển: bờ đỏ thực vật trên nền nước triều |
| | tidal mudflats and marshes mixing wet sediment, water and salt-tolerant plants | bãi bồi triều, đầm lầy: bùn ướt, nước, cây chịu mặn |
| | seasonally flooded wetland vegetation with near-infrared and shortwave infrared reduced by water | thảm ngập theo mùa, NIR và SWIR giảm do nước |

*26 câu. Lưu ý: (i) cà phê xếp vào "tree" là theo WorldCover (cây che bóng + tán liên tục);
(ii) ao nuôi xếp vào "water" theo WorldCover; (iii) có thiếu cảnh quan nào của ba vùng thử nghiệm không (ví dụ rừng
tràm, ruộng muối, nghĩa trang, mái nhà kính).*

---

## Bộ 2 — Mô tả cơ chế radar cho 19 lớp reBEN (H36)

Hiện cả 57 câu chỉ mô tả vật lý quang học, nhưng véc-tơ văn bản được so với ảnh **hợp nhất** (gồm cả nhánh radar).
Bộ này thêm 2 câu cơ chế tán xạ C-band cho mỗi lớp, khung `A Sentinel-1 radar image of {lớp}: {mô tả}.`, gộp với 3
câu quang học thành 5 câu / lớp, trung bình trong không gian nhúng như cũ.

| Lớp | Câu radar (tiếng Anh) | Nghĩa |
|---|---|---|
| Urban fabric | bright radar returns from double bounce between building walls and the ground | phản xạ hai lần tường – mặt đất cho tín hiệu sáng |
| | strong co-polarised backscatter with a speckled, high-contrast texture | tán xạ đồng phân cực mạnh, kết cấu lốm đốm tương phản cao |
| Industrial or commercial units | very bright radar points from large metal roofs and structures | điểm rất sáng từ mái và kết cấu kim loại lớn |
| | double bounce from buildings next to dark smooth paved surfaces | phản xạ hai lần cạnh mặt bê tông phẳng tối |
| Arable land | radar backscatter that changes with soil moisture, roughness and crop growth through the season | tán xạ thay đổi theo ẩm đất, độ nhám, sinh trưởng cây trồng |
| | smooth bare fields dark in cross-polarised radar | ruộng trống phẳng tối ở phân cực chéo |
| Permanent crops | regular rows of trees giving moderate volume scattering in cross-polarised radar | hàng cây đều cho tán xạ khối vừa ở phân cực chéo |
| | a periodic radar texture from the row structure | kết cấu tuần hoàn do cấu trúc hàng |
| Pastures | low to moderate radar backscatter from a smooth, short grass surface | tán xạ thấp – vừa từ mặt cỏ ngắn, phẳng |
| | weak cross-polarised return because there is little vegetation volume | phân cực chéo yếu vì ít khối thực vật |
| Complex cultivation patterns | radar backscatter varying sharply between neighbouring parcels | tán xạ đổi đột ngột giữa các thửa kề nhau |
| | a patchwork of smooth and rough surfaces | khảm mặt phẳng và mặt nhám |
| Land principally occupied by agriculture, … | a mixture of field returns and stronger volume scattering from woodland patches | lẫn tín hiệu ruộng và tán xạ khối mạnh hơn từ đám rừng |
| | uneven cross-polarised backscatter across the area | phân cực chéo không đồng đều |
| Agro-forestry areas | isolated tree crowns giving bright radar spots over a darker field background | tán cây rải rác thành chấm sáng trên nền ruộng tối |
| | a mixture of volume and surface scattering | lẫn tán xạ khối và tán xạ mặt |
| Broad-leaved forest | strong volume scattering in cross-polarised radar from the canopy | tán xạ khối mạnh ở phân cực chéo từ tán |
| | a homogeneous, moderately bright radar texture | kết cấu đồng nhất, sáng vừa |
| Coniferous forest | strong cross-polarised volume scattering from dense needle-leaved crowns | tán xạ khối phân cực chéo mạnh từ tán lá kim dày |
| | a stable radar return that changes little between seasons | tín hiệu ổn định, ít đổi theo mùa |
| Mixed forest | strong cross-polarised volume scattering from a closed canopy | tán xạ khối phân cực chéo mạnh từ tán kín |
| | a homogeneous radar texture like other forests | kết cấu đồng nhất như các loại rừng khác |
| Natural grassland and sparsely vegetated areas | weak radar backscatter from sparse vegetation over soil or rock | tán xạ yếu từ thực vật thưa trên đất, đá |
| | rough rocky surfaces brighter in co-polarised radar | mặt đá nhám sáng hơn ở đồng phân cực |
| Moors, heathland and sclerophyllous vegetation | low shrubs giving weak volume scattering in cross-polarised radar | cây bụi thấp cho tán xạ khối yếu |
| | surface scattering from soil between shrubs | tán xạ mặt từ đất giữa các bụi |
| Transitional woodland, shrub | cross-polarised backscatter between that of grassland and forest | phân cực chéo nằm giữa cỏ và rừng |
| | an irregular radar texture from uneven young trees | kết cấu không đều do cây non chiều cao khác nhau |
| Beaches, dunes, sands | dry sand dark and smooth in radar | cát khô tối, phẳng |
| | a sharp radar boundary with the adjacent water or vegetation | ranh giới rõ với nước hoặc thực vật kề bên |
| Inland wetlands | dark specular water patches mixed with brighter vegetation in radar | mảng nước phản xạ gương tối xen thực vật sáng hơn |
| | bright double bounce where vegetation stands in water | phản xạ hai lần sáng nơi thực vật đứng trong nước |
| Coastal wetlands | dark tidal water and wet flats in radar, changing with the tide | nước triều, bãi ướt tối, thay đổi theo triều |
| | brighter returns from marsh vegetation standing in water | tín hiệu sáng hơn từ cây đầm lầy đứng trong nước |
| Inland waters | a very dark radar return because calm water reflects the signal away from the sensor | rất tối vì mặt nước lặng phản xạ tín hiệu đi nơi khác |
| | smooth water with bright edges at the banks | mặt nước phẳng, bờ sáng |
| Marine waters | a dark radar surface that brightens with wind-roughened waves | mặt tối, sáng lên khi gió làm nhám sóng |
| | a uniform texture with no volume scattering | kết cấu đồng nhất, không tán xạ khối |

*38 câu. Lưu ý: các câu dùng thuật ngữ "co-polarised / cross-polarised" thay cho VV / VH; bộ
mã hoá CLIP có thể không hiểu sâu các thuật ngữ này – đó chính là điều H36 đo.*
