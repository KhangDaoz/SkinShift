# 0003. Chọn và xử lý trường lâm sàng

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-13
- **Người quyết định:** KhangDaoz
- **Liên quan:** [plan chạy toàn bộ pipeline](../plans/2026-12-13-chay-toan-bo-pipeline.md)

## Bối cảnh

E1 và E2 ghép thông tin lâm sàng với đặc trưng ảnh. HAM10000 chỉ có tuổi, giới và vị trí. PAD-UFES-20 có khoảng 21 trường, nhưng nhiều trường lộ nhãn:

- `biopsed` luôn đúng với BCC, SCC và MEL.
- 13 trường, gồm `gender`, `fitspatrick` và hai đường kính, chỉ thiếu ở ACK, NEV và SEK. Ở BCC, SCC và MEL, các trường này không thiếu ảnh nào.
- Giá trị `UNK` của `grew` và `changed` chiếm 31–39% ở BCC và SCC, nhưng chỉ 0,8% ở ACK và 3,4% ở SEK.
- HAM10000 có 39 ảnh ghi tuổi 0, 57 ảnh thiếu tuổi và 234 ảnh có vị trí `unknown`.

## Các lựa chọn

### Lựa chọn 1: dùng mọi trường, kèm cờ thiếu

- Ưu điểm: nhiều thông tin nhất.
- Nhược điểm: cờ thiếu gần như cho biết nhãn, nên kết quả cao nhưng không đúng.

### Lựa chọn 2: chỉ dùng trường không thiếu theo lớp, giữ cả 6 triệu chứng

- Ưu điểm: không rò rỉ qua việc thiếu dữ liệu, giữ được triệu chứng do bệnh nhân kể.
- Nhược điểm: `UNK` của `grew` và `changed` vẫn mang một phần thông tin về nhãn trước khi được điền.

### Lựa chọn 3: như lựa chọn 2 nhưng bỏ `grew` và `changed`

- Ưu điểm: giảm rủi ro rò rỉ thêm một bước.
- Nhược điểm: mất hai triệu chứng có giá trị lâm sàng.

## Quyết định

Chọn lựa chọn 2.

| Tập trường | Trường | Dùng ở |
| --- | --- | --- |
| `common` | tuổi, vị trí gom 5 nhóm (đầu cổ, thân, chi trên, chi dưới, khác) | E1, E2 bối cảnh đổi miền |
| `pad` | `common` và `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation` | E2 bối cảnh cùng miền |

Mọi bước điền thiếu fit trên train:

- Tuổi 0 và tuổi thiếu coi là thiếu, điền trung vị và thêm cờ thiếu. Tuổi chỉ thiếu ở HAM10000 và không thiếu theo lớp.
- Vị trí `unknown` hoặc thiếu thành nhóm `missing`, rồi one-hot.
- `UNK` của triệu chứng điền giá trị phổ biến nhất, không thêm cờ thiếu.

XGBoost nhận cùng dữ liệu đã điền thiếu như các bộ phân loại khác, không dùng cơ chế xử lý giá trị thiếu riêng, để so sánh công bằng.

Không dùng giới, `biopsed` và 13 trường thiếu theo lớp. `fitspatrick` chỉ dùng để mô tả nhóm con khi phân tích lỗi.

## Hệ quả

- E2 có thể đánh giá thấp lợi ích của thông tin lâm sàng, vì đã bỏ các trường giàu thông tin.
- Điền `UNK` bằng giá trị phổ biến nhất không xóa hết thông tin về nhãn. Phân tích lỗi cần so E2 có và không có `grew`, `changed` nếu còn thời gian.
- Vị trí phân bố khác nhau giữa hai miền. Quan hệ giữa vị trí và bệnh học trên HAM10000 có thể sai trên PAD-UFES-20.

## Tham khảo

- Pacheco, A. G. C. et al. (2020). PAD-UFES-20. *Data in Brief*, 32, 106221.
