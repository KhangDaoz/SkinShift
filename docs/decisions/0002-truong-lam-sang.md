# 0002. Chọn và xử lý trường lâm sàng

- **Trạng thái:** Đề xuất
- **Ngày:** 2026-12-08
- **Người quyết định:** chờ thành viên nhóm duyệt (AI agent soạn trong bản thử)
- **Liên quan:** [EDA PAD-UFES-20](../../notebooks/eda_pad_ufes_20.ipynb), `src/skinshift/features/tabular.py`

## Bối cảnh

E1 và E2 dùng thông tin lâm sàng. EDA PAD-UFES-20 (`reports/figures/eda_pad_missing.pdf`) cho thấy 13 trường, kể cả `gender`, `fitspatrick` và đường kính, thiếu 61–80% ở ACK, NEV, SEK nhưng không thiếu ở BCC, SCC, MEL. `biopsed` luôn đúng với BCC, SCC, MEL. `UNK` của `grew` và `changed` chiếm 31–39% ở BCC và SCC nhưng dưới 1% ở ACK. HAM10000 chỉ có tuổi, giới và vị trí.

## Các lựa chọn

### Lựa chọn 1: dùng mọi trường, kèm cờ thiếu

- Ưu điểm: nhiều thông tin nhất.
- Nhược điểm: cờ thiếu gần như cho biết nhãn. Kết quả sẽ đẹp nhưng sai.

### Lựa chọn 2: chỉ dùng ca đủ dữ liệu

- Ưu điểm: giữ được các trường giàu thông tin.
- Nhược điểm: mất khoảng 35% ảnh và gần như toàn bộ NEV, SEK. Tập còn lại lệch lớp.

### Lựa chọn 3: chỉ dùng trường không thiếu theo lớp

- Ưu điểm: không rò rỉ nhãn qua việc thiếu dữ liệu.
- Nhược điểm: bỏ đường kính, tông da và tiền sử ung thư, vốn có giá trị lâm sàng.

## Quyết định

Chọn lựa chọn 3.

| Tập trường | Trường | Dùng ở |
| --- | --- | --- |
| `common` | tuổi, vị trí gom 5 nhóm (đầu cổ, thân, chi trên, chi dưới, khác) | E1, E2 bối cảnh đổi miền |
| `pad` | `common` và `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation` | E2 bối cảnh cùng miền |

- Không dùng giới: giới của PAD-UFES-20 thiếu theo lớp.
- Không dùng `biopsed` và 13 trường thiếu theo lớp. `fitspatrick` chỉ dùng để mô tả nhóm con trong phân tích lỗi.
- Bảng ánh xạ vị trí nằm trong `src/skinshift/data/labels.py`. Giá trị `unknown` của HAM10000 coi là thiếu.
- Điền thiếu, fit trên train: tuổi điền trung vị và thêm cờ thiếu (tuổi chỉ thiếu ở HAM10000, không theo lớp); vị trí thiếu thành nhóm `missing` rồi one-hot; triệu chứng điền giá trị phổ biến nhất, không thêm cờ thiếu. Tuổi 0 ở HAM10000 (39 ảnh) coi là thiếu.

## Hệ quả

- E2 có thể đánh giá thấp lợi ích của thông tin lâm sàng vì đã bỏ các trường giàu thông tin nhưng có rủi ro rò rỉ.
- Vị trí phân bố rất khác giữa hai miền (HAM10000 tập trung ở thân, PAD-UFES-20 ở đầu cổ và chi trên). Mô hình học quan hệ vị trí với bệnh trên HAM10000 có thể sai trên PAD-UFES-20.
